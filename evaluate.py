#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: evaluate.py

功能 / Purpose:
    阶段3 步骤12 + 阶段5：\n    - 加载已训练的 baseline / 多模态 模型，在 test set 上评估 Accuracy、F1、Loss；\n    - 阶段5 时可选对图像 / 文本施加对抗攻击（FGSM / PGD、删词 / 替换），用于鲁棒性实验；\n    - 结果写入 results/ 下 CSV，并在终端打印上述指标。

输入 / Input:
    - runs/baseline_image/best.pt 或 runs/baseline_text/best.pt
    - data/metadata/test 通过 DataLoader（需 --image-root、--bert-path 与训练时一致）

输出 / Output:
    - results/baseline_image_test.csv 或 results/baseline_text_test.csv
    - 终端打印：Accuracy, F1, Loss

主要步骤 / Main Steps:
    1. 解析 --model、--checkpoint、--image-root、--bert-path 等基础参数\n    2. 阶段5 额外解析攻击相关参数（attack 模式与超参）\n    3. 加载模型与 test DataLoader\n    4. 若设置攻击，则生成对抗样本后再前向计算\n    5. 在 test 上计算 loss、accuracy、F1，打印并写入 CSV

运行方式 / Usage:
    cd /root/autodl-tmp/code_2type/zhx\n    conda activate wku\n    # clean 评估示例\n    python evaluate.py --model image --checkpoint runs/baseline_image/best.pt --image-root /path/to/images\n    python evaluate.py --model text --checkpoint runs/baseline_text/best.pt\n    # 阶段5 攻击评估时可加上攻击相关参数，详见 stage5 文档
"""

import argparse
from pathlib import Path
import torch
import pandas as pd
from tqdm import tqdm
import torch.nn.functional as F

from attacks.attacks_image import fgsm_attack, pgd_attack
from attacks.attacks_text import delete_words, synonym_replace
from attacks.attacks_image import _denorm_imagenet  # 仅用于 debug 统计（不改变攻击逻辑）

ZHX_ROOT = Path(__file__).resolve().parent
DEFAULT_METADATA_DIR = ZHX_ROOT / "data" / "metadata"
DEFAULT_BERT_PATH = "/root/Bio_clinicalBert"
RESULTS_DIR = ZHX_ROOT / "results"


def parse_args():
    parser = argparse.ArgumentParser(description="评估 baseline 模型 on test set，可选对抗攻击")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "image",
            "image_adv",
            "text",
            "text_adv",
            "mm_equal",
            "mm_weighted",
            "mm_dynamic",
            "mm_equal_adv",
            "mm_weighted_adv",
            "mm_dynamic_adv",
        ],
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="best.pt 路径")
    parser.add_argument("--image-root", type=str, default=None, help="图像根目录，与训练时一致")
    parser.add_argument("--bert-path", type=str, default=DEFAULT_BERT_PATH)
    parser.add_argument("--metadata-dir", type=str, default=str(DEFAULT_METADATA_DIR))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument(
        "--no-image-pretrained",
        action="store_true",
        help="禁用图像 backbone 的 ImageNet 预训练权重（离线环境避免 timm/torchvision 下载失败）",
    )
    parser.add_argument(
        "--t-img",
        type=float,
        default=1.0,
        help="多模态融合时 image logits 温度缩放：logits_img / T_img（仅 mm_equal/mm_weighted 生效）",
    )
    parser.add_argument(
        "--t-txt",
        type=float,
        default=1.0,
        help="多模态融合时 text logits 温度缩放：logits_txt / T_txt（仅 mm_equal/mm_weighted 生效）",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=2.0,
        help="mm_dynamic 的融合 softmax 温度 tau（仅 mm_dynamic 生效）",
    )
    parser.add_argument("--output-csv", type=str, default=None, help="结果 CSV 路径，默认 results/baseline_<model>_test.csv")
    parser.add_argument(
        "--attack-name",
        type=str,
        default="",
        help="（可选）实验/攻击名称，用于脚本汇总 CSV 的 attack_name 列",
    )
    parser.add_argument(
        "--debug-attack",
        action="store_true",
        help="输出攻击调试信息：扰动幅度、clamp 饱和、预测翻转数（不改变评估逻辑）",
    )
    parser.add_argument("--seed", type=int, default=42)
    # 攻击相关参数（阶段5）
    parser.add_argument(
        "--attack-mode",
        type=str,
        default="none",
        choices=["none", "image", "text", "joint"],
        help="对抗攻击模式: none/image/text/joint",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="",
        choices=[
            "",
            "clean",
            "image_fgsm",
            "image_pgd",
            "text_synonym",
            "joint_fgsm_synonym",
            "joint_pgd_synonym",
        ],
        help="一键选择测试场景（会覆盖 attack-mode/image-attack/text-attack 等参数）",
    )
    parser.add_argument(
        "--image-attack",
        type=str,
        default="fgsm",
        choices=["fgsm", "pgd"],
        help="图像攻击类型: fgsm 或 pgd",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.03,
        help="图像攻击扰动大小 epsilon（L-inf）",
    )
    parser.add_argument(
        "--eps-space",
        type=str,
        default="norm",
        choices=["norm", "pixel"],
        help="图像攻击 epsilon/alpha 的空间：norm=normalized 空间；pixel=像素空间[0,1]（更贴近 8/255 口径）",
    )
    parser.add_argument(
        "--pgd-alpha",
        type=float,
        default=0.01,
        help="PGD 每步步长 alpha",
    )
    parser.add_argument(
        "--pgd-steps",
        type=int,
        default=10,
        help="PGD 迭代步数",
    )
    parser.add_argument(
        "--text-attack",
        type=str,
        default="delete",
        choices=["delete", "synonym"],
        help="文本攻击类型: delete（删词）或 synonym（替换）",
    )
    parser.add_argument(
        "--text-ratio",
        type=float,
        default=0.2,
        help="文本攻击比例，0.2 表示约 20% token 被扰动",
    )
    args = parser.parse_args()
    if args.model in (
        "image",
        "image_adv",
        "mm_equal",
        "mm_weighted",
        "mm_dynamic",
        "mm_equal_adv",
        "mm_weighted_adv",
        "mm_dynamic_adv",
    ) and not args.image_root:
        parser.error("--model 需要图像输入时必须指定 --image-root")
    return args


def main():
    args = parse_args()
    from utils import set_seed, get_device, load_checkpoint
    from losses import get_bce_loss, compute_bce_loss
    from utils import accuracy, f1_score

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")
    print(f"Backbone(arg): {args.backbone}")

    # scenario overrides（统一把 6 个测试场景映射到原有 attack 参数）
    if args.scenario:
        if args.scenario == "clean":
            args.attack_mode = "none"
        elif args.scenario == "image_fgsm":
            args.attack_mode = "image"
            args.image_attack = "fgsm"
            args.epsilon = 0.0001
        elif args.scenario == "image_pgd":
            args.attack_mode = "image"
            args.image_attack = "pgd"
            args.epsilon = 0.0001
            args.pgd_alpha = 0.00001
            args.pgd_steps = 10
        elif args.scenario == "text_synonym":
            args.attack_mode = "text"
            args.text_attack = "synonym"
            args.text_ratio = 0.2
        elif args.scenario == "joint_fgsm_synonym":
            args.attack_mode = "joint"
            args.image_attack = "fgsm"
            args.epsilon = 0.0001
            args.text_attack = "synonym"
            args.text_ratio = 0.2
        elif args.scenario == "joint_pgd_synonym":
            args.attack_mode = "joint"
            args.image_attack = "pgd"
            args.epsilon = 0.0001
            args.pgd_alpha = 0.00001
            args.pgd_steps = 10
            args.text_attack = "synonym"
            args.text_ratio = 0.2
        else:
            raise ValueError(f"未知 scenario: {args.scenario}")
    attack_scenario = args.scenario if args.scenario else args.attack_mode

    if args.t_img <= 0 or args.t_txt <= 0:
        raise ValueError(f"T_img/T_txt 必须 > 0，当前 t_img={args.t_img}, t_txt={args.t_txt}")

    tokenizer = None  # 阶段5 文本攻击需要

    if args.model in ("image", "image_adv"):
        from dataset import get_dataloaders
        from models.text_model import get_tokenizer_and_model
        from models.image_model import build_image_model

        tokenizer, _ = get_tokenizer_and_model(args.bert_path)
        _, _, test_loader = get_dataloaders(
            args.metadata_dir,
            args.image_root,
            tokenizer,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_length=args.max_length,
            image_size=args.image_size,
        )
        model = build_image_model(
            backbone=args.backbone,
            pretrained=not args.no_image_pretrained,
            num_classes=1,
        )
    elif args.model in ("text", "text_adv"):
        from dataset import get_dataloaders
        from models.text_model import get_tokenizer_and_model, build_text_model

        tokenizer, _ = get_tokenizer_and_model(args.bert_path)
        image_root = args.image_root or str(ZHX_ROOT / "images")
        _, _, test_loader = get_dataloaders(
            args.metadata_dir,
            image_root,
            tokenizer,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_length=args.max_length,
            image_size=args.image_size,
        )
        model = build_text_model(bert_path=args.bert_path, num_classes=1)
    elif args.model in ("mm_equal", "mm_weighted", "mm_dynamic", "mm_equal_adv", "mm_weighted_adv", "mm_dynamic_adv"):
        from dataset import get_dataloaders
        from models.text_model import get_tokenizer_and_model
        from models.fusion_model import build_equal_fusion_model, build_weighted_fusion_model, build_dynamic_fusion_model

        tokenizer, _ = get_tokenizer_and_model(args.bert_path)
        _, _, test_loader = get_dataloaders(
            args.metadata_dir,
            args.image_root,
            tokenizer,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_length=args.max_length,
            image_size=args.image_size,
        )
        base_model = args.model.replace("_adv", "")
        if base_model == "mm_equal":
            model = build_equal_fusion_model(
                image_backbone=args.backbone,
                image_pretrained=not args.no_image_pretrained,
                bert_path=args.bert_path,
            )
        elif base_model == "mm_weighted":
            model = build_weighted_fusion_model(
                image_backbone=args.backbone,
                image_pretrained=not args.no_image_pretrained,
                bert_path=args.bert_path,
            )
        else:
            model = build_dynamic_fusion_model(
                image_backbone=args.backbone,
                image_pretrained=not args.no_image_pretrained,
                bert_path=args.bert_path,
                T_img=args.t_img,
                T_txt=args.t_txt,
                tau=args.tau,
            )
    else:
        raise ValueError(f"未知 model 类型: {args.model}")

    load_checkpoint(args.checkpoint, model, device)
    model = model.to(device)
    model.eval()

    # 对多模态模型提供“温度缩放后的融合 forward”
    # 注意：为了让 FGSM/PGD 求梯度也使用同样的融合方式，这里用一个 wrapper 替换模型 forward。
    if args.model in ("mm_equal", "mm_weighted", "mm_equal_adv", "mm_weighted_adv") and (args.t_img != 1.0 or args.t_txt != 1.0):
        base_model = model

        class _TemperedFusionWrapper(torch.nn.Module):
            def __init__(self, m, t_img: float, t_txt: float):
                super().__init__()
                self.m = m
                self.t_img = float(t_img)
                self.t_txt = float(t_txt)

            def forward(self, frontal, lateral, input_ids, attention_mask=None):
                # 分别取两支 logits，再按温度缩放后融合
                logits_img = self.m.image_branch(frontal, lateral)  # (B,1)
                logits_txt = self.m.text_branch(input_ids, attention_mask)  # (B,1)
                logits_img = logits_img / self.t_img
                logits_txt = logits_txt / self.t_txt
                if hasattr(self.m, "alpha"):
                    w = F.softmax(self.m.alpha, dim=0)
                    return w[0] * logits_img + w[1] * logits_txt
                return 0.5 * logits_img + 0.5 * logits_txt

        model = _TemperedFusionWrapper(base_model, args.t_img, args.t_txt).to(device)
        model.eval()

    criterion = get_bce_loss()
    total_loss = 0.0
    all_logits = []
    all_labels = []

    # attack debug stats（仅在 debug-attack 时启用）
    dbg_batches = 0
    dbg_img_max_delta_sum = 0.0
    dbg_img_max_delta_max = 0.0
    dbg_img_sat_frac_sum = 0.0
    dbg_flip_sum = 0
    dbg_total_sum = 0
    dbg_printed_first = False
    dyn_sum_w_img = 0.0
    dyn_sum_w_txt = 0.0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Test"):
            # 原始 batch 张量
            labels = batch["label"].to(device)
            # 默认使用 clean 输入
            frontal = batch.get("frontal_image")
            lateral = batch.get("lateral_image")
            ids = batch.get("input_ids")
            mask = batch.get("attention_mask")

            adv_frontal = frontal.to(device) if frontal is not None else None
            adv_lateral = lateral.to(device) if lateral is not None else None
            adv_ids = ids.to(device) if ids is not None else None
            adv_mask = mask.to(device) if mask is not None else None

            # debug: 先算 clean preds（用于统计翻转数）
            clean_preds = None
            if args.debug_attack and args.attack_mode in ("image", "joint") and args.model in (
                "image",
                "image_adv",
                "mm_equal",
                "mm_weighted",
                "mm_dynamic",
                "mm_equal_adv",
                "mm_weighted_adv",
                "mm_dynamic_adv",
            ):
                if adv_frontal is not None and adv_lateral is not None:
                    if args.model == "image":
                        clean_logits = model(adv_frontal, adv_lateral)
                    else:
                        clean_logits = model(adv_frontal, adv_lateral, adv_ids, adv_mask)
                    if clean_logits.dim() == 2 and clean_logits.size(1) == 1:
                        clean_logits = clean_logits.squeeze(1)
                    clean_preds = (torch.sigmoid(clean_logits) >= 0.5).long()

            # 文本攻击（delete / synonym）——仅在 text 或 multimodal 且 attack-mode 包含 text 时启用
            if args.attack_mode in ("text", "joint") and args.model in (
                "text",
                "text_adv",
                "mm_equal",
                "mm_weighted",
                "mm_dynamic",
                "mm_equal_adv",
                "mm_weighted_adv",
                "mm_dynamic_adv",
            ):
                if adv_ids is not None and adv_mask is not None and tokenizer is not None:
                    if args.text_attack == "delete":
                        adv_ids, adv_mask = delete_words(adv_ids, adv_mask, args.text_ratio, tokenizer.pad_token_id or 0)
                    elif args.text_attack == "synonym":
                        adv_ids, adv_mask = synonym_replace(adv_ids, adv_mask, args.text_ratio, tokenizer)

            # 图像攻击（FGSM / PGD）——仅在 image 或 multimodal 且 attack-mode 包含 image 时启用
            if args.attack_mode in ("image", "joint") and args.model in (
                "image",
                "image_adv",
                "mm_equal",
                "mm_weighted",
                "mm_dynamic",
                "mm_equal_adv",
                "mm_weighted_adv",
                "mm_dynamic_adv",
            ):
                if adv_frontal is not None and adv_lateral is not None:
                    extra_args = None
                    if args.model in (
                        "mm_equal",
                        "mm_weighted",
                        "mm_dynamic",
                        "mm_equal_adv",
                        "mm_weighted_adv",
                        "mm_dynamic_adv",
                    ) and adv_ids is not None and adv_mask is not None:
                        extra_args = (adv_ids, adv_mask)
                    if args.image_attack == "fgsm":
                        adv_frontal, adv_lateral = fgsm_attack(
                            model,
                            adv_frontal,
                            adv_lateral,
                            labels,
                            args.epsilon,
                            criterion,
                            device,
                            extra_args=extra_args,
                            eps_space=args.eps_space,
                        )
                    elif args.image_attack == "pgd":
                        adv_frontal, adv_lateral = pgd_attack(
                            model,
                            adv_frontal,
                            adv_lateral,
                            labels,
                            args.epsilon,
                            args.pgd_alpha,
                            args.pgd_steps,
                            criterion,
                            device,
                            extra_args=extra_args,
                            eps_space=args.eps_space,
                        )

                    # debug: 统计扰动幅度 / clamp 饱和 / 预测翻转
                    if args.debug_attack and frontal is not None and lateral is not None:
                        orig_f = frontal.to(device)
                        orig_l = lateral.to(device)

                        # 为避免 eps_space 尺度不一致：
                        # - eps_space=norm：直接在 normalized 空间统计 delta，并用 epsilon(norm) 比较
                        # - eps_space=pixel：先反归一化到 pixel([0,1]) 再统计 delta，并用 epsilon(pixel) 比较
                        if args.eps_space == "pixel":
                            orig_f_s = _denorm_imagenet(orig_f, device).clamp(0.0, 1.0)
                            orig_l_s = _denorm_imagenet(orig_l, device).clamp(0.0, 1.0)
                            adv_f_s = _denorm_imagenet(adv_frontal, device).clamp(0.0, 1.0)
                            adv_l_s = _denorm_imagenet(adv_lateral, device).clamp(0.0, 1.0)
                        else:
                            orig_f_s, orig_l_s = orig_f, orig_l
                            adv_f_s, adv_l_s = adv_frontal, adv_lateral

                        # max |delta|（batch 内最大）
                        max_df = (adv_f_s - orig_f_s).abs().amax().item()
                        max_dl = (adv_l_s - orig_l_s).abs().amax().item()
                        max_d = max(max_df, max_dl)
                        dbg_img_max_delta_sum += max_d
                        dbg_img_max_delta_max = max(dbg_img_max_delta_max, max_d)
                        # 饱和比例：delta 接近 epsilon（说明被 clamp / 投影卡在边界）
                        # 这里用 |delta| >= 0.98*epsilon 作为近似判定
                        eps = float(args.epsilon)
                        if eps > 0:
                            sat_f = ((adv_f_s - orig_f_s).abs() >= 0.98 * eps).float().mean().item()
                            sat_l = ((adv_l_s - orig_l_s).abs() >= 0.98 * eps).float().mean().item()
                            dbg_img_sat_frac_sum += max(sat_f, sat_l)
                        # flip 数：adv preds vs clean preds
                        if clean_preds is not None:
                            if args.model == "image":
                                adv_logits_dbg = model(adv_frontal, adv_lateral)
                            else:
                                adv_logits_dbg = model(adv_frontal, adv_lateral, adv_ids, adv_mask)
                            if adv_logits_dbg.dim() == 2 and adv_logits_dbg.size(1) == 1:
                                adv_logits_dbg = adv_logits_dbg.squeeze(1)
                            adv_preds = (torch.sigmoid(adv_logits_dbg) >= 0.5).long()
                            flips = (adv_preds != clean_preds).sum().item()
                            dbg_flip_sum += int(flips)
                            dbg_total_sum += int(clean_preds.numel())

                            # 额外：只打印第一批的 clean/adv 概况，便于判断是否大量样本贴近阈值
                            if not dbg_printed_first:
                                dbg_printed_first = True
                                clean_probs = torch.sigmoid(clean_logits)
                                adv_probs = torch.sigmoid(adv_logits_dbg)
                                clean_loss_dbg = criterion(clean_logits, labels.float() if labels.dim() == 1 else labels.squeeze(1).float()).item()
                                adv_loss_dbg = criterion(adv_logits_dbg, labels.float() if labels.dim() == 1 else labels.squeeze(1).float()).item()
                                # 打印前 16 个样本（避免刷屏）
                                k = min(16, clean_probs.numel())
                                print("--- Attack Debug (first batch) ---")
                                print(f"eps_space={args.eps_space} eps={args.epsilon} attack={args.image_attack}")
                                print(f"clean_loss={clean_loss_dbg:.6f} adv_loss={adv_loss_dbg:.6f}")
                                print(f"clean_probs[:{k}]: {clean_probs[:k].detach().cpu().numpy()}")
                                print(f"adv_probs[:{k}]:   {adv_probs[:k].detach().cpu().numpy()}")
                                print(f"labels[:{k}]:      {labels[:k].detach().cpu().numpy()}")
                                print(f"clean_preds[:{k}]: {clean_preds[:k].detach().cpu().numpy()}")
                                print(f"adv_preds[:{k}]:   {adv_preds[:k].detach().cpu().numpy()}")
                        dbg_batches += 1

            # 使用（可能已被扰动的）输入做最终前向
            if args.model in ("image", "image_adv"):
                logits = model(adv_frontal, adv_lateral)
            elif args.model in ("text", "text_adv"):
                logits = model(
                    adv_ids,
                    attention_mask=adv_mask,
                )
            elif args.model in ("mm_equal", "mm_weighted", "mm_equal_adv", "mm_weighted_adv"):
                logits = model(
                    adv_frontal,
                    adv_lateral,
                    adv_ids,
                    adv_mask,
                )
            elif args.model in ("mm_dynamic", "mm_dynamic_adv"):
                logits, _, _, w_img, w_txt = model(
                    adv_frontal,
                    adv_lateral,
                    adv_ids,
                    adv_mask,
                    return_weights=True,
                )
                dyn_sum_w_img += w_img.detach().sum().item()
                dyn_sum_w_txt += w_txt.detach().sum().item()
            else:
                raise ValueError(f"未知 model: {args.model}")
            if logits.dim() == 2 and logits.size(1) == 1:
                logits = logits.squeeze(1)
            labels_f = labels.float()
            loss = criterion(logits, labels_f)
            total_loss += loss.item() * labels.size(0)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    n = labels.size(0)
    test_loss = total_loss / n if n else 0.0
    test_acc = accuracy(logits, labels)
    test_f1 = f1_score(logits, labels)

    is_dynamic = args.model in ("mm_dynamic", "mm_dynamic_adv")
    mean_w_img = (dyn_sum_w_img / n) if (is_dynamic and n) else None
    mean_w_txt = (dyn_sum_w_txt / n) if (is_dynamic and n) else None

    # === 补充指标（用于类别不平衡分析） ===
    if logits.dim() == 2 and logits.size(1) == 1:
        logits_1d = logits.squeeze(1)
    else:
        logits_1d = logits
    if labels.dim() == 2 and labels.size(1) == 1:
        labels_1d = labels.squeeze(1)
    else:
        labels_1d = labels
    probs = torch.sigmoid(logits_1d)
    preds = (probs >= 0.5).long()
    y = labels_1d.long()
    tp = int(((preds == 1) & (y == 1)).sum().item())
    tn = int(((preds == 0) & (y == 0)).sum().item())
    fp = int(((preds == 1) & (y == 0)).sum().item())
    fn = int(((preds == 0) & (y == 1)).sum().item())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # sensitivity / TPR
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # TNR
    balanced_acc = 0.5 * (recall + specificity)
    pos_pred_rate = (tp + fp) / n if n else 0.0

    f1_pos = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    # 负类当“正类”时的 F1：tp_neg=tn, fp_neg=fn, fn_neg=fp
    prec_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_neg = (2 * prec_neg * rec_neg / (prec_neg + rec_neg)) if (prec_neg + rec_neg) > 0 else 0.0
    macro_f1 = 0.5 * (f1_pos + f1_neg)

    print("--- Test Results ---")
    print(f"Accuracy: {test_acc:.4f}")
    print(f"F1:       {test_f1:.4f}")
    print(f"Loss:     {test_loss:.4f}")
    print("--- Extra Metrics (threshold=0.5) ---")
    print(f"Precision:          {precision:.4f}")
    print(f"Recall (TPR):       {recall:.4f}")
    print(f"Specificity (TNR):  {specificity:.4f}")
    print(f"Balanced Accuracy:  {balanced_acc:.4f}")
    print(f"Macro-F1:           {macro_f1:.4f}")
    print(f"Pos pred rate:      {pos_pred_rate:.4f}")
    print(f"Confusion Matrix:   [[{tn}, {fp}], [{fn}, {tp}]]  (rows: true 0/1, cols: pred 0/1)")

    if args.debug_attack and dbg_batches > 0:
        avg_max_delta = dbg_img_max_delta_sum / dbg_batches
        avg_sat = dbg_img_sat_frac_sum / dbg_batches if dbg_img_sat_frac_sum > 0 else 0.0
        flip_rate = (dbg_flip_sum / dbg_total_sum) if dbg_total_sum > 0 else 0.0
        print("--- Attack Debug ---")
        print(f"epsilon: {args.epsilon} | image_attack: {args.image_attack}")
        print(f"avg batch max|delta|: {avg_max_delta:.6f} | max batch max|delta|: {dbg_img_max_delta_max:.6f}")
        print(f"avg saturation frac(|delta|>=0.98*eps): {avg_sat:.4f}")
        if dbg_total_sum > 0:
            print(f"flip_count: {dbg_flip_sum}/{dbg_total_sum} | flip_rate: {flip_rate:.4f}")

    # 统一结果行（字段顺序固定，便于后续汇总/筛选）
    row = {
        "model_name": args.model,
        "model": f"baseline_{args.model}",
        "checkpoint": str(args.checkpoint),
        "attack_name": args.attack_name or "",
        "attack_mode": attack_scenario,
        "attack_params": (
            f"eps={args.epsilon if args.attack_mode in ('image', 'joint') else 0.0};"
            f"pgd_alpha={args.pgd_alpha if args.attack_mode in ('image', 'joint') and args.image_attack == 'pgd' else 0.0};"
            f"pgd_steps={args.pgd_steps if args.attack_mode in ('image', 'joint') and args.image_attack == 'pgd' else 0};"
            f"text_ratio={args.text_ratio if args.attack_mode in ('text', 'joint') else 0.0}"
        ),
        "eps_space": args.eps_space if args.attack_mode in ("image", "joint") else "none",
        "image_attack": args.image_attack if args.attack_mode in ("image", "joint") else "none",
        "epsilon": args.epsilon if args.attack_mode in ("image", "joint") else 0.0,
        "pgd_alpha": args.pgd_alpha if args.attack_mode in ("image", "joint") and args.image_attack == "pgd" else 0.0,
        "pgd_steps": args.pgd_steps if args.attack_mode in ("image", "joint") and args.image_attack == "pgd" else 0,
        "text_attack": args.text_attack if args.attack_mode in ("text", "joint") else "none",
        "text_ratio": args.text_ratio if args.attack_mode in ("text", "joint") else 0.0,
        "accuracy": round(test_acc, 4),
        "f1": round(test_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "loss": round(test_loss, 4),
        "mean_w_img": round(mean_w_img, 6) if mean_w_img is not None else None,
        "mean_w_txt": round(mean_w_txt, 6) if mean_w_txt is not None else None,
        "pos_pred_rate": round(pos_pred_rate, 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "n_test": n,
    }

    # （1）逐模型 CSV（保留原有文件，用于兼容）
    out_csv = args.output_csv
    if not out_csv:
        if args.attack_mode != "none":
            out_dir = RESULTS_DIR / "attack"
        else:
            out_dir = RESULTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / f"baseline_{args.model}_test.csv"
    else:
        out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    append = out_csv.exists()
    # 若用户指定了一个“精简汇总 CSV”（例如脚本 full_attack_results.csv），则只写入要求字段
    if out_csv.name == "full_attack_results.csv":
        compact = {
            "attack_name": row["attack_name"],
            "model": args.model,
            "epsilon": row["epsilon"],
            "attack_type": args.attack_mode,
            "accuracy": row["accuracy"],
            "f1": row["f1"],
            "precision": row["precision"],
            "recall": row["recall"],
            "specificity": row["specificity"],
            "balanced_accuracy": row["balanced_accuracy"],
        }
        pd.DataFrame([compact]).to_csv(out_csv, mode="a", header=not append, index=False)
    else:
        pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not append, index=False)
    print(f"Results saved to {out_csv}")

    # （2）统一汇总 CSV：results/attack/all_stage6_defense_results.csv
    all_csv = RESULTS_DIR / "attack" / "all_stage6_defense_results.csv"
    all_csv.parent.mkdir(parents=True, exist_ok=True)
    append_all = all_csv.exists()
    pd.DataFrame([row]).to_csv(all_csv, mode="a", header=not append_all, index=False)


if __name__ == "__main__":
    main()
