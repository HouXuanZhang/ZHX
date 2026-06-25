#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: train_baseline.py

功能 / Purpose:
    阶段3 步骤10 & 11：统一训练 clean baseline。通过 --model image 或 --model text 训练 MI 或 MT，
    按 validation F1 选 best，只保存一个 best.pt，不保存 last/epoch_xx。

输入 / Input:
    - data/metadata/train.csv, val.csv, test.csv（阶段2 划分）
    - 图像根目录 --image-root（image 模型必选）
    - 本地 BERT 路径 --bert-path（text 模型，默认 /root/Bio_clinicalBert）

输出 / Output:
    - runs/baseline_image/best.pt 或 runs/baseline_text/best.pt

主要步骤 / Main Steps:
    1. 解析参数，加载 DataLoader（image 需 image_root，text 需 tokenizer）
    2. 构建模型与优化器，criterion BCEWithLogitsLoss
    3. 每 epoch 训练、验证，按 val F1 更新 best 并覆盖保存 best.pt
    4. 仅保留 best.pt，无其他 checkpoint

运行方式 / Usage:
    cd /root/autodl-tmp/code_2type/zhx
    conda activate wku
    python train_baseline.py --model image --image-root /path/to/images
    python train_baseline.py --model text
"""

import argparse
from pathlib import Path
import torch
from tqdm import tqdm

ZHX_ROOT = Path(__file__).resolve().parent
DEFAULT_METADATA_DIR = ZHX_ROOT / "data" / "metadata"
DEFAULT_BERT_PATH = "/root/Bio_clinicalBert"


def parse_args():
    parser = argparse.ArgumentParser(description="训练 baseline / defence 模型")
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
        help="选择模型: image/image_adv, text/text_adv, mm_equal, mm_weighted, mm_dynamic, mm_*_adv",
    )
    parser.add_argument(
        "--image-root",
        type=str,
        default=None,
        help="图像根目录，--model image/mm_equal/mm_weighted/mm_dynamic/mm_*_adv 时必填",
    )
    parser.add_argument("--bert-path", type=str, default=DEFAULT_BERT_PATH, help="本地 BERT 目录，默认 BioClinicalBERT")
    parser.add_argument("--metadata-dir", type=str, default=str(DEFAULT_METADATA_DIR), help="train/val/test.csv 所在目录")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-lr", type=float, default=1e-4, help="image 模型学习率")
    parser.add_argument("--text-lr", type=float, default=2e-5, help="text 模型学习率")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=128, help="文本最大 token 长度")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--backbone", type=str, default="resnet18", help="image/backbone 模型 backbone")
    parser.add_argument(
        "--no-image-pretrained",
        action="store_true",
        help="禁用图像 backbone 的 ImageNet 预训练权重（离线环境避免 timm/torchvision 下载失败）",
    )
    parser.add_argument(
        "--run-root",
        type=str,
        default=None,
        help="自定义保存 checkpoint 的根目录（相对 zhx 目录）。例如：--run-root runs/pre_train",
    )
    parser.add_argument("--T-img", type=float, default=1.0, help="mm_dynamic 融合温度 T_img")
    parser.add_argument("--T-txt", type=float, default=1.0, help="mm_dynamic 融合温度 T_txt")
    parser.add_argument("--tau", type=float, default=2.0, help="mm_dynamic 融合 softmax 温度 tau")
    parser.add_argument("--lambda-uni", type=float, default=0.2, help="mm_dynamic clean loss 的单模态辅助项权重")

    # second round adv training config（统一 joint adversarial training）
    parser.add_argument("--epsilon", type=float, default=0.0001, help="FGSM epsilon（normalized 空间）")
    parser.add_argument("--text-synonym-ratio", type=float, default=0.2, help="synonym replacement ratio（token-level）")
    parser.add_argument("--beta", type=float, default=0.5, help="L_total = beta*L_clean + (1-beta)*L_adv")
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
        parser.error("--model image/image_adv/mm_equal/mm_weighted/mm_dynamic/mm_*_adv 时必须指定 --image-root")
    return args


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    mode: str,
    lambda_uni: float = 0.2,
    fgsm_epsilon: float = 0.0001,
    text_synonym_ratio: float = 0.2,
    beta: float = 0.5,
    tokenizer=None,
    epoch=None,
    total_epochs=None,
):
    model.train()
    total_loss = 0.0
    n = 0
    sum_w_img = 0.0
    sum_w_txt = 0.0
    desc = f"Train" if epoch is None else f"Train Epoch {epoch}/{total_epochs}"
    for batch in tqdm(loader, desc=desc, leave=False):
        if mode == "image":
            logits = model(batch["frontal_image"].to(device), batch["lateral_image"].to(device))
        elif mode == "image_adv":
            from attacks.attacks_image import fgsm_attack
            frontal = batch["frontal_image"].to(device)
            lateral = batch["lateral_image"].to(device)
            labels = batch["label"].to(device)

            # clean forward
            logits_clean = model(frontal, lateral)
            if logits_clean.dim() == 2 and logits_clean.size(1) == 1:
                logits_clean = logits_clean.squeeze(1)
            labels_f = labels.float() if labels.dtype != torch.float32 else labels
            loss_clean = criterion(logits_clean, labels_f)

            # adv image via FGSM（统一口径：epsilon 在 normalized 空间）
            adv_frontal, adv_lateral = fgsm_attack(
                model=model,
                frontal_image=frontal,
                lateral_image=lateral,
                labels=labels,
                epsilon=fgsm_epsilon,
                loss_fn=criterion,
                device=device,
                extra_args=None,
                eps_space="norm",
            )
            model.train()
            logits_adv = model(adv_frontal, adv_lateral)
            if logits_adv.dim() == 2 and logits_adv.size(1) == 1:
                logits_adv = logits_adv.squeeze(1)
            loss_adv = criterion(logits_adv, labels_f)

            loss = beta * loss_clean + (1.0 - beta) * loss_adv
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            n += labels.size(0)
            continue
        elif mode == "text":
            logits = model(
                batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
        elif mode == "text_adv":
            from attacks.attacks_text import synonym_replace
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            if tokenizer is None:
                raise ValueError("text_adv training requires tokenizer for synonym replacement")

            # clean forward
            logits_clean = model(ids, attention_mask=mask)
            if logits_clean.dim() == 2 and logits_clean.size(1) == 1:
                logits_clean = logits_clean.squeeze(1)
            labels_f = labels.float() if labels.dtype != torch.float32 else labels
            loss_clean = criterion(logits_clean, labels_f)

            # adv text via synonym replacement（统一口径 ratio=0.2）
            ids_adv, mask_adv = synonym_replace(ids, mask, text_synonym_ratio, tokenizer)
            model.train()
            logits_adv = model(ids_adv, attention_mask=mask_adv)
            if logits_adv.dim() == 2 and logits_adv.size(1) == 1:
                logits_adv = logits_adv.squeeze(1)
            loss_adv = criterion(logits_adv, labels_f)

            loss = beta * loss_clean + (1.0 - beta) * loss_adv
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            n += labels.size(0)
            continue
        elif mode in ("mm_equal", "mm_weighted"):
            logits = model(
                batch["frontal_image"].to(device),
                batch["lateral_image"].to(device),
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
        elif mode in ("mm_equal_adv", "mm_weighted_adv", "mm_dynamic_adv"):
            # joint adversarial training（统一 FGSM image + synonym text）
            from attacks.attacks_image import fgsm_attack
            from attacks.attacks_text import synonym_replace
            from losses import compute_multimodal_clean_loss

            frontal = batch["frontal_image"].to(device)
            lateral = batch["lateral_image"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            model_type = mode.replace("_adv", "")
            # 1) clean forward
            if model_type == "mm_dynamic":
                z_fuse_clean, z_img_clean, z_txt_clean, w_img_clean, w_txt_clean = model(
                    frontal,
                    lateral,
                    ids,
                    mask,
                    return_weights=True,
                )
            else:
                z_img_clean = model.image_branch(frontal, lateral)  # (B,1)
                z_txt_clean = model.text_branch(ids, mask)            # (B,1)
                if model_type == "mm_equal":
                    z_fuse_clean = 0.5 * z_img_clean + 0.5 * z_txt_clean
                elif model_type == "mm_weighted":
                    weights = torch.softmax(model.alpha, dim=0)  # (2,)
                    w_img, w_txt = weights[0], weights[1]
                    z_fuse_clean = w_img * z_img_clean + w_txt * z_txt_clean
                else:
                    raise ValueError(f"未知 adversarial fusion type: {model_type}")

            # 2) construct adv image via FGSM（gradient comes from fused CE）
            adv_frontal, adv_lateral = fgsm_attack(
                model=model,
                frontal_image=frontal,
                lateral_image=lateral,
                labels=labels,
                epsilon=fgsm_epsilon,
                loss_fn=criterion,
                device=device,
                extra_args=(ids, mask),
                eps_space="norm",
            )

            # 3) construct adv text via synonym replacement（token-level）
            if tokenizer is None:
                raise ValueError("adv training requires tokenizer for synonym replacement")
            ids_adv, mask_adv = synonym_replace(ids, mask, text_synonym_ratio, tokenizer)

            # adv forward（ensure model is in train mode for dropout etc）
            model.train()
            if model_type == "mm_dynamic":
                z_fuse_adv, z_img_adv, z_txt_adv, w_img_adv, w_txt_adv = model(
                    adv_frontal,
                    adv_lateral,
                    ids_adv,
                    mask_adv,
                    return_weights=True,
                )
            else:
                z_img_adv = model.image_branch(adv_frontal, adv_lateral)
                z_txt_adv = model.text_branch(ids_adv, mask_adv)
                if model_type == "mm_equal":
                    z_fuse_adv = 0.5 * z_img_adv + 0.5 * z_txt_adv
                elif model_type == "mm_weighted":
                    weights = torch.softmax(model.alpha, dim=0)  # (2,)
                    w_img, w_txt = weights[0], weights[1]
                    z_fuse_adv = w_img * z_img_adv + w_txt * z_txt_adv
                else:
                    raise ValueError(f"未知 adversarial fusion type: {model_type}")

            # 4) compute total loss
            L_clean = compute_multimodal_clean_loss(
                z_fuse=z_fuse_clean,
                z_img=z_img_clean,
                z_txt=z_txt_clean,
                labels=labels,
                lambda_uni=lambda_uni,
                criterion=criterion,
            )
            L_adv = compute_multimodal_clean_loss(
                z_fuse=z_fuse_adv,
                z_img=z_img_adv,
                z_txt=z_txt_adv,
                labels=labels,
                lambda_uni=lambda_uni,
                criterion=criterion,
            )
            loss = beta * L_clean + (1.0 - beta) * L_adv

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs
            n += bs
            if model_type == "mm_dynamic":
                sum_w_img += w_img_adv.detach().sum().item()
                sum_w_txt += w_txt_adv.detach().sum().item()
            continue
        elif mode == "mm_dynamic":
            from losses import compute_multimodal_clean_loss
            logits_fuse, logits_img, logits_txt, w_img, w_txt = model(
                batch["frontal_image"].to(device),
                batch["lateral_image"].to(device),
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                return_weights=True,
            )
            labels = batch["label"].to(device)
            loss = compute_multimodal_clean_loss(
                z_fuse=logits_fuse,
                z_img=logits_img,
                z_txt=logits_txt,
                labels=labels,
                lambda_uni=lambda_uni,
                criterion=criterion,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = labels.size(0)
            total_loss += loss.item() * bs
            n += bs
            sum_w_img += w_img.detach().sum().item()
            sum_w_txt += w_txt.detach().sum().item()
            continue
        else:
            raise ValueError(f"未知 mode: {mode}")
        labels = batch["label"].to(device)
        if logits.dim() == 2 and logits.size(1) == 1:
            logits = logits.squeeze(1)
        if labels.dtype != torch.float32:
            labels = labels.float()
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        n += labels.size(0)
    mean_loss = total_loss / n if n else 0.0
    if mode in ("mm_dynamic", "mm_dynamic_adv"):
        mean_w_img = sum_w_img / n if n else 0.0
        mean_w_txt = sum_w_txt / n if n else 0.0
        return mean_loss, mean_w_img, mean_w_txt
    return mean_loss


@torch.no_grad()
def evaluate(model, loader, criterion, device, mode: str, desc="Val"):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_labels = []
    for batch in tqdm(loader, desc=desc, leave=False):
        if mode in ("image", "image_adv"):
            logits = model(batch["frontal_image"].to(device), batch["lateral_image"].to(device))
        elif mode in ("text", "text_adv"):
            logits = model(
                batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
        elif mode in ("mm_equal", "mm_weighted", "mm_dynamic"):
            logits = model(
                batch["frontal_image"].to(device),
                batch["lateral_image"].to(device),
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
        else:
            raise ValueError(f"未知 mode: {mode}")
        labels = batch["label"].to(device)
        if logits.dim() == 2 and logits.size(1) == 1:
            logits = logits.squeeze(1)
        if labels.dtype != torch.float32:
            labels_f = labels.float()
        else:
            labels_f = labels
        loss = criterion(logits, labels_f)
        total_loss += loss.item() * labels.size(0)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    n = labels.size(0)
    from utils import accuracy, f1_score
    acc = accuracy(logits, labels)
    f1 = f1_score(logits, labels)
    avg_loss = total_loss / n if n else 0.0
    return avg_loss, acc, f1


def main():
    args = parse_args()
    from utils import set_seed, get_device, save_checkpoint, f1_score
    from losses import get_bce_loss

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    # 统一处理 run_root：若用户指定，则所有模型都保存在该目录下
    if args.run_root:
        run_root = (ZHX_ROOT / args.run_root).resolve()
    else:
        run_root = None

    if args.model in ("image", "image_adv"):
        from dataset import get_dataloaders
        from models.text_model import get_tokenizer_and_model
        from models.image_model import build_image_model

        tokenizer, _ = get_tokenizer_and_model(args.bert_path)
        train_loader, val_loader, _ = get_dataloaders(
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
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.image_lr)
        if run_root is not None:
            save_root = run_root
        else:
            # 默认行为：resnet18 单独分目录，其它 backbone 用原 runs 目录
            if args.model.endswith("_adv"):
                save_root = ZHX_ROOT / "runs" / "defence"
            elif args.backbone == "resnet18":
                save_root = ZHX_ROOT / "runs" / "resnet18"
            else:
                save_root = ZHX_ROOT / "runs"
        save_dir = save_root / ("baseline_image_adv" if args.model.endswith("_adv") else "baseline_image")
    elif args.model in ("text", "text_adv"):
        from dataset import get_dataloaders
        from models.text_model import get_tokenizer_and_model, build_text_model

        tokenizer, _ = get_tokenizer_and_model(args.bert_path)
        # text 模型仍需 image_root 以构建 DataLoader（图像路径可存在即可）
        image_root = args.image_root or str(ZHX_ROOT / "images")
        train_loader, val_loader, _ = get_dataloaders(
            args.metadata_dir,
            image_root,
            tokenizer,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_length=args.max_length,
            image_size=args.image_size,
        )
        model = build_text_model(bert_path=args.bert_path, num_classes=1)
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.text_lr)
        if run_root is not None:
            save_root = run_root
        else:
            save_root = (ZHX_ROOT / "runs" / "defence") if args.model.endswith("_adv") else (ZHX_ROOT / "runs")
        save_dir = save_root / ("baseline_text_adv" if args.model.endswith("_adv") else "baseline_text")
    elif args.model in (
        "mm_equal",
        "mm_weighted",
        "mm_dynamic",
        "mm_equal_adv",
        "mm_weighted_adv",
        "mm_dynamic_adv",
    ):
        from dataset import get_dataloaders
        from models.text_model import get_tokenizer_and_model
        from models.fusion_model import build_equal_fusion_model, build_weighted_fusion_model, build_dynamic_fusion_model

        tokenizer, _ = get_tokenizer_and_model(args.bert_path)
        train_loader, val_loader, _ = get_dataloaders(
            args.metadata_dir,
            args.image_root,
            tokenizer,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_length=args.max_length,
            image_size=args.image_size,
        )
        if args.model in ("mm_equal", "mm_equal_adv"):
            model = build_equal_fusion_model(
                image_backbone=args.backbone,
                image_pretrained=not args.no_image_pretrained,
                bert_path=args.bert_path,
            )
            if run_root is not None:
                save_root = run_root
            else:
                save_root = (ZHX_ROOT / "runs" / "defence") if args.model.endswith("_adv") else (
                    (ZHX_ROOT / "runs" / "resnet18") if args.backbone == "resnet18" else ZHX_ROOT / "runs"
                )
            save_dir = save_root / ("baseline_mm_equal_adv" if args.model.endswith("_adv") else "baseline_mm_equal")
        elif args.model in ("mm_weighted", "mm_weighted_adv"):
            model = build_weighted_fusion_model(
                image_backbone=args.backbone,
                image_pretrained=not args.no_image_pretrained,
                bert_path=args.bert_path,
            )
            if run_root is not None:
                save_root = run_root
            else:
                save_root = (ZHX_ROOT / "runs" / "defence") if args.model.endswith("_adv") else (
                    (ZHX_ROOT / "runs" / "resnet18") if args.backbone == "resnet18" else ZHX_ROOT / "runs"
                )
            save_dir = save_root / ("baseline_mm_weighted_adv" if args.model.endswith("_adv") else "baseline_mm_weighted")
        else:
            model = build_dynamic_fusion_model(
                image_backbone=args.backbone,
                image_pretrained=not args.no_image_pretrained,
                bert_path=args.bert_path,
                T_img=args.T_img,
                T_txt=args.T_txt,
                tau=args.tau,
            )
            if run_root is not None:
                save_root = run_root
            else:
                save_root = ZHX_ROOT / "runs" / "defence"
            save_dir = save_root / ("baseline_mm_dynamic_adv" if args.model.endswith("_adv") else "baseline_mm_dynamic")
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.image_lr)
    else:
        raise ValueError(f"未知 model 类型: {args.model}")

    criterion = get_bce_loss()
    best_f1 = -1.0
    best_pt = save_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        base_mode = args.model.replace("_adv", "")
        train_out = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            mode=args.model,
            lambda_uni=args.lambda_uni,
            fgsm_epsilon=args.epsilon,
            text_synonym_ratio=args.text_synonym_ratio,
            beta=args.beta,
            tokenizer=tokenizer if args.model.endswith("_adv") else None,
            epoch=epoch,
            total_epochs=args.epochs,
        )
        if args.model in ("mm_dynamic", "mm_dynamic_adv"):
            train_loss, mean_w_img, mean_w_txt = train_out
        else:
            train_loss = train_out
        val_loss, val_acc, val_f1 = evaluate(
            model,
            val_loader,
            criterion,
            device,
            mode=base_mode,
            desc=f"Val Epoch {epoch}/{args.epochs}",
        )
        if args.model in ("mm_dynamic", "mm_dynamic_adv"):
            print(
                f"Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  val_f1={val_f1:.4f}  "
                f"mean_w_img={mean_w_img:.4f}  mean_w_txt={mean_w_txt:.4f}"
            )
        else:
            print(f"Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  val_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            extra = None
            if args.model in ("mm_dynamic", "mm_dynamic_adv"):
                extra = {
                    "T_img": args.T_img,
                    "T_txt": args.T_txt,
                    "tau": args.tau,
                    "lambda_uni": args.lambda_uni,
                }
            if args.model.endswith("_adv"):
                extra = extra or {}
                extra.update(
                    {
                        "fgsm_epsilon": args.epsilon,
                        "text_synonym_ratio": args.text_synonym_ratio,
                        "beta": args.beta,
                        "lambda_uni": args.lambda_uni,
                    }
                )
            save_checkpoint(str(best_pt), model, optimizer=optimizer, epoch=epoch, metric=best_f1, extra=extra)
            print(f"  -> new best F1={best_f1:.4f}, saved {best_pt}")

    print(f"Done. Best val F1={best_f1:.4f}, checkpoint: {best_pt}")


if __name__ == "__main__":
    main()
