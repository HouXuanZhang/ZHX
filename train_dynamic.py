#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: train_dynamic.py

功能 / Purpose:
    阶段 6 第一轮：只训练 clean 场景下的 MM-dynamic（能量型动态融合）。

    - 不做 adversarial training
    - 不改数据集划分逻辑（复用 dataset.get_dataloaders）
    - 训练 loss 采用：
        L = CE(z_fuse, y) + lambda_uni * ( CE(z_img, y) + CE(z_txt, y) )
      其中 CE 对应项目二分类 BCEWithLogitsLoss。

    每个 epoch 额外记录：
        mean(w_img), mean(w_txt)

输出 / Output:
    默认保存到：runs/defence/baseline_mm_dynamic/best.pt
"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from defense_config import DefenseConfig
from losses import get_bce_loss, compute_multimodal_clean_loss, compute_bce_loss
from utils import set_seed, get_device, save_checkpoint, accuracy, f1_score


ZHX_ROOT = Path(__file__).resolve().parent
DEFAULT_METADATA_DIR = ZHX_ROOT / "data" / "metadata"
DEFAULT_BERT_PATH = "/root/Bio_clinicalBert"


def parse_args():
    parser = argparse.ArgumentParser(description="训练 MM-dynamic（clean-only, energy-based fusion）")
    parser.add_argument("--image-root", type=str, required=True, help="图像根目录（frontal/lateral 相对路径拼接用）")
    parser.add_argument("--bert-path", type=str, default=DEFAULT_BERT_PATH, help="本地 BERT 目录")
    parser.add_argument("--metadata-dir", type=str, default=str(DEFAULT_METADATA_DIR), help="train/val.csv 路径目录")

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-lr", type=float, default=1e-4, help="MM-dynamic 学习率（统一用于 image/text 参数）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--backbone", type=str, default="resnet18", help="image backbone，默认 resnet18 与阶段3-4 可对齐")
    parser.add_argument(
        "--no-image-pretrained",
        action="store_true",
        help="禁用图像 backbone 的 ImageNet 预训练权重（离线环境避免下载失败）",
    )

    # save root：你的要求是统一放在 runs/defence
    parser.add_argument("--run-root", type=str, default="runs/defence", help="相对 zhx 目录的保存根目录")

    # fusion / loss hyper-params（默认来自 DefenseConfig）
    cfg = DefenseConfig()
    parser.add_argument("--T-img", type=float, default=cfg.T_img, help="energy-based fusion：T_img")
    parser.add_argument("--T-txt", type=float, default=cfg.T_txt, help="energy-based fusion：T_txt")
    parser.add_argument("--tau", type=float, default=cfg.tau, help="energy-based fusion：tau")
    parser.add_argument("--lambda-uni", type=float, default=cfg.lambda_uni, help="clean loss：lambda_uni")
    return parser.parse_args()


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    criterion,
    lambda_uni: float,
    epoch: int,
    total_epochs: int,
):
    model.train()
    total_loss = 0.0
    n = 0
    sum_w_img = 0.0
    sum_w_txt = 0.0

    desc = f"Train Epoch {epoch}/{total_epochs}"
    for batch in tqdm(loader, desc=desc, leave=False):
        frontal_image = batch["frontal_image"].to(device)
        lateral_image = batch["lateral_image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        logits_fuse, logits_img, logits_txt, w_img, w_txt = model(
            frontal_image,
            lateral_image,
            input_ids,
            attention_mask,
            return_weights=True,
        )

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

        # w_img/w_txt: (B,1) -> epoch 累积后求 mean
        sum_w_img += w_img.detach().sum().item()
        sum_w_txt += w_txt.detach().sum().item()

    mean_loss = total_loss / n if n else 0.0
    mean_w_img = sum_w_img / n if n else 0.0
    mean_w_txt = sum_w_txt / n if n else 0.0
    return mean_loss, mean_w_img, mean_w_txt


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_labels = []

    for batch in tqdm(loader, desc="Val", leave=False):
        frontal_image = batch["frontal_image"].to(device)
        lateral_image = batch["lateral_image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        logits = model(frontal_image, lateral_image, input_ids, attention_mask)  # (B,1)

        # 复用项目已有的 BCE loss 维度对齐逻辑（logits: (B,1) <-> (B,)）
        loss = compute_bce_loss(logits, labels, criterion=criterion)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    n = labels.size(0)
    avg_loss = total_loss / n if n else 0.0

    acc = accuracy(logits, labels)
    f1 = f1_score(logits, labels)
    return avg_loss, acc, f1


def main():
    args = parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    from dataset import get_dataloaders
    from models.text_model import get_tokenizer_and_model
    from models.fusion_model import build_dynamic_fusion_model

    # 数据加载：不改划分逻辑，复用现有 get_dataloaders
    tokenizer, _ = get_tokenizer_and_model(args.bert_path)
    train_loader, val_loader, _ = get_dataloaders(
        metadata_dir=args.metadata_dir,
        image_root=args.image_root,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_length=args.max_length,
        image_size=args.image_size,
    )

    model = build_dynamic_fusion_model(
        image_backbone=args.backbone,
        image_pretrained=not args.no_image_pretrained,
        bert_path=args.bert_path,
        T_img=args.T_img,
        T_txt=args.T_txt,
        tau=args.tau,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.image_lr)
    criterion = get_bce_loss()

    save_root = (ZHX_ROOT / args.run_root).resolve()
    save_dir = save_root / "baseline_mm_dynamic"
    best_pt = save_dir / "best.pt"

    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, mean_w_img, mean_w_txt = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            criterion=criterion,
            lambda_uni=args.lambda_uni,
            epoch=epoch,
            total_epochs=args.epochs,
        )

        val_loss, val_acc, val_f1 = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} "
            f"mean_w_img={mean_w_img:.4f} mean_w_txt={mean_w_txt:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_checkpoint(
                str(best_pt),
                model,
                optimizer=optimizer,
                epoch=epoch,
                metric=best_f1,
                extra={
                    "T_img": args.T_img,
                    "T_txt": args.T_txt,
                    "tau": args.tau,
                    "lambda_uni": args.lambda_uni,
                },
            )
            print(f"  -> new best F1={best_f1:.4f}, saved {best_pt}")

    print(f"Done. Best val F1={best_f1:.4f}, checkpoint: {best_pt}")


if __name__ == "__main__":
    main()

