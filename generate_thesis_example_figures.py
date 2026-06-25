#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成毕业论文示例图：
1) 正常样本双视图（frontal + lateral）
2) 攻击前后对比（Original / FGSM / PGD）

输出：
- figures/example_normal_cxr.png
- figures/example_normal_cxr.pdf
- figures/example_attacked_cxr.png
- figures/example_attacked_cxr.pdf

说明：
- 攻击复用项目现有函数 attacks/attacks_image.py。
- FGSM/PGD 参数与论文主实验一致，且在 pixel space 进行。
- 模型使用 image baseline: runs/resnet18/baseline_image/best.pt。
"""

from pathlib import Path
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt

from transforms import get_test_transforms
from models.image_model import build_image_model
from utils import load_checkpoint, set_seed, get_device
from attacks.attacks_image import fgsm_attack, pgd_attack, _denorm_imagenet


# ------------------------------
# 路径配置
# ------------------------------
ROOT = Path("/root/autodl-tmp/code_2type/zhx")
TEST_CSV = ROOT / "data" / "metadata" / "test.csv"
ALL_CSV = ROOT / "data" / "metadata" / "all_samples.csv"
IMAGE_ROOT = ROOT / "images" / "images_normalized"
CKPT = ROOT / "runs" / "resnet18" / "baseline_image" / "best.pt"
FIG_DIR = ROOT / "figures"

# 攻击参数（论文主实验）
FGSM_EPS = 1e-4
PGD_EPS = 1e-4
PGD_ALPHA = 1e-5
PGD_STEPS = 10


# ------------------------------
# 工具函数
# ------------------------------
def pil_to_gray_array(img: Image.Image) -> np.ndarray:
    """PIL 图像转灰度 ndarray，范围 [0,1]。"""
    gray = img.convert("L")
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    return arr


def tensor_norm_to_gray_array(x_norm: torch.Tensor, device: torch.device) -> np.ndarray:
    """
    将 normalized tensor (1,3,H,W) 或 (3,H,W) 反归一化到像素空间 [0,1]，再转灰度 ndarray。
    这里做了反归一化，仅用于可视化，不改变攻击本身。
    """
    if x_norm.dim() == 3:
        x_norm = x_norm.unsqueeze(0)
    x_pixel = _denorm_imagenet(x_norm.to(device), device).clamp(0.0, 1.0)
    x = x_pixel[0].detach().cpu().numpy()  # (3,H,W)
    x = np.transpose(x, (1, 2, 0))  # (H,W,3)
    # RGB -> gray
    gray = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    return gray


def load_sample_images(row: pd.Series) -> Tuple[Image.Image, Image.Image]:
    """按 metadata 的 frontal/lateral 路径加载样本图像。"""
    f_path = IMAGE_ROOT / Path(str(row["frontal_image_path"])).name
    l_path = IMAGE_ROOT / Path(str(row["lateral_image_path"])).name
    frontal = Image.open(f_path)
    lateral = Image.open(l_path)
    return frontal, lateral


def choose_normal_sample() -> pd.Series:
    """优先从 test 选 label=0；若不存在再从 all_samples 选。"""
    test_df = pd.read_csv(TEST_CSV)
    normal_test = test_df[test_df["label"] == 0]
    if len(normal_test) > 0:
        return normal_test.iloc[0]

    all_df = pd.read_csv(ALL_CSV)
    normal_all = all_df[all_df["label"] == 0]
    if len(normal_all) == 0:
        raise RuntimeError("未在 test.csv / all_samples.csv 找到 label=0 样本。")
    return normal_all.iloc[0]


def build_image_eval_model(device: torch.device) -> torch.nn.Module:
    """构建并加载 image baseline 模型。"""
    model = build_image_model(backbone="resnet18", pretrained=False, num_classes=1)
    load_checkpoint(str(CKPT), model, device)
    model = model.to(device)
    model.eval()
    return model


def prepare_tensors_from_row(row: pd.Series, transform, device: torch.device):
    """按项目现有 transform 将 frontal/lateral 转为 normalized tensor。"""
    frontal_img, lateral_img = load_sample_images(row)
    # 模型按 RGB 输入（与 dataset.py 一致）
    f_t = transform(frontal_img.convert("RGB")).unsqueeze(0).to(device)
    l_t = transform(lateral_img.convert("RGB")).unsqueeze(0).to(device)
    y = torch.tensor([int(row["label"])], dtype=torch.long, device=device)
    return f_t, l_t, y


def label_name(label: int) -> str:
    """二分类标签转论文展示文本。"""
    return "Normal" if int(label) == 0 else "Abnormal"


def predict_binary(model: torch.nn.Module, f_t: torch.Tensor, l_t: torch.Tensor) -> Tuple[float, int]:
    with torch.no_grad():
        logits = model(f_t, l_t)
        if logits.dim() == 2 and logits.size(1) == 1:
            logits = logits.squeeze(1)
        prob = torch.sigmoid(logits)[0].item()
        pred = 1 if prob >= 0.5 else 0
    return prob, pred


def find_attack_demo_sample(
    model: torch.nn.Module,
    device: torch.device,
    transform,
    max_scan: int = 200,
) -> Dict[str, Any]:
    """
    从 test 集找一个在图像攻击下预测变化的样本。
    若找不到，则回退到第一个样本。
    """
    df = pd.read_csv(TEST_CSV)
    criterion = nn.BCEWithLogitsLoss()

    best: Optional[Dict[str, Any]] = None
    fallback: Optional[Dict[str, Any]] = None

    for i, (_, row) in enumerate(df.iterrows()):
        if i >= max_scan:
            break
        f_t, l_t, y = prepare_tensors_from_row(row, transform, device)
        prob_o, pred_o = predict_binary(model, f_t, l_t)

        # 生成攻击样本（pixel space，与主实验一致）
        adv_fgsm_f, adv_fgsm_l = fgsm_attack(
            model=model,
            frontal_image=f_t,
            lateral_image=l_t,
            labels=y,
            epsilon=FGSM_EPS,
            loss_fn=criterion,
            device=device,
            extra_args=None,
            eps_space="pixel",
        )
        adv_pgd_f, adv_pgd_l = pgd_attack(
            model=model,
            frontal_image=f_t,
            lateral_image=l_t,
            labels=y,
            epsilon=PGD_EPS,
            alpha=PGD_ALPHA,
            steps=PGD_STEPS,
            loss_fn=criterion,
            device=device,
            extra_args=None,
            eps_space="pixel",
        )

        prob_f, pred_f = predict_binary(model, adv_fgsm_f, adv_fgsm_l)
        prob_p, pred_p = predict_binary(model, adv_pgd_f, adv_pgd_l)

        rec = {
            "row": row,
            "f_t": f_t,
            "l_t": l_t,
            "adv_fgsm_f": adv_fgsm_f,
            "adv_pgd_f": adv_pgd_f,
            "pred": {"orig": pred_o, "fgsm": pred_f, "pgd": pred_p},
            "prob": {"orig": prob_o, "fgsm": prob_f, "pgd": prob_p},
        }

        if fallback is None:
            fallback = rec

        changed = (pred_o != pred_f) or (pred_o != pred_p)
        confidence_shift = max(abs(prob_o - prob_f), abs(prob_o - prob_p))

        # 优先挑“预测翻转”，其次挑置信度变化更大
        if changed:
            return rec

        if best is None:
            best = rec
        else:
            old_shift = max(
                abs(best["prob"]["orig"] - best["prob"]["fgsm"]),
                abs(best["prob"]["orig"] - best["prob"]["pgd"]),
            )
            if confidence_shift > old_shift:
                best = rec

    return best if best is not None else fallback


# ------------------------------
# 作图函数
# ------------------------------
def plot_normal_pair(row: pd.Series):
    """绘制正常样本 frontal+lateral 并排图。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    frontal, lateral = load_sample_images(row)
    f_arr = pil_to_gray_array(frontal)
    l_arr = pil_to_gray_array(lateral)

    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
    })

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), facecolor="white")

    axes[0].imshow(f_arr, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Frontal Chest X-ray", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(l_arr, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Lateral Chest X-ray", fontsize=12)
    axes[1].axis("off")

    fig.tight_layout(pad=1.0)
    out_png = FIG_DIR / "example_normal_cxr.png"
    out_pdf = FIG_DIR / "example_normal_cxr.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[Normal Figure] uid={row['uid']}")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


def plot_attack_triplet(demo: Dict[str, Any], device: torch.device):
    """绘制攻击示例图：Original / FGSM / PGD（frontal）。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    row = demo["row"]

    orig_arr = tensor_norm_to_gray_array(demo["f_t"], device)
    fgsm_arr = tensor_norm_to_gray_array(demo["adv_fgsm_f"], device)
    pgd_arr = tensor_norm_to_gray_array(demo["adv_pgd_f"], device)

    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
    })

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8), facecolor="white")

    axes[0].imshow(orig_arr, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(
        f"Original\nPred: {label_name(demo['pred']['orig'])}, Score: {demo['prob']['orig']:.3f}",
        fontsize=10,
        pad=10,
        linespacing=1.25,
    )
    axes[0].axis("off")

    axes[1].imshow(fgsm_arr, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(
        f"FGSM\nPred: {label_name(demo['pred']['fgsm'])}, Score: {demo['prob']['fgsm']:.3f}",
        fontsize=10,
        pad=10,
        linespacing=1.25,
    )
    axes[1].axis("off")

    axes[2].imshow(pgd_arr, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(
        f"PGD\nPred: {label_name(demo['pred']['pgd'])}, Score: {demo['prob']['pgd']:.3f}",
        fontsize=10,
        pad=10,
        linespacing=1.25,
    )
    axes[2].axis("off")

    gt = int(row["label"])
    fig.suptitle(f"Ground Truth: {label_name(gt)} (Label = {gt})", fontsize=12, y=0.98)
    fig.subplots_adjust(top=0.74, wspace=0.16)

    out_png = FIG_DIR / "example_attacked_cxr.png"
    out_pdf = FIG_DIR / "example_attacked_cxr.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[Attack Figure] uid={row['uid']}")
    print(
        "Predictions: "
        f"orig={demo['pred']['orig']} (p={demo['prob']['orig']:.4f}), "
        f"fgsm={demo['pred']['fgsm']} (p={demo['prob']['fgsm']:.4f}), "
        f"pgd={demo['pred']['pgd']} (p={demo['prob']['pgd']:.4f})"
    )
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


def main():
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    # 1) 正常样本双视图
    normal_row = choose_normal_sample()
    plot_normal_pair(normal_row)

    # 2) 攻击前后示例（优先预测翻转）
    transform = get_test_transforms(image_size=224)
    model = build_image_eval_model(device)
    demo = find_attack_demo_sample(model=model, device=device, transform=transform, max_scan=200)
    if demo is None:
        raise RuntimeError("未能从 test set 中构建攻击示例。")
    plot_attack_triplet(demo, device)


if __name__ == "__main__":
    main()
