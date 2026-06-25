#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: fusion.py

功能 / Purpose:
    公共融合模块：能量型（energy-based）样本级动态 late fusion。

    基于 QMF-lite 风格的 energy 估计，避免使用固定权重或仅 softmax 最大值做权重。
"""

from __future__ import annotations

import torch
from typing import Tuple


def energy_based_dynamic_fusion(
    z_img: torch.Tensor,
    z_txt: torch.Tensor,
    T_img: float = 1.0,
    T_txt: float = 1.0,
    tau: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    能量型动态融合（QMF-lite 风格）。

    输入：
        z_img: 图像分支 logits，形状通常为 (B, 1)
        z_txt: 文本分支 logits，形状通常为 (B, 1)

    计算：
        E_img = -T_img * logsumexp(z_img / T_img)
        E_txt = -T_txt * logsumexp(z_txt / T_txt)
        s_img = -E_img
        s_txt = -E_txt
        weights = softmax([s_img, s_txt] / tau) -> (B, 2)
        z_fuse = w_img * z_img + w_txt * z_txt

    返回：
        (z_fuse, w_img, w_txt)
    """
    if z_img.shape != z_txt.shape:
        raise ValueError(f"z_img 与 z_txt shape 不一致: {z_img.shape} vs {z_txt.shape}")

    # 约束/约定：这里的 fusion 针对当前项目的二分类 logits (B,1) / (B,C) 都可广播工作，
    # 但最终训练仍以 z_fuse 与 BCEWithLogitsLoss 配套为主。
    if z_img.dim() == 1:
        z_img = z_img.unsqueeze(1)
    if z_txt.dim() == 1:
        z_txt = z_txt.unsqueeze(1)

    # energy 估计（logsumexp 建议在类别维度上做，这里取 dim=1）
    E_img = -T_img * torch.logsumexp(z_img / T_img, dim=1, keepdim=True)
    E_txt = -T_txt * torch.logsumexp(z_txt / T_txt, dim=1, keepdim=True)

    s_img = -E_img
    s_txt = -E_txt

    # (B, 2)
    scores = torch.cat([s_img, s_txt], dim=1) / tau
    weights = torch.softmax(scores, dim=1)

    w_img = weights[:, 0:1]
    w_txt = weights[:, 1:2]

    z_fuse = w_img * z_img + w_txt * z_txt
    return z_fuse, w_img, w_txt

