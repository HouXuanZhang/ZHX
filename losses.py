#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: losses.py

功能 / Purpose:
    阶段3 步骤9：二分类 loss 定义。当前为 BCEWithLogitsLoss，后续可扩展对抗训练 loss。

输入 / Input:
    - 训练时由 train_baseline.py 传入 logits 与 label

输出 / Output:
    - 标量 loss tensor

主要步骤 / Main Steps:
    1. BCEWithLogitsLoss：logits (B,1)，label (B,) 或 (B,1) float

运行方式 / Usage:
    在训练脚本中：from losses import get_bce_loss；criterion = get_bce_loss()
"""

import torch
import torch.nn as nn
from typing import Optional


def get_bce_loss(pos_weight: Optional[torch.Tensor] = None) -> nn.Module:
    """
    返回 BCEWithLogitsLoss，用于二分类。
    参数: pos_weight — 正类权重，用于类别不平衡时；None 表示等权。
    返回: nn.BCEWithLogitsLoss 实例。
    """
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def compute_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    criterion: Optional[nn.Module] = None,
) -> torch.Tensor:
    """
    计算 BCE loss。logits 为 (B, 1)，labels 为 (B,) long 或 (B, 1) float。
    参数: logits — 模型输出；labels — 0/1 标签；criterion — 若为 None 则临时创建 BCEWithLogitsLoss。
    返回: 标量 loss。
    """
    if criterion is None:
        criterion = get_bce_loss()
    if logits.dim() == 2:
        logits = logits.squeeze(1)
    if labels.dtype != torch.float32:
        labels = labels.float()
    if labels.dim() == 2:
        labels = labels.squeeze(1)
    return criterion(logits, labels)


def compute_multimodal_clean_loss(
    z_fuse: torch.Tensor,
    z_img: torch.Tensor,
    z_txt: torch.Tensor,
    labels: torch.Tensor,
    lambda_uni: float = 0.2,
    criterion: Optional[nn.Module] = None,
) -> torch.Tensor:
    """
    多模态（clean）训练可复用 loss：
        L = CE(z_fuse, y) + lambda_uni * ( CE(z_img, y) + CE(z_txt, y) )

    这里的 CE 对应当前项目的二分类 BCEWithLogitsLoss。

    参数：
        z_fuse: 融合后的 logits
        z_img: 图像分支 logits
        z_txt: 文本分支 logits
        labels: 0/1 标签，支持 int/long 或 float
        lambda_uni: 单模态辅助项权重
        criterion: 可选 BCEWithLogitsLoss 实例
    """
    loss_fuse = compute_bce_loss(z_fuse, labels, criterion=criterion)
    loss_img = compute_bce_loss(z_img, labels, criterion=criterion)
    loss_txt = compute_bce_loss(z_txt, labels, criterion=criterion)
    return loss_fuse + lambda_uni * (loss_img + loss_txt)
