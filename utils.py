#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: utils.py

功能 / Purpose:
    阶段3 步骤9：训练辅助工具。固定随机种子、accuracy/F1 计算、日志打印、checkpoint 保存与加载。

输入 / Input:
    - 被 train_baseline.py、evaluate.py 等调用；无独立命令行入口

输出 / Output:
    - 提供 set_seed、accuracy、f1_score、save_checkpoint、load_checkpoint 等函数

主要步骤 / Main Steps:
    1. set_seed(seed)：torch、numpy、random 等
    2. accuracy / f1_score：根据 logits 与 label 计算
    3. save_checkpoint：仅保存 best 权重与必要信息
    4. load_checkpoint：加载 best.pt 用于评估

运行方式 / Usage:
    from utils import set_seed, accuracy, f1_score, save_checkpoint, load_checkpoint
"""

import os
import random
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import numpy as np


def set_seed(seed: int = 42) -> None:
    """
    固定随机种子，保证可复现。
    参数: seed — 整数。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 以下为可选的确定性行为（可能略降性能）
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """优先 cuda，不可用时回退到 cpu。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def accuracy(logits: torch.Tensor, labels: torch.Tensor, thresh: float = 0.5) -> float:
    """
    二分类准确率：logits (B,1) 经 sigmoid 后与 thresh 比较，与 labels (B,) 一致的比例。
    参数: logits — 模型输出；labels — 0/1 长整型；thresh — 二值化阈值。
    返回: 0~1 的标量。
    """
    if logits.dim() == 2:
        logits = logits.squeeze(1)
    preds = (torch.sigmoid(logits) >= thresh).long()
    if labels.dim() == 2:
        labels = labels.squeeze(1)
    return (preds == labels).float().mean().item()


def f1_score(logits: torch.Tensor, labels: torch.Tensor, thresh: float = 0.5) -> float:
    """
    二分类 F1（宏平均：正负类 F1 的算术平均，二类时等价于 binary F1）。
    参数: logits (B,1)，labels (B,)；thresh — 二值化阈值。
    返回: 标量 F1。
    """
    if logits.dim() == 2:
        logits = logits.squeeze(1)
    preds = (torch.sigmoid(logits) >= thresh).long()
    if labels.dim() == 2:
        labels = labels.squeeze(1)
    tp = ((preds == 1) & (labels == 1)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()
    if tp + fp == 0:
        prec = 0.0
    else:
        prec = tp / (tp + fp)
    if tp + fn == 0:
        rec = 0.0
    else:
        rec = tp / (tp + fn)
    if prec + rec == 0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metric: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    保存 checkpoint；阶段3 仅保存 best，path 一般为 runs/xxx/best.pt。
    参数: path — 文件路径；model — 模型；optimizer/epoch/metric/extra — 可选保存。
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {"model_state_dict": model.state_dict()}
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    if epoch is not None:
        state["epoch"] = epoch
    if metric is not None:
        state["metric"] = metric
    if extra:
        state["extra"] = extra
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, Any]:
    """
    加载 checkpoint。若 optimizer 不为 None 则尝试加载 optimizer 状态。
    参数: path — best.pt 等；model — 模型；device；optimizer — 可选。
    返回: 含 epoch、metric 等键的 dict（若无则为空）。
    """
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    return {k: v for k, v in state.items() if k not in ("model_state_dict", "optimizer_state_dict")}
