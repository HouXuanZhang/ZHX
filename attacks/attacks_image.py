#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: attacks/attacks_image.py

功能 / Purpose:
    阶段5 步骤18 & 19: 实现对图像的对抗攻击函数，用于评估模型在 FGSM / PGD 攻击下的鲁棒性。

输入 / Input:
    - model: 已训练好的模型（可为 image-only 或 multimodal 模型）
    - frontal_image: (B, 3, H, W) 前视图张量
    - lateral_image: (B, 3, H, W) 侧视图张量
    - labels: (B,) 或 (B,1) 真实标签（0/1）
    - epsilon: 扰动大小（在经过 transforms 和 Normalize 之后的张量空间中定义，即 normalized tensor 空间）
    - loss_fn: 损失函数（如 BCEWithLogitsLoss）
    - device: torch.device
    - extra_args: 可选的额外输入（如多模态模型的 text input_ids / attention_mask）

输出 / Output:
    - (adv_frontal, adv_lateral): 对抗后的前/侧视图张量，形状与原输入相同

主要步骤 / Main Steps:
    1. 将输入克隆为可求导张量
    2. 前向计算 loss，并对输入求梯度
    3. FGSM: 单步按 sign(grad) 方向加扰动
    4. PGD: 多步更新，步长 alpha，投影到 epsilon-ball 内（同样在 normalized tensor 空间上操作）

运行方式 / Usage:
    在 evaluate.py 中调用，例如：
        from attacks.attacks_image import fgsm_attack, pgd_attack
        adv_f, adv_l = fgsm_attack(model, f, l, labels, epsilon, loss_fn, device, extra_args=(ids, mask))
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

Tensor = torch.Tensor

# ImageNet 归一化参数，用于 clamp 到有效输入范围（与 transforms.py 一致）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _clamp_to_valid_range(x: Tensor, mean: list, std: list, device: torch.device) -> Tensor:
    """将张量裁剪到 ImageNet 归一化后的有效范围 [(0-m)/s, (1-m)/s] 每通道。"""
    mean_t = torch.tensor(mean, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    low = (0.0 - mean_t) / std_t
    high = (1.0 - mean_t) / std_t
    return torch.clamp(x, low, high)


def _denorm_imagenet(x_norm: Tensor, device: torch.device) -> Tensor:
    """ImageNet 反归一化：normalized -> pixel([0,1])（不做 clamp）。"""
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=x_norm.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=x_norm.dtype).view(1, 3, 1, 1)
    return x_norm * std_t + mean_t


def _norm_imagenet(x_pixel: Tensor, device: torch.device) -> Tensor:
    """ImageNet 归一化：pixel([0,1]) -> normalized。"""
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=x_pixel.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=x_pixel.dtype).view(1, 3, 1, 1)
    return (x_pixel - mean_t) / std_t


def _forward_with_extra(
    model: nn.Module,
    frontal: Tensor,
    lateral: Tensor,
    extra_args: Optional[Tuple[Tensor, ...]] = None,
) -> Tensor:
    """统一的前向辅助函数。extra_args 为空时按 image-only 调用，否则按 multimodal 调用。

    参数:
        model: 被攻击的模型；
        frontal: 前视图张量；
        lateral: 侧视图张量；
        extra_args: 额外参数，如 (input_ids, attention_mask)。
    返回:
        logits 张量 (B,1) 或 (B,)，不做 sigmoid。
    """
    if extra_args is None:
        logits = model(frontal, lateral)
    else:
        logits = model(frontal, lateral, *extra_args)
    return logits


def fgsm_attack(
    model: nn.Module,
    frontal_image: Tensor,
    lateral_image: Tensor,
    labels: Tensor,
    epsilon: float,
    loss_fn: nn.Module,
    device: torch.device,
    extra_args: Optional[Tuple[Tensor, ...]] = None,
    eps_space: str = "norm",
) -> Tuple[Tensor, Tensor]:
    """对图像执行 FGSM 攻击，返回对抗后的 frontal/lateral 图像。

    参数:
        model: 已训练模型；
        frontal_image, lateral_image: 原始图像张量；
        labels: 真实标签 (B,) 或 (B,1)；
        epsilon: 扰动大小；
        loss_fn: 损失函数；
        device: 设备；
        extra_args: 可选额外输入（多模态文本输入）。
        eps_space: epsilon 的空间，"norm" 表示 normalized 空间；"pixel" 表示像素空间 [0,1]。
    返回:
        (adv_frontal, adv_lateral): 对抗样本。
    """
    model.eval()
    labels = labels.to(device)
    if labels.dim() == 2:
        labels = labels.squeeze(1)
    labels_f = labels.float()

    if eps_space not in ("norm", "pixel"):
        raise ValueError(f"eps_space 必须为 'norm' 或 'pixel'，当前: {eps_space}")

    if eps_space == "pixel":
        # 将输入从 normalized 反归一化到像素空间 [0,1]（随后 clamp）
        f0 = _denorm_imagenet(frontal_image.detach().to(device), device).clamp(0.0, 1.0)
        l0 = _denorm_imagenet(lateral_image.detach().to(device), device).clamp(0.0, 1.0)
        f = f0.clone().requires_grad_(True)
        l = l0.clone().requires_grad_(True)

        with torch.enable_grad():
            logits = _forward_with_extra(model, _norm_imagenet(f, device), _norm_imagenet(l, device), extra_args)
            if logits.dim() == 2 and logits.size(1) == 1:
                logits = logits.squeeze(1)
            loss = loss_fn(logits, labels_f)
            loss.backward()
            grad_f = f.grad.sign()
            grad_l = l.grad.sign()

        adv_f = (f + epsilon * grad_f).clamp(0.0, 1.0)
        adv_l = (l + epsilon * grad_l).clamp(0.0, 1.0)

        return _norm_imagenet(adv_f, device).detach(), _norm_imagenet(adv_l, device).detach()

    # eps_space == "norm"：克隆并开启梯度（normalized 空间）
    f = frontal_image.detach().to(device).clone().requires_grad_(True)
    l = lateral_image.detach().to(device).clone().requires_grad_(True)

    with torch.enable_grad():  # 在 no_grad 环境中局部开启梯度
        logits = _forward_with_extra(model, f, l, extra_args)
        if logits.dim() == 2 and logits.size(1) == 1:
            logits = logits.squeeze(1)
        loss = loss_fn(logits, labels_f)
        loss.backward()
        grad_f = f.grad.sign()
        grad_l = l.grad.sign()

    adv_f = f + epsilon * grad_f
    adv_l = l + epsilon * grad_l
    adv_f = _clamp_to_valid_range(adv_f, IMAGENET_MEAN, IMAGENET_STD, device)
    adv_l = _clamp_to_valid_range(adv_l, IMAGENET_MEAN, IMAGENET_STD, device)
    return adv_f.detach(), adv_l.detach()


def pgd_attack(
    model: nn.Module,
    frontal_image: Tensor,
    lateral_image: Tensor,
    labels: Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
    loss_fn: nn.Module,
    device: torch.device,
    extra_args: Optional[Tuple[Tensor, ...]] = None,
    eps_space: str = "norm",
) -> Tuple[Tensor, Tensor]:
    """对图像执行 PGD 攻击（投影梯度下降）。

    参数:
        model: 已训练模型；
        frontal_image, lateral_image: 原始图像张量；
        labels: 真实标签；
        epsilon: L-infinity 范数约束；
        alpha: 每步步长；
        steps: 迭代步数；
        loss_fn: 损失函数；
        device: 设备；
        extra_args: 多模态额外输入。
        eps_space: epsilon/alpha 的空间，"norm" 或 "pixel"。
    返回:
        (adv_frontal, adv_lateral): 对抗样本。
    """
    model.eval()
    labels = labels.to(device)
    if labels.dim() == 2:
        labels = labels.squeeze(1)
    labels_f = labels.float()

    if eps_space not in ("norm", "pixel"):
        raise ValueError(f"eps_space 必须为 'norm' 或 'pixel'，当前: {eps_space}")
    if steps <= 0:
        raise ValueError(f"steps 必须为正整数，当前: {steps}")
    if epsilon < 0:
        raise ValueError(f"epsilon 必须 >= 0，当前: {epsilon}")
    if alpha <= 0:
        raise ValueError(f"alpha 必须 > 0，当前: {alpha}")
    if alpha > epsilon and epsilon > 0:
        # 常见推荐：alpha = epsilon / steps（或 epsilon/4）
        new_alpha = float(epsilon) / float(steps)
        print(f"WARNING: PGD alpha({alpha}) > epsilon({epsilon})，已自动改为 epsilon/steps={new_alpha:.6f}")
        alpha = new_alpha

    if eps_space == "pixel":
        # 像素空间 PGD：在 [0,1] 内更新，并投影到 x0 ± epsilon（像素空间）
        f0 = _denorm_imagenet(frontal_image.detach().to(device), device).clamp(0.0, 1.0)
        l0 = _denorm_imagenet(lateral_image.detach().to(device), device).clamp(0.0, 1.0)
        adv_f = f0.clone()
        adv_l = l0.clone()

        for _ in range(steps):
            adv_f.requires_grad_(True)
            adv_l.requires_grad_(True)
            with torch.enable_grad():
                logits = _forward_with_extra(model, _norm_imagenet(adv_f, device), _norm_imagenet(adv_l, device), extra_args)
                if logits.dim() == 2 and logits.size(1) == 1:
                    logits = logits.squeeze(1)
                loss = loss_fn(logits, labels_f)
                loss.backward()
                grad_f = adv_f.grad.sign()
                grad_l = adv_l.grad.sign()
            adv_f = (adv_f + alpha * grad_f)
            adv_l = (adv_l + alpha * grad_l)
            # 投影回 epsilon-ball（像素空间），并 clamp 到 [0,1]
            adv_f = torch.max(torch.min(adv_f, f0 + epsilon), f0 - epsilon).clamp(0.0, 1.0).detach()
            adv_l = torch.max(torch.min(adv_l, l0 + epsilon), l0 - epsilon).clamp(0.0, 1.0).detach()

        return _norm_imagenet(adv_f, device).detach(), _norm_imagenet(adv_l, device).detach()

    # eps_space == "norm"：初始化为原始图像（normalized 空间）
    f_orig = frontal_image.detach().to(device)
    l_orig = lateral_image.detach().to(device)
    adv_f = f_orig.clone()
    adv_l = l_orig.clone()

    for _ in range(steps):
        adv_f.requires_grad_(True)
        adv_l.requires_grad_(True)
        with torch.enable_grad():
            logits = _forward_with_extra(model, adv_f, adv_l, extra_args)
            if logits.dim() == 2 and logits.size(1) == 1:
                logits = logits.squeeze(1)
            loss = loss_fn(logits, labels_f)
            loss.backward()
            grad_f = adv_f.grad.sign()
            grad_l = adv_l.grad.sign()
        # 梯度步
        adv_f = adv_f + alpha * grad_f
        adv_l = adv_l + alpha * grad_l
        # 投影回 epsilon-ball
        adv_f = torch.max(torch.min(adv_f, f_orig + epsilon), f_orig - epsilon).detach()
        adv_l = torch.max(torch.min(adv_l, l_orig + epsilon), l_orig - epsilon).detach()

    adv_f = _clamp_to_valid_range(adv_f, IMAGENET_MEAN, IMAGENET_STD, device)
    adv_l = _clamp_to_valid_range(adv_l, IMAGENET_MEAN, IMAGENET_STD, device)
    return adv_f, adv_l
