#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: transforms.py

功能 / Purpose:
    阶段2 步骤5：定义训练/验证/测试时的图像预处理流程，供 Dataset 与后续模型统一调用。

输入 / Input:
    无（被其他模块 import 调用）。

输出 / Output:
    - get_train_transforms() / get_val_transforms() / get_test_transforms() 返回的 torchvision Transform。

主要步骤 / Main Steps:
    1. 训练：Resize、随机裁剪/翻转等（可选）、ToTensor、Normalize（ImageNet 均值方差）
    2. 验证/测试：Resize、ToTensor、Normalize（与训练一致，无数据增强）

运行方式 / Usage:
    在 dataset.py 或训练脚本中：from transforms import get_train_transforms, get_val_transforms, get_test_transforms
"""

import torchvision.transforms as T

# 默认图像尺寸（与 ImageNet 预训练一致，便于后续用预训练 CNN）
DEFAULT_IMAGE_SIZE = 224
# ImageNet 归一化（若使用其他预训练权重，可在此修改）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = DEFAULT_IMAGE_SIZE):
    """
    训练集图像预处理：Resize、随机水平翻转、ToTensor、Normalize。
    参数: image_size — 目标边长（正方形）。
    返回: torchvision.transforms.Compose。
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms(image_size: int = DEFAULT_IMAGE_SIZE):
    """
    验证集图像预处理：仅 Resize、ToTensor、Normalize，无增强。
    参数: image_size — 目标边长。
    返回: torchvision.transforms.Compose。
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_test_transforms(image_size: int = DEFAULT_IMAGE_SIZE):
    """
    测试集图像预处理：与验证集相同。
    参数: image_size — 目标边长。
    返回: torchvision.transforms.Compose。
    """
    return get_val_transforms(image_size)
