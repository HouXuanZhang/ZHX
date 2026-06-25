#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: models/image_model.py

功能 / Purpose:
    阶段3 步骤7：图像单模态模型 MI。双路 CNN（frontal + lateral）特征拼接后接分类头，输出二分类 logits。
    使用 ResNet18 + ImageNet 预训练；backbone 可配置，当前默认 resnet18。

输入 / Input:
    - 训练/评估时由 DataLoader 提供 batch：frontal_image, lateral_image, label（其余键可选忽略）

输出 / Output:
    - logits: (B, 2) 或 (B, 1)，本实现为 (B, 1) 与 BCEWithLogitsLoss 配套

主要步骤 / Main Steps:
    1. 用预训练 CNN 分别提取 frontal、lateral 特征
    2. concat 两路特征
    3. 全连接层输出二分类 logits

运行方式 / Usage:
    在 train_baseline.py / evaluate.py 中：from models.image_model import ImageModel
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional
from pathlib import Path

# 当前文件所在目录：.../zhx/models
_THIS_DIR = Path(__file__).resolve().parent
# 项目根目录：.../zhx
ZHX_ROOT = _THIS_DIR.parent

# 默认 backbone 名称：与论文一致，使用 SE-ResNet-154
# 若希望使用 ResNet18，可在命令行通过 --backbone resnet18 显式指定
DEFAULT_BACKBONE = "seresnet154"


def _get_backbone(name: str, pretrained: bool = True):
    """
    根据名称返回 backbone（去掉最后一层 FC 或直接返回特征提取器）。
    参数: name — 如 seresnet154, resnet18, resnet50；pretrained — 是否加载 ImageNet 预训练。
    返回: nn.Module，输出为特征向量（未展平）。
    """
    name = name.lower().strip()
    try:
        if name in ("seresnet154", "se-resnet-154", "seresnet152", "seresnet152d"):
            # 统一使用 timm 的 seresnet152d 结构，并从本地 pre_trained/pytorch_model.bin 加载预训练权重
            try:
                import timm
            except ImportError as e:
                raise ImportError(
                    "使用 SE-ResNet-152d 作为 backbone 需要安装 timm 库：pip install timm"
                ) from e
            m = timm.create_model("seresnet152d", pretrained=False, num_classes=0, global_pool="avg")
            if pretrained:
                ckpt = ZHX_ROOT / "pre_trained" / "pytorch_model.bin"
                state = torch.load(ckpt, map_location="cpu")
                m.load_state_dict(state, strict=False)
        elif name in ("seresnet200d", "seresnet269d"):
            try:
                import timm
            except ImportError as e:
                raise ImportError("使用 timm backbone 需要安装 timm 库：pip install timm") from e
            m = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="avg")
        elif name == "resnet18":
            # 优先从本地预训练权重加载，避免在线下载失败
            m = models.resnet18(weights=None)
            if pretrained:
                ckpt = ZHX_ROOT / "pre_trained" / "resnet18-f37072fd.pth"
                state = torch.load(ckpt, map_location="cpu")
                m.load_state_dict(state, strict=False)
        elif name == "resnet50":
            w = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.resnet50(weights=w)
        else:
            raise ValueError(f"不支持的 backbone: {name}，可选 seresnet154/152d/200d/269d, resnet18, resnet50")
    except AttributeError:
        # 旧版 torchvision 无 Weights 枚举，用 pretrained 参数
        if name == "resnet18":
            m = models.resnet18(pretrained=pretrained)
        elif name == "resnet50":
            m = models.resnet50(pretrained=pretrained)
        else:
            raise ValueError(f"不支持的 backbone: {name}")
    # 对 torchvision 的 ResNet 去掉最后一层 FC；timm 的 seresnet154 在 num_classes=0 时已为特征提取器
    if hasattr(m, "fc") and isinstance(m.fc, nn.Linear):
        m.fc = nn.Identity()
    return m


class ImageModel(nn.Module):
    """
    图像单模态模型：frontal + lateral 双路 CNN，特征 concat 后二分类。
    """

    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        pretrained: bool = True,
        num_classes: int = 1,
        dropout: float = 0.1,
    ):
        """
        参数:
            backbone — 骨干网络名，默认 resnet18；
            pretrained — 是否使用 ImageNet 预训练；
            num_classes — 输出类别数，1 表示二分类单输出（BCEWithLogitsLoss）；
            dropout — 分类头前 dropout。
        """
        super().__init__()
        self.backbone_name = backbone
        feat_dim = 512 if backbone.lower() in ("resnet18", "resnet34") else 2048
        self.encoder = _get_backbone(backbone, pretrained=pretrained)
        # 双路共享同一 backbone 权重（两张图分别前向）
        self.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim * 2, num_classes),  # concat frontal + lateral
        )
        self._feat_dim = feat_dim

    def forward(self, frontal_image: torch.Tensor, lateral_image: torch.Tensor) -> torch.Tensor:
        """
        参数: frontal_image — (B, 3, H, W)；lateral_image — (B, 3, H, W)。
        返回: logits (B, num_classes)，num_classes=1 时为 (B, 1)。
        """
        z_f = self.encoder(frontal_image)   # (B, feat_dim)
        z_l = self.encoder(lateral_image)  # (B, feat_dim)
        z = torch.cat([z_f, z_l], dim=1)   # (B, feat_dim*2)
        return self.fc(z)


def build_image_model(
    backbone: str = DEFAULT_BACKBONE,
    pretrained: bool = True,
    num_classes: int = 1,
    dropout: float = 0.1,
) -> ImageModel:
    """
    构造 ImageModel，便于统一入口。
    参数: 同 ImageModel.__init__。
    返回: ImageModel 实例。
    """
    return ImageModel(
        backbone=backbone,
        pretrained=pretrained,
        num_classes=num_classes,
        dropout=dropout,
    )
