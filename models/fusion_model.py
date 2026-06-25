#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: models/fusion_model.py

功能 / Purpose:
    阶段4 步骤13 & 14: 多模态 late fusion 模型。
    - EqualLateFusionModel: 等权重 late fusion (0.5 * logits_img + 0.5 * logits_txt)
    - WeightedLateFusionModel: 可学习权重 late fusion，softmax 约束 w_img, w_txt >= 0 且和为 1。

    使用 logits-level late fusion: 分别得到图像 logits 与文本 logits，
    然后做加权求和得到最终 logits，便于和单模态 baseline 对齐。

输入 / Input:
    - frontal_image: (B, 3, H, W)
    - lateral_image: (B, 3, H, W)
    - input_ids: (B, L)
    - attention_mask: (B, L)

输出 / Output:
    - logits: (B, 1)，与 BCEWithLogitsLoss 配套

主要步骤 / Main Steps:
    1. 图像分支: ResNet18 backbone 提取 frontal/lateral 特征 -> concat -> 线性层得到图像 logits
    2. 文本分支: 本地 BioClinicalBERT encoder 取 [CLS] -> 线性层得到文本 logits
    3. Equal 模型: logits = 0.5 * logits_img + 0.5 * logits_txt
    4. Weighted 模型: 学习 alpha，经 softmax 得到 w_img, w_txt，再做加权和

运行方式 / Usage:
    在 train_baseline.py / evaluate.py 中:
        from models.fusion_model import build_equal_fusion_model, build_weighted_fusion_model
"""

import torch
import torch.nn as nn
from typing import Optional
from fusion import energy_based_dynamic_fusion

from .image_model import _get_backbone, DEFAULT_BACKBONE as IMG_DEFAULT_BACKBONE
from .text_model import _load_bert_from_local, DEFAULT_BERT_PATH as TXT_DEFAULT_BERT_PATH


class _ImageBranch(nn.Module):
    """图像分支: 双路 ResNet backbone + 线性层输出 logits_img。"""

    def __init__(self, backbone: str = IMG_DEFAULT_BACKBONE, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        feat_dim = 512 if backbone.lower() in ("resnet18", "resnet34") else 2048
        self.encoder = _get_backbone(backbone, pretrained=pretrained)
        self.head = nn.Linear(feat_dim * 2, 1)

    def forward(self, frontal_image: torch.Tensor, lateral_image: torch.Tensor) -> torch.Tensor:
        z_f = self.encoder(frontal_image)
        z_l = self.encoder(lateral_image)
        z = torch.cat([z_f, z_l], dim=1)
        return self.head(z)  # (B,1)


class _TextBranch(nn.Module):
    """文本分支: BioClinicalBERT encoder + 线性层输出 logits_txt。"""

    def __init__(self, bert_path: str = TXT_DEFAULT_BERT_PATH):
        super().__init__()
        self.encoder = _load_bert_from_local(bert_path)
        hidden_size = self.encoder.config.hidden_size
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return self.head(cls)  # (B,1)


class EqualLateFusionModel(nn.Module):
    """等权重 late fusion: logits = 0.5 * logits_img + 0.5 * logits_txt。"""

    def __init__(
        self,
        image_backbone: str = IMG_DEFAULT_BACKBONE,
        image_pretrained: bool = True,
        bert_path: str = TXT_DEFAULT_BERT_PATH,
    ):
        super().__init__()
        self.image_branch = _ImageBranch(backbone=image_backbone, pretrained=image_pretrained)
        self.text_branch = _TextBranch(bert_path=bert_path)

    def forward(
        self,
        frontal_image: torch.Tensor,
        lateral_image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits_img = self.image_branch(frontal_image, lateral_image)  # (B,1)
        logits_txt = self.text_branch(input_ids, attention_mask)      # (B,1)
        return 0.5 * logits_img + 0.5 * logits_txt


class WeightedLateFusionModel(nn.Module):
    """可学习权重 late fusion: softmax(alpha) -> w_img, w_txt，再做加权和。"""

    def __init__(
        self,
        image_backbone: str = IMG_DEFAULT_BACKBONE,
        image_pretrained: bool = True,
        bert_path: str = TXT_DEFAULT_BERT_PATH,
    ):
        super().__init__()
        self.image_branch = _ImageBranch(backbone=image_backbone, pretrained=image_pretrained)
        self.text_branch = _TextBranch(bert_path=bert_path)
        # alpha 初始化为 0 -> 初始 w_img = w_txt = 0.5
        self.alpha = nn.Parameter(torch.zeros(2))

    def forward(
        self,
        frontal_image: torch.Tensor,
        lateral_image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits_img = self.image_branch(frontal_image, lateral_image)  # (B,1)
        logits_txt = self.text_branch(input_ids, attention_mask)      # (B,1)
        weights = torch.softmax(self.alpha, dim=0)  # (2,)
        w_img, w_txt = weights[0], weights[1]
        return w_img * logits_img + w_txt * logits_txt


class DynamicLateFusionModel(nn.Module):
    """
    能量型动态 late fusion（QMF-lite 风格）：
        z_fuse = w_img * z_img + w_txt * z_txt
    其中 w_img/w_txt 由 energy-based dynamic fusion 给出（样本级权重）。
    """

    def __init__(
        self,
        image_backbone: str = IMG_DEFAULT_BACKBONE,
        image_pretrained: bool = True,
        bert_path: str = TXT_DEFAULT_BERT_PATH,
        T_img: float = 1.0,
        T_txt: float = 1.0,
        tau: float = 2.0,
    ):
        super().__init__()
        self.image_branch = _ImageBranch(backbone=image_backbone, pretrained=image_pretrained)
        self.text_branch = _TextBranch(bert_path=bert_path)

        self.T_img = float(T_img)
        self.T_txt = float(T_txt)
        self.tau = float(tau)

        # 训练时可读取的最后一次 forward 权重（默认不依赖它，训练脚本会用 return_weights=True）
        self.last_w_img: Optional[torch.Tensor] = None
        self.last_w_txt: Optional[torch.Tensor] = None

    def forward(
        self,
        frontal_image: torch.Tensor,
        lateral_image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ):
        logits_img = self.image_branch(frontal_image, lateral_image)  # (B,1)
        logits_txt = self.text_branch(input_ids, attention_mask)      # (B,1)

        logits_fuse, w_img, w_txt = energy_based_dynamic_fusion(
            z_img=logits_img,
            z_txt=logits_txt,
            T_img=self.T_img,
            T_txt=self.T_txt,
            tau=self.tau,
        )

        self.last_w_img = w_img.detach()
        self.last_w_txt = w_txt.detach()

        if return_weights:
            # 返回辅助训练所需的 z_img/z_txt，方便 loss 里使用
            return logits_fuse, logits_img, logits_txt, w_img, w_txt
        return logits_fuse


def build_equal_fusion_model(
    image_backbone: str = IMG_DEFAULT_BACKBONE,
    image_pretrained: bool = True,
    bert_path: str = TXT_DEFAULT_BERT_PATH,
) -> EqualLateFusionModel:
    """构造 EqualLateFusionModel。"""
    return EqualLateFusionModel(
        image_backbone=image_backbone,
        image_pretrained=image_pretrained,
        bert_path=bert_path,
    )


def build_weighted_fusion_model(
    image_backbone: str = IMG_DEFAULT_BACKBONE,
    image_pretrained: bool = True,
    bert_path: str = TXT_DEFAULT_BERT_PATH,
) -> WeightedLateFusionModel:
    """构造 WeightedLateFusionModel。"""
    return WeightedLateFusionModel(
        image_backbone=image_backbone,
        image_pretrained=image_pretrained,
        bert_path=bert_path,
    )


def build_dynamic_fusion_model(
    image_backbone: str = IMG_DEFAULT_BACKBONE,
    image_pretrained: bool = True,
    bert_path: str = TXT_DEFAULT_BERT_PATH,
    T_img: float = 1.0,
    T_txt: float = 1.0,
    tau: float = 2.0,
) -> DynamicLateFusionModel:
    """构造 DynamicLateFusionModel。"""
    return DynamicLateFusionModel(
        image_backbone=image_backbone,
        image_pretrained=image_pretrained,
        bert_path=bert_path,
        T_img=T_img,
        T_txt=T_txt,
        tau=tau,
    )
