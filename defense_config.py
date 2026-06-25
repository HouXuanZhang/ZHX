#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: defense_config.py

功能 / Purpose:
    统一 defense/融合相关超参数配置。
    第一轮（MM-dynamic）主要用到 T_img/T_txt/tau/lambda_uni；
    第二轮/对抗训练会复用 beta、fgsm epsilon、text synonym ratio 等预留项。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DefenseConfig:
    # energy-based dynamic fusion temperature
    T_img: float = 1.0
    T_txt: float = 1.0
    tau: float = 2.0

    # multimodal clean loss weight for auxiliary single-modal CE terms
    lambda_uni: float = 0.2

    # adv training mixture weight (第二轮会用到)
    beta: float = 0.5

    # reserved: image attack strength (第二轮会用到)
    fgsm_epsilon: float = 0.0001

    # reserved: text synonym replacement ratio (第二轮会用到)
    text_synonym_ratio: float = 0.2

