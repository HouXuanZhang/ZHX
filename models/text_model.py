#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: models/text_model.py

功能 / Purpose:
    阶段3 步骤8：文本单模态模型 MT。BERT/ BioClinicalBERT 取 [CLS] 表示后接全连接层做二分类。
    默认从本地路径加载 BioClinicalBERT，支持 --bert-path 可配置，不走在线下载。

输入 / Input:
    - 训练/评估时由 DataLoader 提供 batch：input_ids, attention_mask, label

输出 / Output:
    - logits: (B, 1)，与 BCEWithLogitsLoss 配套

主要步骤 / Main Steps:
    1. 从本地目录加载 BERT 与 tokenizer（transformers from_pretrained(本地路径)）
    2. 前向取 [CLS] 表示
    3. 全连接层输出二分类 logits

运行方式 / Usage:
    在 train_baseline.py / evaluate.py 中：from models.text_model import TextModel, get_tokenizer_and_model
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple, Optional

# 默认本地 BioClinicalBERT 路径（与 train_baseline / evaluate 的 --bert-path 一致）
DEFAULT_BERT_PATH = "/root/Bio_clinicalBert"


def _load_tokenizer_from_local(path: str) -> "PreTrainedTokenizer":
    """从本地目录加载 tokenizer；优先 BertTokenizer 以兼容仅有 vocab.txt 的目录。"""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"BERT 路径不存在: {path}")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    except Exception:
        from transformers import BertTokenizer
        return BertTokenizer.from_pretrained(str(path), local_files_only=True)


def _load_bert_from_local(path: str) -> "PreTrainedModel":
    """从本地目录加载 BERT  encoder（不加载分类头），使用 transformers from_pretrained。"""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"BERT 路径不存在: {path}")
    from transformers import AutoModel
    return AutoModel.from_pretrained(str(path), local_files_only=True)


def get_tokenizer_and_model(
    bert_path: str = DEFAULT_BERT_PATH,
) -> Tuple["PreTrainedTokenizer", "PreTrainedModel"]:
    """
    从本地路径加载 tokenizer 与 BERT 模型（仅 encoder）。
    参数: bert_path — 本地目录，如 /root/Bio_clinicalBert。
    返回: (tokenizer, bert_encoder)。
    """
    tokenizer = _load_tokenizer_from_local(bert_path)
    encoder = _load_bert_from_local(bert_path)
    return tokenizer, encoder


class TextModel(nn.Module):
    """
    文本单模态模型：BERT [CLS] -> FC -> 二分类 logits。
    """

    def __init__(
        self,
        bert_path: str = DEFAULT_BERT_PATH,
        num_classes: int = 1,
        dropout: float = 0.1,
    ):
        """
        参数:
            bert_path — 本地 BERT 目录；
            num_classes — 输出维度，1 表示二分类单输出；
            dropout — 分类头前 dropout。
        """
        super().__init__()
        self.encoder = _load_bert_from_local(bert_path)
        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        参数: input_ids (B, L)，attention_mask (B, L)。
        返回: logits (B, num_classes)。
        """
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # (B, hidden_size)
        return self.classifier(cls)


def build_text_model(
    bert_path: str = DEFAULT_BERT_PATH,
    num_classes: int = 1,
    dropout: float = 0.1,
) -> TextModel:
    """
    构造 TextModel。
    参数: bert_path — 本地 BERT 目录；num_classes、dropout 同 TextModel。
    返回: TextModel 实例。
    """
    return TextModel(bert_path=bert_path, num_classes=num_classes, dropout=dropout)
