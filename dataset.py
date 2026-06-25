#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: dataset.py

功能 / Purpose:
    阶段2 步骤6：实现 PyTorch Dataset，按 csv 加载 frontal/lateral 图像与文本，做预处理与编码，供训练/评估直接使用。

输入 / Input:
    - 某份划分 CSV（train.csv / val.csv / test.csv），列：uid, frontal_image_path, lateral_image_path, text_caption, label
    - 图像根目录（image_root），与 csv 中的 *_image_path 拼接得到实际路径
    - 图像 transform（来自 transforms.py）
    - 文本 tokenizer（如 BERT tokenizer）

输出 / Output:
    - 每个样本返回 dict：frontal_image, lateral_image, input_ids, attention_mask, label（均为 tensor，除 label 为 int）

主要步骤 / Main Steps:
    1. 读取 CSV
    2. __getitem__：根据 image_root + 路径加载图像并做 transform；对 text_caption 做 tokenize；返回统一字典

运行方式 / Usage:
    在训练脚本中实例化：IndianaDataset(csv_path, image_root, transform, tokenizer, max_length=128)
    或使用 get_dataloaders() 辅助函数（需在脚本中实现或本文件提供）。
"""

from pathlib import Path
from typing import Optional, Union, Callable
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

ZHX_ROOT = Path(__file__).resolve().parent


class IndianaDataset(Dataset):
    """
    多模态 Indiana 数据集：frontal 图 + lateral 图 + 文本 → 二分类 label。
    图像路径为 csv 中的文件名，与 image_root 拼接；文本由 tokenizer 编码。
    """

    def __init__(
        self,
        csv_path: Union[str, Path],
        image_root: Union[str, Path],
        transform: Callable,
        tokenizer,
        max_length: int = 128,
    ):
        """
        参数:
            csv_path — train/val/test.csv 路径；
            image_root — 图像根目录，与 csv 中 frontal_image_path/lateral_image_path（文件名）拼接；
            transform — 图像预处理（来自 transforms.get_*_transforms()）；
            tokenizer — 文本 tokenizer，需有 __call__ 返回 input_ids, attention_mask；
            max_length — 文本最大 token 长度。
        """
        self.csv_path = Path(csv_path)
        self.image_root = Path(image_root)
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.df = pd.read_csv(self.csv_path)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        # 图像：路径为文件名，与 image_root 拼接
        fname_f = row["frontal_image_path"]
        fname_l = row["lateral_image_path"]
        path_f = self.image_root / Path(fname_f).name
        path_l = self.image_root / Path(fname_l).name
        img_f = Image.open(path_f).convert("RGB")
        img_l = Image.open(path_l).convert("RGB")
        frontal_image = self.transform(img_f)
        lateral_image = self.transform(img_l)
        # 文本
        text = str(row["text_caption"]) if pd.notna(row["text_caption"]) else ""
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        label = int(row["label"])
        return {
            "frontal_image": frontal_image,
            "lateral_image": lateral_image,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.tensor(label, dtype=torch.long),
        }


def get_dataloaders(
    metadata_dir: Union[str, Path],
    image_root: Union[str, Path],
    tokenizer,
    batch_size: int = 32,
    num_workers: int = 0,
    max_length: int = 128,
    image_size: int = 224,
):
    """
    构造 train / val / test 的 DataLoader，使用本项目的 transforms 与 IndianaDataset。
    参数:
        metadata_dir — 存放 train.csv / val.csv / test.csv 的目录（如 data/metadata）；
        image_root — 图像根目录；
        tokenizer — 文本 tokenizer；
        batch_size — 批大小；
        num_workers — DataLoader 进程数；
        max_length — 文本最大长度；
        image_size — 图像 resize 边长。
    返回: (train_loader, val_loader, test_loader)。
    """
    from torch.utils.data import DataLoader
    from transforms import get_train_transforms, get_val_transforms

    metadata_dir = Path(metadata_dir)
    image_root = Path(image_root)
    train_ds = IndianaDataset(
        metadata_dir / "train.csv",
        image_root,
        get_train_transforms(image_size),
        tokenizer,
        max_length=max_length,
    )
    val_ds = IndianaDataset(
        metadata_dir / "val.csv",
        image_root,
        get_val_transforms(image_size),
        tokenizer,
        max_length=max_length,
    )
    test_ds = IndianaDataset(
        metadata_dir / "test.csv",
        image_root,
        get_val_transforms(image_size),
        tokenizer,
        max_length=max_length,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, val_loader, test_loader
