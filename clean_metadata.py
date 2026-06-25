#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: clean_metadata.py

功能 / Purpose:
    阶段1 步骤3（可选）：对已生成的 all_samples.csv 做二次过滤。
    用于追加规则（如最小文本长度、按图像文件存在性过滤），覆盖写回 all_samples.csv。

输入 / Input:
    - data/metadata/all_samples.csv（须已由 prepare_indiana_dataset.py 生成）
    - 可选命令行参数：--min-text-len, --check-path, --image-root

输出 / Output:
    - 覆盖写入 data/metadata/all_samples.csv

主要步骤 / Main Steps:
    1. 读取 all_samples.csv
    2. 按 --min-text-len 过滤文本过短样本
    3. 若 --check-path，过滤图像路径不存在的样本
    4. 覆盖保存

运行方式 / Usage:
    cd code_2type/zhx && python clean_metadata.py
    python clean_metadata.py --min-text-len 10 [--check-path] [--image-root PATH]
"""

import argparse
from pathlib import Path
import pandas as pd

ZHX_ROOT = Path(__file__).resolve().parent
ALL_SAMPLES = ZHX_ROOT / "data" / "metadata" / "all_samples.csv"


def main():
    parser = argparse.ArgumentParser(description="对 all_samples.csv 二次清洗")
    parser.add_argument("--min-text-len", type=int, default=1, help="text_caption 最小长度")
    parser.add_argument("--check-path", action="store_true", help="过滤掉图像文件不存在的行")
    parser.add_argument("--image-root", type=str, default=None)
    args = parser.parse_args()

    if not ALL_SAMPLES.exists():
        print(f"未找到 {ALL_SAMPLES}，请先运行 prepare_indiana_dataset.py")
        return
    df = pd.read_csv(ALL_SAMPLES)
    n0 = len(df)
    print(f"读取 {ALL_SAMPLES}，行数: {n0}")

    # 文本长度
    df = df[df["text_caption"].fillna("").str.len() >= args.min_text_len]
    n1 = len(df)
    print(f"剔除文本过短后: {n1} (剔除 {n0 - n1})")

    # 可选：路径存在性
    if args.check_path:
        root = Path(args.image_root) if args.image_root else ZHX_ROOT
        if not root.exists():
            root = ZHX_ROOT
        def both_exist(row):
            f = root / Path(row["frontal_image_path"]).name
            l = root / Path(row["lateral_image_path"]).name
            return f.exists() and l.exists()
        mask = df.apply(both_exist, axis=1)
        dropped = (~mask).sum()
        df = df[mask]
        print(f"剔除路径不存在后: {len(df)} (剔除 {dropped})")

    df.to_csv(ALL_SAMPLES, index=False)
    print(f"保留样本数: {len(df)}，已覆盖保存 {ALL_SAMPLES}")


if __name__ == "__main__":
    main()
