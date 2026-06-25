#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: split_dataset.py

功能 / Purpose:
    阶段2 步骤4：将 all_samples.csv 按比例划分为 train / val / test，支持分层抽样，保证可复现。

输入 / Input:
    - data/metadata/all_samples.csv（须已由 prepare_indiana_dataset.py 生成）
    - 可选命令行参数：--seed, --ratios, --no-stratify, --out-dir

输出 / Output:
    - data/metadata/train.csv
    - data/metadata/val.csv
    - data/metadata/test.csv

主要步骤 / Main Steps:
    1. 读取 all_samples.csv
    2. 按固定随机种子、比例（默认 70/10/20）划分；默认按 label 分层
    3. 写出 train.csv / val.csv / test.csv

运行方式 / Usage:
    cd code_2type/zhx && python split_dataset.py
    python split_dataset.py [--seed 42] [--ratios 0.7 0.1 0.2] [--no-stratify] [--out-dir DIR]
"""

import argparse
from pathlib import Path
import pandas as pd

ZHX_ROOT = Path(__file__).resolve().parent
DEFAULT_ALL_SAMPLES = ZHX_ROOT / "data" / "metadata" / "all_samples.csv"
DEFAULT_OUT_DIR = ZHX_ROOT / "data" / "metadata"


def load_metadata(csv_path: Path) -> pd.DataFrame:
    """
    读取统一 metadata CSV。
    参数: csv_path — all_samples.csv 路径。
    返回: DataFrame。
    """
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError(f"CSV 需包含列 label: {csv_path}")
    return df


def split_data(
    df: pd.DataFrame,
    ratios: tuple = (0.7, 0.1, 0.2),
    seed: int = 42,
    stratify: bool = True,
):
    """
    按比例划分 train/val/test，可选按 label 分层。
    参数:
        df — 全量样本 DataFrame，需含列 label；
        ratios — (train, val, test) 比例，和为 1.0；
        seed — 随机种子；
        stratify — 是否按 label 分层。
    返回: (train_df, val_df, test_df)。
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios 之和须为 1.0")
    n = len(df)
    if stratify and df["label"].nunique() < 2:
        stratify = False
    stratify_col = df["label"] if stratify else None

    # 先分出 test，再从剩余分出 train / val
    train_ratio, val_ratio, test_ratio = ratios
    rest_ratio = train_ratio + val_ratio  # 1 - test_ratio
    df_rest, df_test = _split_one(df, test_ratio, seed, stratify_col)
    if stratify:
        stratify_col_rest = df_rest["label"]
    else:
        stratify_col_rest = None
    # 从 rest 中按 train/(train+val) 比例分出 train 和 val
    train_in_rest = train_ratio / rest_ratio
    df_train, df_val = _split_one(df_rest, 1.0 - train_in_rest, seed + 1, stratify_col_rest)
    return df_train, df_val, df_test


def _split_one(df: pd.DataFrame, test_ratio: float, seed: int, stratify_col):
    """一次二分：返回 (保留部分, 分出部分)。"""
    from sklearn.model_selection import train_test_split
    rest, test = train_test_split(
        df,
        test_size=test_ratio,
        random_state=seed,
        stratify=stratify_col,
    )
    return rest, test


def main():
    parser = argparse.ArgumentParser(description="划分 train/val/test")
    parser.add_argument("--input", type=str, default=None, help="all_samples.csv 路径，默认 data/metadata/all_samples.csv")
    parser.add_argument("--out-dir", type=str, default=None, help="输出目录，默认与 input 同目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.1, 0.2], help="train val test 比例")
    parser.add_argument("--no-stratify", action="store_true", help="不按 label 分层")
    args = parser.parse_args()

    input_path = Path(args.input) if args.input else DEFAULT_ALL_SAMPLES
    if not input_path.exists():
        print(f"未找到 {input_path}，请先运行 prepare_indiana_dataset.py")
        return
    out_dir = Path(args.out_dir) if args.out_dir else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    ratios = tuple(args.ratios)
    df = load_metadata(input_path)
    df_train, df_val, df_test = split_data(
        df, ratios=ratios, seed=args.seed, stratify=not args.no_stratify
    )
    df_train.to_csv(out_dir / "train.csv", index=False)
    df_val.to_csv(out_dir / "val.csv", index=False)
    df_test.to_csv(out_dir / "test.csv", index=False)
    print(f"划分完成 (seed={args.seed}, ratios={ratios}, stratify={not args.no_stratify})")
    print(f"  train: {len(df_train)} -> {out_dir / 'train.csv'}")
    print(f"  val:   {len(df_val)} -> {out_dir / 'val.csv'}")
    print(f"  test:  {len(df_test)} -> {out_dir / 'test.csv'}")


if __name__ == "__main__":
    main()
