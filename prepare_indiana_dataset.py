#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: prepare_indiana_dataset.py

功能 / Purpose:
    阶段1 步骤2 & 3：合并 Indiana 原始 CSV 并做数据清洗，生成统一 metadata 表。
    将 reports 与 projections 按 uid 合并，构造 text_caption（Impression+Findings+Indication）、
    二分类 label，过滤无效样本后输出 all_samples.csv。

输入 / Input:
    - indiana_reports.csv（项目根目录）
    - indiana_projections.csv（项目根目录）
    - 可选命令行参数：--image-root, --absolute-path, --check-path

输出 / Output:
    - data/metadata/all_samples.csv（列：uid, frontal_image_path, lateral_image_path, text_caption, label）

主要步骤 / Main Steps:
    1. 读取两个 CSV，按 projection 拆出 frontal/lateral 文件名
    2. 与 reports 按 uid 合并，生成 frontal_image_path、lateral_image_path、text_caption、label
    3. 清洗：剔除无 frontal/lateral、文本为空、label 缺失；可选按图像文件存在性过滤
    4. 写出 all_samples.csv

运行方式 / Usage:
    cd code_2type/zhx && python prepare_indiana_dataset.py
    python prepare_indiana_dataset.py [--image-root PATH] [--absolute-path] [--check-path]
"""

import os
import argparse
import pandas as pd
from pathlib import Path

ZHX_ROOT = Path(__file__).resolve().parent
os.chdir(ZHX_ROOT)

REPORTS_CSV = ZHX_ROOT / "indiana_reports.csv"
PROJECTIONS_CSV = ZHX_ROOT / "indiana_projections.csv"
OUTPUT_DIR = ZHX_ROOT / "data" / "metadata"
ALL_SAMPLES_CSV = OUTPUT_DIR / "all_samples.csv"
# 图像根目录，用于生成/校验路径（不强制文件存在时可只写相对路径）
IMAGE_ROOT = ZHX_ROOT / "images"
DEFAULT_IMAGE_ROOT = ZHX_ROOT


def safe_str(x):
    """
    将可能为 NaN/None 的字段转为非空可拼接字符串。
    参数: x — 任意标量。返回: 去除首尾空白后的字符串，空值转为 ""。
    """
    if pd.isna(x) or x is None:
        return ""
    return str(x).strip()


def build_text_caption(row):
    """
    按参考论文拼接文本：Impression + Findings + Indication。
    参数: row — 单行 DataFrame 或 dict，需含 impression, findings, indication。
    返回: 拼接后的字符串。
    """
    parts = [
        safe_str(row.get("impression", "")),
        safe_str(row.get("findings", "")),
        safe_str(row.get("indication", "")),
    ]
    return " ".join(p for p in parts if p)


def get_binary_label(row):
    """
    二分类标签：MeSH 与 Problems 均为 'normal' 为 0（正常），否则 1（异常）。
    参数: row — 单行数据，需含 MeSH, Problems。
    返回: 0 或 1。
    """
    mesh = safe_str(row.get("MeSH", "")).lower()
    prob = safe_str(row.get("Problems", "")).lower()
    if mesh == "normal" and prob == "normal":
        return 0
    return 1


def load_and_merge(image_root: Path, use_absolute_path: bool):
    """
    读取 reports 与 projections，按 uid 合并，生成每样本的图像路径、文本与标签。
    参数: image_root — 图像根目录；use_absolute_path — 是否输出绝对路径。
    返回: 合并后的 DataFrame（含 frontal_image_path, lateral_image_path, text_caption, label 等）。
    """
    reports = pd.read_csv(REPORTS_CSV)
    projections = pd.read_csv(PROJECTIONS_CSV)
    projections["projection"] = projections["projection"].str.strip().str.lower()

    # 每个 uid 取一条 Frontal、一条 Lateral 的 filename
    frontal = (
        projections[projections["projection"] == "frontal"]
        .drop_duplicates("uid")[["uid", "filename"]]
        .rename(columns={"filename": "frontal_filename"})
    )
    lateral = (
        projections[projections["projection"] == "lateral"]
        .drop_duplicates("uid")[["uid", "filename"]]
        .rename(columns={"filename": "lateral_filename"})
    )
    proj_wide = frontal.merge(lateral, on="uid", how="outer")

    # 与 reports 合并（reports 一个 uid 一行）
    merged = reports.merge(proj_wide, on="uid", how="inner")

    def to_path(filename):
        if pd.isna(filename) or not filename:
            return ""
        name = Path(filename).name
        if use_absolute_path and image_root:
            return str((image_root / name).resolve())
        # 相对路径：便于 dataset 用 os.path.join(image_root, path) 加载
        return name

    merged["frontal_image_path"] = merged["frontal_filename"].map(to_path)
    merged["lateral_image_path"] = merged["lateral_filename"].map(to_path)
    merged["text_caption"] = merged.apply(build_text_caption, axis=1)
    merged["label"] = merged.apply(get_binary_label, axis=1)

    return merged


def clean_metadata(df: pd.DataFrame, image_root: Path, check_path_exists: bool):
    """
    步骤3 数据清洗：剔除无效样本。
    剔除规则：无 frontal/lateral 路径、文本为空、label 缺失；可选剔除图像文件不存在的样本。
    参数: df — 合并后的表；image_root — 图像根目录；check_path_exists — 是否校验图像文件存在。
    返回: (清洗后的 DataFrame, 统计信息 dict)。
    """
    n0 = len(df)
    df = df.copy()

    # 必须有 frontal / lateral 路径
    has_f = df["frontal_image_path"].astype(str).str.len() > 0
    has_l = df["lateral_image_path"].astype(str).str.len() > 0
    df = df[has_f & has_l]
    n1 = len(df)
    dropped_no_img = n0 - n1

    # 文本非空
    df = df[df["text_caption"].fillna("").str.len() > 0]
    n2 = len(df)
    dropped_empty_text = n1 - n2

    # label 已由 get_binary_label 生成，不会缺失；若有 NaN 再滤掉
    df = df[df["label"].notna()]
    n3 = len(df)
    dropped_no_label = n2 - n3

    dropped_path_missing = 0
    if check_path_exists and image_root and image_root.exists():
        def path_ok(row):
            f = image_root / Path(row["frontal_image_path"]).name
            l = image_root / Path(row["lateral_image_path"]).name
            return f.exists() and l.exists()
        mask = df.apply(path_ok, axis=1)
        dropped_path_missing = (~mask).sum()
        df = df[mask]

    stats = {
        "原始行数": n0,
        "剔除无 frontal/lateral": dropped_no_img,
        "剔除文本为空": dropped_empty_text,
        "剔除 label 缺失": dropped_no_label,
        "剔除路径不存在": dropped_path_missing,
        "保留样本数": len(df),
    }
    return df, stats


def build_output_df(df: pd.DataFrame):
    """
    只保留 all_samples.csv 所需的五列。
    参数: df — 清洗后的 DataFrame。
    返回: 仅含 uid, frontal_image_path, lateral_image_path, text_caption, label 的 DataFrame。
    """
    return df[
        [
            "uid",
            "frontal_image_path",
            "lateral_image_path",
            "text_caption",
            "label",
        ]
    ].copy()


def main():
    parser = argparse.ArgumentParser(description="合并并清洗 Indiana 数据，输出 all_samples.csv")
    parser.add_argument("--image-root", type=str, default=None, help="图像根目录，默认 zhx 或 zhx/images")
    parser.add_argument("--absolute-path", action="store_true", help="输出绝对路径")
    parser.add_argument("--check-path", action="store_true", help="清洗时过滤掉图像文件不存在的样本")
    args = parser.parse_args()

    image_root = Path(args.image_root) if args.image_root else (ZHX_ROOT / "images")
    if not image_root.exists():
        image_root = ZHX_ROOT
    use_absolute = bool(args.absolute_path)

    print("阶段1 步骤2 & 3: 合并并清洗 Indiana 数据\n")
    merged = load_and_merge(image_root, use_absolute_path=use_absolute)
    print(f"合并后行数: {len(merged)}")

    cleaned, stats = clean_metadata(merged, image_root, check_path_exists=args.check_path)
    for k, v in stats.items():
        print(f"  {k}: {v}")

    out_df = build_output_df(cleaned)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(ALL_SAMPLES_CSV, index=False)
    print(f"\n已保存: {ALL_SAMPLES_CSV} (共 {len(out_df)} 行)")


if __name__ == "__main__":
    main()
