#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: check_raw_data.py

功能 / Purpose:
    阶段1 步骤1：检查 Indiana 数据集原始文件完整性。
    用于在正式合并前确认 csv 结构、uid 唯一性、每个样本是否具备 frontal/lateral、图像文件是否存在。

输入 / Input:
    - indiana_reports.csv（项目根目录下）
    - indiana_projections.csv（项目根目录下）
    - 可选：命令行参数指定图像根目录，用于检查图像文件存在性

输出 / Output:
    - 无文件输出，仅在终端打印检查结果（OK/WARN/FAIL）。

主要步骤 / Main Steps:
    1. 检查 indiana_reports.csv 列名与 uid 是否重复
    2. 检查 indiana_projections.csv 列名与 projection 统计
    3. 检查每个 uid 是否同时拥有 Frontal 与 Lateral
    4. 若提供图像根目录，检查 filename 对应图像文件是否存在

运行方式 / Usage:
    cd code_2type/zhx && python check_raw_data.py
    python check_raw_data.py [图像根目录路径]
"""

import os
import sys
import pandas as pd
from pathlib import Path

# 脚本所在目录为项目根
ZHX_ROOT = Path(__file__).resolve().parent
os.chdir(ZHX_ROOT)

REPORTS_CSV = ZHX_ROOT / "indiana_reports.csv"
PROJECTIONS_CSV = ZHX_ROOT / "indiana_projections.csv"
# 图像根目录：若不存在则只检查 csv，不检查文件存在性
IMAGE_ROOT = ZHX_ROOT / "images"
DEFAULT_IMAGE_ROOT = ZHX_ROOT  # 若没有 images 子目录，可改为当前目录或上层


def check_reports_csv():
    """
    检查 indiana_reports.csv 的列名与 uid 重复情况。
    返回: 成功时返回 DataFrame，失败或文件不存在返回 None。
    """
    if not REPORTS_CSV.exists():
        print(f"[FAIL] 未找到: {REPORTS_CSV}")
        return None
    df = pd.read_csv(REPORTS_CSV)
    required = ["uid", "indication", "findings", "impression", "MeSH", "Problems"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[FAIL] indiana_reports.csv 缺少列: {missing}")
        return None
    print(f"[OK] indiana_reports.csv 列名: {list(df.columns)}")
    n = len(df)
    dup = df["uid"].duplicated()
    n_dup = dup.sum()
    if n_dup > 0:
        print(f"[WARN] indiana_reports.csv uid 重复: {n_dup} 行 (总行数 {n})")
    else:
        print(f"[OK] indiana_reports.csv 无 uid 重复, 行数 = {n}")
    return df


def check_projections_csv():
    """
    检查 indiana_projections.csv 的列名与 projection 取值统计。
    返回: 成功时返回 DataFrame，失败或文件不存在返回 None。
    """
    if not PROJECTIONS_CSV.exists():
        print(f"[FAIL] 未找到: {PROJECTIONS_CSV}")
        return None
    df = pd.read_csv(PROJECTIONS_CSV)
    required = ["uid", "filename", "projection"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[FAIL] indiana_projections.csv 缺少列: {missing}")
        return None
    print(f"[OK] indiana_projections.csv 列名: {list(df.columns)}")
    proj = df["projection"].str.strip().str.lower()
    frontal = (proj == "frontal").sum()
    lateral = (proj == "lateral").sum()
    other = (~proj.isin(["frontal", "lateral"])).sum()
    print(f"[OK] projection 统计: Frontal={frontal}, Lateral={lateral}, 其他={other}")
    return df


def check_uids_have_both_views(proj_df):
    """
    检查每个 uid 是否同时拥有 Frontal 与 Lateral 投影。
    参数: proj_df — 来自 indiana_projections.csv 的 DataFrame，可为 None。
    返回: (缺少 Frontal 的 uid 列表, 缺少 Lateral 的 uid 列表)；若 proj_df 为空则无返回。
    """
    if proj_df is None or proj_df.empty:
        return
    proj = proj_df.copy()
    proj["projection"] = proj["projection"].str.strip().str.lower()
    uids = proj["uid"].unique()
    no_frontal = []
    no_lateral = []
    for uid in uids:
        sub = proj[proj["uid"] == uid]
        has_f = (sub["projection"] == "frontal").any()
        has_l = (sub["projection"] == "lateral").any()
        if not has_f:
            no_frontal.append(uid)
        if not has_l:
            no_lateral.append(uid)
    if no_frontal:
        print(f"[WARN] 缺少 Frontal 的 uid 数量: {len(no_frontal)} (示例: {no_frontal[:5]})")
    else:
        print("[OK] 每个 uid 均有 Frontal")
    if no_lateral:
        print(f"[WARN] 缺少 Lateral 的 uid 数量: {len(no_lateral)} (示例: {no_lateral[:5]})")
    else:
        print("[OK] 每个 uid 均有 Lateral")
    return no_frontal, no_lateral


def check_image_paths(proj_df, image_root):
    """
    检查投影表中每条记录的 filename 在 image_root 下是否存在。
    参数: proj_df — 投影表 DataFrame；image_root — 图像根目录 Path。
    返回: 无。仅打印存在数量与缺失示例。
    """
    if proj_df is None or proj_df.empty:
        return
    if not image_root or not image_root.exists():
        print(f"[SKIP] 图像根目录不存在: {image_root}，跳过图像路径检查")
        return
    paths = (image_root / proj_df["filename"].astype(str)).tolist()
    exist = sum(1 for p in paths if Path(p).exists())
    total = len(paths)
    print(f"[OK] 图像路径存在: {exist}/{total}")
    if exist < total:
        missing = [str(p) for p in paths if not Path(p).exists()][:5]
        print(f"[WARN] 缺失示例: {missing}")


def main():
    image_root = IMAGE_ROOT if IMAGE_ROOT.exists() else DEFAULT_IMAGE_ROOT
    if len(sys.argv) > 1:
        image_root = Path(sys.argv[1])
    print("=== 阶段1 步骤1: 检查原始数据 ===\n")
    print(f"项目根: {ZHX_ROOT}")
    print(f"图像根: {image_root}\n")

    df_reports = check_reports_csv()
    print()
    df_proj = check_projections_csv()
    print()
    if df_proj is not None:
        check_uids_have_both_views(df_proj)
        print()
        check_image_paths(df_proj, image_root)
    print("\n检查结束。")


if __name__ == "__main__":
    main()
