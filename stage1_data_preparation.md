# 阶段 1：数据准备

## 阶段名称

阶段 1 — 数据准备（Data Preparation）

## 阶段目标

1. 确认 Indiana 原始数据（reports、projections、图像）完整可用。
2. 将 `indiana_reports.csv` 与 `indiana_projections.csv` 按 uid 合并，生成统一 metadata。
3. 完成数据清洗（无 frontal/lateral、文本为空、label 缺失等），得到可训练的样本表。

## 本阶段完成的文件

| 文件 | 作用 |
|------|------|
| `check_raw_data.py` | 检查原始 CSV 列名、uid 重复、每个 uid 是否具备 Frontal/Lateral、图像路径是否存在 |
| `prepare_indiana_dataset.py` | 合并两个 CSV，构造 text_caption（Impression+Findings+Indication）、二分类 label，清洗并输出 all_samples.csv |
| `clean_metadata.py` | 可选：对 all_samples.csv 二次过滤（最小文本长度、图像文件存在性） |

## 输入文件

- `indiana_reports.csv` — 列含 uid, MeSH, Problems, indication, findings, impression 等。
- `indiana_projections.csv` — 列含 uid, filename, projection（Frontal/Lateral）。

## 输出文件

- `data/metadata/all_samples.csv`  
  列：`uid`, `frontal_image_path`, `lateral_image_path`, `text_caption`, `label`（0=normal, 1=abnormal）。

## 运行命令

```bash
cd code_2type/zhx

# 步骤 1：检查原始数据
python check_raw_data.py
# 或指定图像根目录：python check_raw_data.py /path/to/images

# 步骤 2 & 3：合并 + 清洗，生成 all_samples.csv
python prepare_indiana_dataset.py
# 可选：--image-root PATH --absolute-path --check-path

# 可选：二次清洗
python clean_metadata.py [--min-text-len 10] [--check-path] [--image-root PATH]
```

## 数据/结果统计

- 合并前：reports 3851 行，projections 中 Frontal 3818、Lateral 3648。
- 部分 uid 缺少 Frontal 或 Lateral（检查脚本会给出数量与示例）。
- 合并后 3851 行；经清洗后：
  - 剔除无 frontal/lateral：463
  - 剔除文本为空：12
  - 剔除 label 缺失：0
  - **保留样本数：3376**
- 输出：`data/metadata/all_samples.csv` 共 3376 行。

## 当前发现的问题

- 图像根目录默认使用 `zhx/images`；若图像不在该目录，需通过 `--image-root` 指定或先将图像放到该目录，否则 `check_raw_data.py` 的图像存在性检查会显示 0/N。不影响 `prepare_indiana_dataset.py` 生成 metadata（路径以文件名形式保存，DataLoader 阶段再统一指定图像根目录即可）。
