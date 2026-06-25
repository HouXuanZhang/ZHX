# 阶段 2：数据划分与读取

## 阶段名称

阶段 2 — 数据划分与读取（Data Split and Loading）

## 阶段目标

1. 将清洗后的 `all_samples.csv` 按固定比例（70/10/20）划分为 train / val / test，支持分层抽样与固定随机种子，保证可复现。
2. 定义统一的图像预处理流程（Resize、ToTensor、Normalize），供后续所有模型使用。
3. 实现 PyTorch Dataset，能同时加载 frontal/lateral 图像与文本，经 transform 与 tokenizer 后返回统一格式，便于阶段 3 单模态/多模态 baseline 直接使用。

## 本阶段完成的文件

| 文件 | 作用 |
|------|------|
| `split_dataset.py` | 读取 all_samples.csv，按 seed 与比例划分，可选 stratified，写出 train/val/test.csv |
| `transforms.py` | 定义 get_train_transforms()、get_val_transforms()、get_test_transforms()（Resize 224、ToTensor、ImageNet Normalize） |
| `dataset.py` | IndianaDataset：按 csv + image_root 加载双图与文本，返回 dict（frontal_image, lateral_image, input_ids, attention_mask, label）；并提供 get_dataloaders() 辅助函数 |

## 输入文件

- `data/metadata/all_samples.csv`（须已由阶段 1 的 prepare_indiana_dataset.py 生成）

## 输出文件

- `data/metadata/train.csv`
- `data/metadata/val.csv`
- `data/metadata/test.csv`  
（格式与 all_samples.csv 一致，仅行数为划分后的子集。）

## 运行命令

```bash
cd code_2type/zhx

# 步骤 4：划分数据集（必做）
python split_dataset.py
# 可选：python split_dataset.py --seed 42 --ratios 0.7 0.1 0.2 --out-dir data/metadata
# 取消分层：python split_dataset.py --no-stratify

# 步骤 5 & 6：transforms 与 dataset 在训练脚本中 import 使用，例如：
# from transforms import get_train_transforms, get_val_transforms, get_test_transforms
# from dataset import IndianaDataset, get_dataloaders
# 使用 get_dataloaders(metadata_dir, image_root, tokenizer, batch_size=32, ...) 获取 train/val/test DataLoader
```

## 数据/结果统计

- 划分比例：train 70% / val 10% / test 20%，stratify=label，seed=42。
- 划分后数量：
  - **train: 2362**
  - **val: 338**
  - **test: 676**
- 图像预处理：Resize(224,224)、训练集带 RandomHorizontalFlip(0.5)、ToTensor、ImageNet 均值方差归一化。
- Dataset 返回格式：`frontal_image`, `lateral_image`（Tensor），`input_ids`, `attention_mask`（Tensor），`label`（Tensor long）。文本需传入 BERT 等 tokenizer，默认 max_length=128 可在 IndianaDataset / get_dataloaders 中修改。

## 依赖说明

- `split_dataset.py`：pandas、sklearn（train_test_split）。
- `transforms.py`：torch、torchvision。
- `dataset.py`：torch、torchvision、PIL、pandas、transformers（AutoTokenizer，用于文本编码）。训练阶段 3 时需安装相应环境。

## 当前发现的问题

- 无。若图像文件尚未放到 image_root，Dataset 在 __getitem__ 时会因找不到文件而报错，属预期行为；请先准备图像或使用阶段 1 的 --check-path 过滤后再划分。
