# 多模态胸部 X 光模型对抗鲁棒性 — 毕业论文实验项目

This repository contains the source code for multimodal chest X-ray robustness experiments. Large datasets, image files, pretrained weights, checkpoints, and generated experiment outputs are intentionally excluded from version control. Prepare the Indiana chest X-ray metadata/images and local pretrained model files separately before running the training or evaluation scripts.

## 项目目标

- 比较**单模态 vs 多模态**、**无防御 vs 有防御**、**equal fusion vs weighted fusion**。
- 回答 proposal 中的三个研究问题，形成可复现、工程化的实验流程与结果，便于撰写论文。

## 当前进度

- **已完成阶段：阶段 1 — 数据准备；阶段 2 — 数据划分与读取；阶段 3 — 单模态 baseline**
- **下一阶段：阶段 4 — 多模态 baseline**

## 已有代码文件及作用

| 文件 | 作用 |
|------|------|
| `check_raw_data.py` | 检查原始 CSV 列名、uid、frontal/lateral 完整性及图像路径是否存在 |
| `prepare_indiana_dataset.py` | 合并 reports + projections，生成 text_caption、label，清洗后输出 all_samples.csv |
| `clean_metadata.py` | 可选：对 all_samples.csv 做二次过滤（文本长度、路径存在性等） |
| `split_dataset.py` | 将 all_samples.csv 按 70/10/20 划分 train/val/test，支持分层抽样 |
| `transforms.py` | 图像预处理：get_train_transforms / get_val_transforms / get_test_transforms |
| `dataset.py` | PyTorch Dataset + get_dataloaders，读取 frontal/lateral/文本/label，返回统一 dict |
| `models/image_model.py` | 图像单模态 MI：**SE-ResNet-154 (seresnet154)**（可配置 backbone）双路 concat → 二分类 |
| `models/text_model.py` | 文本单模态 MT：本地 BioClinicalBERT [CLS] → FC → 二分类，--bert-path 可配置 |
| `losses.py` | BCEWithLogitsLoss，后续可扩展对抗 loss |
| `utils.py` | set_seed、get_device、accuracy、f1_score、save/load_checkpoint |
| `train_baseline.py` | 训练 image/text baseline，按 val F1 只保存 best.pt |
| `evaluate.py` | 加载 best.pt 在 test 上评估，输出 CSV 并打印 Accuracy/F1/Loss |
| `whole_process` | 完整实验流程说明（7 阶段步骤表，非代码） |

## 主要输入与输出路径

- **输入（阶段 1）**：`indiana_reports.csv`、`indiana_projections.csv`（项目根目录）
- **输出（阶段 1）**：`data/metadata/all_samples.csv`
- **输入（阶段 2）**：`data/metadata/all_samples.csv`
- **输出（阶段 2）**：`data/metadata/train.csv`、`val.csv`、`test.csv`
- **输入（阶段 3）**：train/val/test.csv、图像根目录（--image-root）、本地 BERT（默认 `/root/Bio_clinicalBert`）
- **输出（阶段 3）**：`runs/baseline_image/best.pt`、`runs/baseline_text/best.pt`；`results/baseline_image_test.csv`、`results/baseline_text_test.csv`

## 典型运行命令

```bash
# 项目根目录：/root/autodl-tmp/code_2type/zhx，建议 conda 环境：wku
cd /root/autodl-tmp/code_2type/zhx
conda activate wku

# === 阶段 1 ===
python check_raw_data.py
python prepare_indiana_dataset.py
# 可选：python clean_metadata.py [--check-path] [--image-root /path]

# === 阶段 2 ===
python split_dataset.py

# === 阶段 3 ===
# 训练图像 baseline（需提供图像根目录）
python train_baseline.py --model image --image-root /path/to/images
# 训练文本 baseline（使用本地 BioClinicalBERT）
python train_baseline.py --model text --image-root /path/to/images
# 评估
python evaluate.py --model image --checkpoint runs/baseline_image/best.pt --image-root /path/to/images
python evaluate.py --model text --checkpoint runs/baseline_text/best.pt
```

## 文档索引

- 阶段 1 详细说明：`stage1_data_preparation.md`
- 阶段 2 详细说明：`stage2_data_split_and_loading.md`
- 阶段 3 详细说明：`stage3_single_modal_baseline.md`
- 实验记录与待办：`experiment_log.md`

## 阶段 4 提前说明（代码已完成，实验未跑）

- 已实现多模态 late fusion 模型：`models/fusion_model.py`，包含 `EqualLateFusionModel` 和 `WeightedLateFusionModel`。
- 已在 `train_baseline.py` / `evaluate.py` 中接好多模态入口，但当前阶段**尚未运行多模态训练与评估**。
- 后续可通过以下命令在本地自行运行（此处仅为运行说明，未实际执行）：

```bash
# 多模态 equal fusion baseline（MM-equal）
python train_baseline.py --model mm_equal --image-root /path/to/images
python evaluate.py --model mm_equal --checkpoint runs/baseline_mm_equal/best.pt --image-root /path/to/images

# 多模态 weighted fusion baseline（MM-weighted）
python train_baseline.py --model mm_weighted --image-root /path/to/images
python evaluate.py --model mm_weighted --checkpoint runs/baseline_mm_weighted/best.pt --image-root /path/to/images
```

## 阶段 5 简要说明（对抗攻击实验，代码已接好）

- 已实现图像与文本的基础对抗攻击函数：
  - 图像: `attacks/attacks_image.py` 中的 `fgsm_attack` 与 `pgd_attack`；
  - 文本: `attacks/attacks_text.py` 中的 `delete_words` 与 `random_token_replace`（均为 token-level 扰动，作用在 BERT 的子词 token 上，而非严格的 word-level）。
- 已扩展 `evaluate.py`，增加攻击相关参数：
  - `--attack-mode {none,image,text,joint}`
  - `--image-attack {fgsm,pgd}`，`--epsilon`，`--pgd-alpha`，`--pgd-steps`，`--eps-space {norm,pixel}`
  - `--text-attack {delete,synonym}`，`--text-ratio`
- 已系统性跑完 `run_all_stage5_attacks.sh` 全部攻击组合，结果保存在 `results/attack/`。
- **2025-03-07 修正**：图像攻击增加 clamp 到有效范围，epsilon 调整为与参考论文 fmed-12-1606238 等效（0.14≈8/255）。需重新运行 `./run_all_stage5_attacks.sh` 获取修正后结果。详见 [stage5_adversarial_attacks.md](stage5_adversarial_attacks.md)、[STAGE5_ATTACK_REVIEW_AND_FIX.md](STAGE5_ATTACK_REVIEW_AND_FIX.md)。
- **2025-03-07 补充（类别不平衡分析）**：`evaluate.py` 增加 Precision/Recall/Specificity/Balanced Accuracy/Macro-F1/Confusion Matrix/Positive prediction rate 输出与 CSV 记录，用于分析攻击后指标异常是否与类别分布有关。
