# 阶段 3：单模态 baseline

## 阶段名称

阶段 3 — 单模态 baseline（Single-modal Baseline）：图像模型 MI、文本模型 MT。

## 阶段目标

1. 实现图像单模态模型 MI：**SE-ResNet-154**（ImageNet 预训练）+ 双路 frontal/lateral 特征 concat → 二分类；backbone 可配置，默认 seresnet154，与参考论文一致。
2. 实现文本单模态模型 MT：本地 BioClinicalBERT（`/root/Bio_clinicalBert`）[CLS] → FC → 二分类；--bert-path 可配置。
3. 统一 loss（BCEWithLogitsLoss）与训练辅助（accuracy、F1、seed、checkpoint 保存/加载）。
4. 训练时按 **validation F1** 选 best，**只保留一个 best.pt**，不保留 last/epoch_xx。
5. 评估脚本在 test 上输出 CSV，并在终端打印 Accuracy、F1、Loss。

## 本阶段完成的文件

| 文件 | 作用 |
|------|------|
| `models/image_model.py` | ImageModel：双路 CNN 特征 concat → 分类头；backbone 可配置，默认 **SE-ResNet-154 (seresnet154)** + ImageNet 预训练 |
| `models/text_model.py` | TextModel + get_tokenizer_and_model：从本地路径加载 BERT 与 tokenizer，[CLS] → FC → 二分类 |
| `losses.py` | get_bce_loss、compute_bce_loss（BCEWithLogitsLoss） |
| `utils.py` | set_seed、get_device、accuracy、f1_score、save_checkpoint、load_checkpoint |
| `train_baseline.py` | --model image | text，加载 DataLoader/模型，训练并按 val F1 只保存 best.pt |
| `evaluate.py` | 加载 best.pt，在 test 上计算 Accuracy/F1/Loss，写 CSV 并打印 |

## 输入文件

- 阶段 2 产出：`data/metadata/train.csv`、`val.csv`、`test.csv`
- 图像根目录：`--image-root`（训练与评估 image 时必填；text 时 DataLoader 仍需要，用于统一 Dataset）
- 本地 BERT：默认 `/root/Bio_clinicalBert`，可通过 `--bert-path` 覆盖

## 输出文件

- **权重**：`runs/baseline_image/best.pt`、`runs/baseline_text/best.pt`
- **评估结果**：`results/baseline_image_test.csv`、`results/baseline_text_test.csv`（含 model, checkpoint, accuracy, f1, loss, n_test）

## 运行命令

```bash
cd /root/autodl-tmp/code_2type/zhx
conda activate wku

# 训练
python train_baseline.py --model image --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized
python train_baseline.py --model text --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized

# 可选参数：--epochs 20 --batch-size 32 --image-lr 1e-4 --text-lr 2e-5 --bert-path /root/Bio_clinicalBert --backbone seresnet154 --seed 42

# 评估
python evaluate.py --model image --checkpoint runs/baseline_image/best.pt --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized
python evaluate.py --model text --checkpoint runs/baseline_text/best.pt --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized
```

## 超参数默认值

- epochs=20，batch_size=32，optimizer=AdamW
- image 学习率 1e-4，text 学习率 2e-5
- 以上均通过 argparse 暴露，可修改

## 设备与数据

- 默认优先 **cuda**，不可用时回退 **cpu**。
- 严格使用阶段 2 的 train/val/test 与现有 `dataset.py` / DataLoader，不改变数据划分方式。

## 当前发现的问题

- 无。若本地 BERT 目录缺少 `tokenizer_config.json` 等，代码已用 `BertTokenizer.from_pretrained(本地路径)` 作回退，仅含 `vocab.txt` 即可加载。

## 实际测试结果（test set）

- 图像 baseline（MI，旧版 ResNet18）：
  - Accuracy: **0.6834**，F1: **0.7206**，Loss: **0.6567**（`results/baseline_image_test.csv`，基于 ResNet18）
- **自本次修改起，Image branch/backbone 将切换为 SE-ResNet-154（seresnet154，需安装 timm），后续 clean 结果需在重新训练后更新为新的 MI baseline。**
- 文本 baseline（MT，BioClinicalBERT）：
  - Accuracy: **0.9586**，F1: **0.9674**，Loss: **0.1521**（`results/baseline_text_test.csv`）
