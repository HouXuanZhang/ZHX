# 阶段 4：多模态 baseline

## 阶段名称

阶段 4 — 多模态 baseline（Multimodal Baseline）：MM-equal 与 MM-weighted。

## 阶段目标

1. 在阶段 3 的单模态 MI / MT（**图像分支使用 SE-ResNet-154**）基础上，增加多模态 late fusion baseline：
   - Equal fusion（MM-equal）：logits = 0.5 * logits_img + 0.5 * logits_txt。
   - Weighted fusion（MM-weighted）：通过可学习参数 alpha，经 softmax 得到 (w_img, w_txt)，再做 logits = w_img * logits_img + w_txt * logits_txt。
2. 仅实现 **logit-level late fusion**，不引入 early fusion、特征拼接、cross-attention 或更复杂的 fusion 结构。
3. 本阶段已完成多模态 baseline 的代码与初次 clean 实验结果。

## 本阶段完成的代码文件

| 文件 | 作用 |
|------|------|
| `models/fusion_model.py` | 实现 EqualLateFusionModel 与 WeightedLateFusionModel，多模态 logits-level late fusion |
| `train_baseline.py` | 增加 `--model mm_equal` / `--model mm_weighted` 训练分支，调用融合模型前向 |
| `evaluate.py` | 增加 `--model mm_equal` / `--model mm_weighted` 评估分支，加载多模态 checkpoint 并输出 CSV |

## 输入文件

- 与阶段 3 相同：
  - `data/metadata/train.csv`、`val.csv`、`test.csv`
  - 图像根目录：`--image-root`
  - 本地 BERT：默认 `/root/Bio_clinicalBert`（`--bert-path` 可配置）

## 输出文件（待运行后生成）

- 预期权重路径：
  - `runs/baseline_mm_equal/best.pt`
  - `runs/baseline_mm_weighted/best.pt`
- 预期评估结果 CSV：
  - `results/baseline_mm_equal_test.csv`
  - `results/baseline_mm_weighted_test.csv`

> 注：以上文件路径为设计规划，目前尚未实际生成，需在后续运行训练和评估命令后产生。

## 运行命令（说明用，当前阶段未实际执行）

```bash
cd /root/autodl-tmp/code_2type/zhx
conda activate wku

# 多模态 equal fusion baseline（MM-equal）
python train_baseline.py --model mm_equal --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized
python evaluate.py --model mm_equal --checkpoint runs/baseline_mm_equal/best.pt --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized

# 多模态 weighted fusion baseline（MM-weighted）
python train_baseline.py --model mm_weighted --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized
python evaluate.py --model mm_weighted --checkpoint runs/baseline_mm_weighted/best.pt --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized
```

## 与阶段 3 单模态分支的一致性说明

- 图像分支：
  - `models/fusion_model.py` 中的 `_ImageBranch` 使用与阶段 3 `ImageModel` 相同的 **SE-ResNet-154 (seresnet154)** backbone（经 `_get_backbone` 构建 + 双路 frontal/lateral 特征 concat），
    只是将最终 FC 从单模态分类头改为直接输出 `logits_img`，不再额外做多模态内部融合。这保证了图像通路的结构与单模态 MI 一致，并与论文的 Image branch 设定对齐。
- 文本分支：
  - `_TextBranch` 复用了阶段 3 中的 `_load_bert_from_local` 与本地 BioClinicalBERT encoder，
    使用与 `TextModel` 相同的 `[CLS]` + 线性层结构输出 `logits_txt`。
- 因此，多模态分支在结构上与阶段 3 的 MI / MT 保持一致，仅在 logits 层进行 late fusion，适合作为公平的多模态 baseline。

## 当前阶段状态

- **代码状态**：
  - `models/fusion_model.py` 已实现 Equal / Weighted late fusion，并可正常导入。
  - `train_baseline.py` 已支持 `--model mm_equal` / `--model mm_weighted`，并在训练时正确从 batch 中读取 `frontal_image`、`lateral_image`、`input_ids`、`attention_mask`、`label`，前向调用 `model(frontal, lateral, input_ids, attention_mask)`。
  - `evaluate.py` 已支持 `--model mm_equal` / `--model mm_weighted`，可加载多模态 checkpoint 并在 test set 上前向推理（逻辑已接通，尚未实际运行）。
- **实验状态**：
  - 本阶段 **尚未运行任何多模态训练或评估**，也**没有任何多模态 Accuracy / F1 / Loss 结果**。
  - 所有结果相关字段将在后续你实际运行命令后再补充。

## 后续计划

1. 在服务器上依次运行：
   - `python train_baseline.py --model mm_equal --image-root /path/to/images`
   - `python train_baseline.py --model mm_weighted --image-root /path/to/images`
2. 训练完成后，运行：
   - `python evaluate.py --model mm_equal --checkpoint runs/baseline_mm_equal/best.pt --image-root /path/to/images`
   - `python evaluate.py --model mm_weighted --checkpoint runs/baseline_mm_weighted/best.pt --image-root /path/to/images`
3. 将得到的 test Accuracy / F1 / Loss 写入 `results/baseline_mm_*.csv`，并在 `experiment_log.md` 中补充阶段 4 的实验结果。

## 实际测试结果（test set）

- 多模态 equal fusion baseline（MM-equal）\
  - Accuracy: **0.9601**\
  - F1: **0.9689**\
  - Loss: **0.1764**\
  - 结果文件：`results/baseline_mm_equal_test.csv`\
- 多模态 weighted fusion baseline（MM-weighted）\
  - Accuracy: **0.9615**\
  - F1: **0.9697**\
  - Loss: **0.2211**\
  - 结果文件：`results/baseline_mm_weighted_test.csv`
