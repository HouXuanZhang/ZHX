# 实验记录 (experiment_log)

## 2025-03-07 — 阶段 1 完成

### 本阶段完成内容

- **阶段 1：数据准备** 全部完成并文档化。
- 实现并规范了三个脚本：
  - `check_raw_data.py`：原始数据完整性检查（CSV 列名、uid、frontal/lateral、图像路径）。
  - `prepare_indiana_dataset.py`：合并 reports 与 projections，构造 text_caption、二分类 label，清洗后输出 `data/metadata/all_samples.csv`。
  - `clean_metadata.py`：可选的二次清洗（最小文本长度、图像文件存在性）。
- 统一了代码规范：每个文件增加文件头（文件名、功能、输入、输出、主要步骤、运行方式），主要函数补充功能/参数/返回值注释。
- 新增/更新文档：`README.md`、`stage1_data_preparation.md`、`experiment_log.md`。

### 关键结果

- 合并后样本数：3851。
- 清洗后保留：**3376** 条（剔除无 frontal/lateral 463、文本为空 12）。
- 输出表：`data/metadata/all_samples.csv`，列：uid, frontal_image_path, lateral_image_path, text_caption, label。

### 后续待办

1. **阶段 2 — 数据划分与读取**  
   - 划分 train/val/test（建议 70/10/20），输出 train.csv / val.csv / test.csv。  
   - 实现 `transforms.py`（图像预处理）、`dataset.py`（Dataset + DataLoader 所需接口）。  
2. 若后续需要按“图像文件存在”再过滤，可在有图像目录后运行：  
   `python prepare_indiana_dataset.py --check-path --image-root /path/to/images` 或使用 `clean_metadata.py --check-path`。

---

## 2025-03-07 — 阶段 2 完成

### 本阶段完成内容

- **阶段 2：数据划分与读取** 全部完成。
- 实现 `split_dataset.py`：读取 all_samples.csv，按固定种子与 70/10/20 比例划分，支持按 label 分层，输出 train/val/test.csv。
- 实现 `transforms.py`：get_train_transforms()、get_val_transforms()、get_test_transforms()，Resize 224、ToTensor、ImageNet 归一化，训练集带随机水平翻转。
- 实现 `dataset.py`：IndianaDataset（frontal/lateral 图像 + 文本 tokenize），返回 dict（frontal_image, lateral_image, input_ids, attention_mask, label）；提供 get_dataloaders() 便于训练脚本直接获取三个 DataLoader。
- 更新 README.md、新增 stage2_data_split_and_loading.md、追加 experiment_log。

### 关键结果

- train: **2362**，val: **338**，test: **676**（stratify=True, seed=42）。
- 输出：data/metadata/train.csv、val.csv、test.csv。

### 后续待办

1. **阶段 3 — 单模态 baseline**  
   - 实现图像单模态模型 MI（models/image_model.py）、文本单模态模型 MT（models/text_model.py）。  
   - 实现 losses.py、utils.py，以及 train_baseline.py、evaluate.py，先跑通 image-only 与 text-only baseline。

---

## 2025-03-07 — 阶段 3 完成

### 本阶段完成内容

- **阶段 3：单模态 baseline** 全部完成。
- **models/image_model.py**：最初实现为 ResNet18（ImageNet 预训练）双路 frontal/lateral 特征 concat → 二分类；backbone 可配置（默认 resnet18），兼容旧版 torchvision。后续已将默认 backbone 切换为 SE-ResNet-154（seresnet154，需 timm），详见下方补充记录。
- **models/text_model.py**：从本地 `/root/Bio_clinicalBert` 加载 BERT 与 tokenizer（transformers from_pretrained 本地目录），[CLS] → FC → 二分类；--bert-path 可配置；tokenizer 回退 BertTokenizer 以兼容仅含 vocab.txt 的目录。
- **losses.py**：BCEWithLogitsLoss；**utils.py**：set_seed、get_device、accuracy、f1_score、save/load_checkpoint。
- **train_baseline.py**：--model image | text，按 **validation F1** 只保存 **best.pt**，无 last/epoch_xx；epochs=20，batch_size=32，AdamW，image_lr=1e-4，text_lr=2e-5，均 argparse 可配。
- **evaluate.py**：加载 best.pt 在 test 上评估，写 **results/baseline_\<model\>_test.csv**，终端打印 Accuracy、F1、Loss。
- 更新 README.md、新增 stage3_single_modal_baseline.md、追加 experiment_log。

### 关键结果

- 权重：`runs/baseline_image/best.pt`、`runs/baseline_text/best.pt`。
- 评估结果（基于 ResNet18 图像 backbone）：
  - 图像 baseline（MI, ResNet18）：Accuracy=**0.6834**，F1=**0.7206**，Loss=**0.6567**（`results/baseline_image_test.csv`）
  - 文本 baseline（MT）：Accuracy=**0.9586**，F1=**0.9674**，Loss=**0.1521**（`results/baseline_text_test.csv`）

### 后续待办

1. **阶段 4 — 多模态 baseline**：实现 equal / weighted late fusion（models/fusion_model.py），训练并评估 MM-equal、MM-weighted。

---

## 2025-03-07 — 阶段 3 & 4 图像分支 backbone 切换为 SE-ResNet-154

### 调整内容

- 将 `models/image_model.py` 的默认 backbone 从 `resnet18` 切换为 **SE-ResNet-154 (seresnet154)**，以对齐参考论文的 Image branch 设计：
  - `DEFAULT_BACKBONE = "seresnet154"`。
  - 在 `_get_backbone` 中通过 `timm.create_model("seresnet154", pretrained=..., num_classes=0, global_pool="avg")` 构建特征提取器（需额外安装 timm）。
- `models/fusion_model.py` 中多模态图像分支 `_ImageBranch` 通过导入的 `IMG_DEFAULT_BACKBONE` 自动切换为 SE-ResNet-154，保证阶段 4 的图像分支与阶段 3 的 MI 一致。

### 兼容与说明

- 通过命令行参数 `--backbone` 仍可显式指定使用 `resnet18` 或 `resnet50`，但默认配置与文献保持一致（seresnet154）。
- 现有基于 ResNet18 训练得到的 `runs/baseline_image/best.pt` 与对应的 `results/baseline_image_test.csv` 仍然有效，但严格来说属于“旧版 MI baseline”；在切换到 SE-ResNet-154 后，建议重新训练 image baseline 以获得新的 clean 结果用于论文主表。

## 2025-03-07 — 阶段 4 代码接线完成

### 本阶段完成内容

- 实现多模态融合模型 `models/fusion_model.py`：
  - `EqualLateFusionModel`: logits = 0.5 * logits_img + 0.5 * logits_txt。
  - `WeightedLateFusionModel`: 通过 softmax(alpha) 得到 (w_img, w_txt)，再做加权融合。
- 扩展 `train_baseline.py`：
  - 增加 `--model mm_equal` / `--model mm_weighted` 两种模式。
  - 多模态训练分支从 batch 中读取 `frontal_image`、`lateral_image`、`input_ids`、`attention_mask`、`label`，
    并以前向形式 `model(frontal_image, lateral_image, input_ids, attention_mask)` 调用融合模型。
- 扩展 `evaluate.py`：
  - 同样支持 `--model mm_equal` / `--model mm_weighted`，
    可加载对应多模态 checkpoint 并在 test set 上做前向推理，写入结果 CSV。

### 关键结果

- 多模态 equal fusion baseline（MM-equal）：Accuracy=**0.9601**，F1=**0.9689**，Loss=**0.1764**（`results/baseline_mm_equal_test.csv`）。
- 多模态 weighted fusion baseline（MM-weighted）：Accuracy=**0.9615**，F1=**0.9697**，Loss=**0.2211**（`results/baseline_mm_weighted_test.csv`）。

### 后续待办

1. 在服务器上运行 mm_equal / mm_weighted 的训练与评估命令，生成 `runs/baseline_mm_*.pt` 与 `results/baseline_mm_*_test.csv`。
2. 将多模态结果写入 stage4 文档与 experiment_log，对比 MI / MT / MM-equal / MM-weighted 的 clean 性能。

## 2025-03-07 — 阶段 5 代码接线完成

### 本阶段完成内容

- 实现图像攻击函数 `attacks/attacks_image.py`：FGSM (`fgsm_attack`) 与 PGD (`pgd_attack`)。
- 实现文本攻击函数 `attacks/attacks_text.py`：token 级 `delete_words` 与 `synonym_replace`。
- 扩展 `evaluate.py`：
  - 新增攻击相关参数: `--attack-mode {none,image,text,joint}`、`--image-attack {fgsm,pgd}`、`--epsilon`、`--pgd-alpha`、`--pgd-steps`、`--text-attack {delete,synonym}`、`--text-ratio`。
  - 在评估前可根据 attack 设置生成对抗输入，再计算 Loss / Accuracy / F1 并写入 CSV。

### 关键结果

- 当前阶段仅完成 **对抗攻击代码与评估入口接线**，尚未系统性跑完阶段 5 的全部攻击组合实验。
- 本日志暂不记录任何具体攻击下的 Accuracy / F1 / Loss 数值，待后续实验完成后统一补充。

### 后续待办

1. 按阶段 5 文档中的命令，针对 MI / MT / MM-equal / MM-weighted 运行 clean / image / text / joint 各类攻击设置。
2. 将不同 epsilon / ratio 组合下的结果整理为鲁棒性表格，并写入 results CSV 与阶段文档。

---

## 2025-03-07 — 阶段5 攻击实现修正

### 修正内容

- **图像攻击**：增加 clamp 到 ImageNet 有效 normalized 范围 `[(0-m)/s, (1-m)/s]`，避免对抗样本越界导致异常 Acc。
- **攻击参数**：将 epsilon 调整为与参考论文 fmed-12-1606238 等效的 normalized 值（8/255→0.14，0.2→0.88）。`run_all_stage5_attacks.sh` 中 FGSM 改为 eps=0.14/0.2/0.5，PGD 改为 eps=0.14/0.5、alpha=0.03/0.1、steps=10。
- **修正原因**：此前结果出现 ① FGSM ε 越大 Acc 越高（违反单调性）；② MM-equal 在仅攻击图像时 PGD 直接掉 0（与参考论文多模态更鲁棒的趋势不符）。根因分析见 `STAGE5_ATTACK_REVIEW_AND_FIX.md`。
- **本次为最小必要修改**：不改变攻击类型（FGSM/PGD/delete/synonym），不删除文本攻击实验。

---

## 2025-03-07 — 阶段5 评估指标补充（类别不平衡分析）

### 动机

阶段5 image attack 下出现部分“指标异常”（例如不同 epsilon 得到相同 Accuracy/F1、或非单调现象）。为判断是否与类别分布/阈值效应有关，补充更全面的二分类评估指标。

### 数据分布（label=0/1）

- all_samples.csv：0=1232(36.49%)，1=2144(63.51%)
- train.csv：0=862(36.49%)，1=1500(63.51%)
- val.csv：0=123(36.39%)，1=215(63.61%)
- test.csv：0=247(36.54%)，1=429(63.46%)

结论：train/val/test 的比例与全体一致，分层划分合理。

### 代码变更

- `evaluate.py` 在不改变现有实验流程与结果保存方式的前提下，额外输出并可写入 CSV：
  Precision、Recall、Specificity、Balanced Accuracy、Macro-F1、Confusion Matrix、Positive prediction rate（以及 TN/FP/FN/TP）。

---

## 2026-03-12 — 阶段 5 选定攻击强度下的正式结果（ResNet18 + pixel）

### 背景

- 使用 **ResNet18**（本地 ImageNet 预训练权重）重新训练 MI / MM-equal / MM-weighted，checkpoint 位于 `runs/resnet18/`。
- 图像攻击统一为 **`--eps-space pixel`**。过大 ε（如 0.03、0.2）下 MI 几乎崩溃；选定 **ε = 1×10⁻⁴** 作为主报告强度，**PGD 取 α = ε/steps（steps=10）**。
- 多模态 joint 实验：**弱图像攻击 + synonym（ratio=0.2）**。

### 关键结果摘要（test set，n=676）

**MI（image-only）**

- PGD ε=1e-4, α=1e-5, steps=10：Acc **0.0740**，F1 **0.1208**，Balanced Acc **0.0643**。
- PGD ε=5e-4：Acc/F1 **0**，混淆矩阵接近全预测 0（过强）。
- FGSM ε=1e-4：Acc **0.1124**，F1 **0.1781**。
- FGSM ε=5e-4：Acc **0.0044**，严重退化。

**MM-equal joint（synonym r=0.2）**

- FGSM ε=1e-4：Acc **0.7944**，F1 **0.8563**，Balanced Acc **0.7315**。
- PGD ε=1e-4, α=1e-5, steps=10：Acc **0.7234**，F1 **0.8117**，Balanced Acc **0.6438**。

**MM-weighted joint（synonym r=0.2）**

- FGSM ε=1e-4：Acc **0.8654**，F1 **0.8962**，Balanced Acc **0.8467**。
- PGD ε=1e-4, α=1e-5, steps=10：Acc **0.8580**，F1 **0.8909**，Balanced Acc **0.8374**。

### 结论

1. 相同弱图像扰动下，**多模态模型显著比 MI 更鲁棒**，与预期一致。
2. 正式文档与主表以 **`stage5`** 与 **`stage5_adversarial_attacks.md`（选定攻击强度）** 为准；详细数值表见 `stage5`。

### 代码与训练辅助（同期）

- `train_baseline.py` 增加 `--run-root`，可将 checkpoint 保存到自定义子目录（如 `runs/pre_train`）。
- `models/image_model.py`：ResNet18 可从 `pre_trained/resnet18-f37072fd.pth` 离线加载；seresnet154/152d 可从 `pre_trained/pytorch_model.bin` 加载 SE-ResNet-152d 结构权重（见该文件当前实现）。

---

## 2026-03-23 — 阶段 6（第一轮）记录同步：统一入口 + MM-dynamic

### 本次同步内容

- 新增并启用 `MM-dynamic`（energy-based dynamic fusion，QMF-lite 风格）：
  - 公共模块：`fusion.py`、`defense_config.py`
  - 多模态 clean loss：`losses.py` 中 `compute_multimodal_clean_loss`
  - 模型实现：`models/fusion_model.py` 中 `DynamicLateFusionModel`
- 将第六阶段第一轮接入**统一工程入口**（与前几阶段风格一致）：
  - 训练入口：`train_baseline.py --model mm_dynamic`
  - 评估入口：`evaluate.py --model mm_dynamic`
- 训练时保留 `MM-dynamic` 方法特性：
  - 每个 epoch 记录并打印 `mean_w_img`、`mean_w_txt`
  - clean-only 训练目标：
    `L = CE(z_fuse, y) + lambda_uni * ( CE(z_img, y) + CE(z_txt, y) )`

### 默认路径与命令口径

- 推荐保存目录：`runs/defence/baseline_mm_dynamic/best.pt`
- 训练命令口径统一为：
  `python train_baseline.py --model mm_dynamic ...`
- 测试命令口径统一为：
  `python evaluate.py --model mm_dynamic --checkpoint ...`

### 说明

- 第一轮仅完成 `MM-dynamic`（clean-only）与公共模块。
- 第二轮 joint adversarial training 代码已落地：统一用 `MM-equal-adv / MM-weighted-adv / MM-dynamic-adv`（FGSM 图像 + synonym 文本），并按 `L_total = beta*L_clean + (1-beta)*L_adv` 进行训练。
- 第三轮统一评估代码已落地：`evaluate.py` 支持 6 模型 × 6 场景（clean/image_fgsm/image_pgd/text_synonym/joint_fgsm_synonym/joint_pgd_synonym），并对 `mm_dynamic/mm_dynamic_adv` 额外输出 `mean_w_img/mean_w_txt`。
- 新增论文最终汇总脚本：`results/final/run_all_attacks_final.sh`，主表输出到 `results/final/all_attack_results.csv`。

---

## 2026-03-24 — 阶段 6 结果可视化同步（论文图表层次一/层次二）

### 本次同步内容

- 基于 `results/final/all_attack_results.csv` 新增论文图表产出脚本与结果目录：
  - `result_picture/generate_figures.py`
  - `result_picture/table_picture1/gen_level1.py`
  - `result_picture/table_picture2/gen_level2.py`
- 完成“层次一：总结果展示”（8 模型）：
  - 主表：`result_picture/table_picture1/table1_level1_main_results.csv`
  - 主图：`result_picture/table_picture1/fig1_level1_main_results.png/.pdf`
- 完成“层次二：防御效果对比”（6 个 MM 模型，joint 攻击）：
  - 防御对比表：`result_picture/table_picture2/table2_defense_comparison.csv`
  - Drop 表：`result_picture/table_picture2/table2_robustness_drop.csv`
  - 防御对比图：`result_picture/table_picture2/fig2_defense_comparison.png/.pdf`
  - Drop 图：`result_picture/table_picture2/fig2_drop_bar.png/.pdf`

### 本次图表规范与口径

- 图表样式统一为论文风格（serif 字体、浅灰 y 轴虚线网格、无顶部/右侧边框、无阴影/3D、导出 `png+pdf` 且 `dpi=300`）。
- 层次二模型顺序按“配对对照”更新为：
  - `MM-equal` → `MM-equal-adv`
  - `MM-weighted` → `MM-weighted-adv`
  - `MM-dynamic` → `MM-dynamic-adv`
- 数值口径保持与主结果 CSV 一致，不新增或虚构任何实验数据；不适用项在表中按 `—` 标注。
