# 论文写作主文档（统一交接版）

> 用途：给你自己或其他 AI 直接用于撰写论文实验章节。  
> 范围：从阶段 1 到阶段 6 的实验流程、代码入口、数据文件、结果文件、图表文件、可复现命令与可引用结论。  
> 更新时间：2026-03-24

---

## 0. 先给结论：现有记录是否足够支撑论文

现有记录**基本够支撑论文**，但存在三个问题：

1. 信息分散在多个文件（`stage1~stage6`、`experiment_log.md`、`whole_process`、`result_picture/...`）。
2. `whole_process` 内容过长且混有过程性对话，不适合直接喂给写作 AI。
3. 缺少“论文写作视角”的统一索引（研究问题 -> 实验配置 -> 结果表图 -> 文件路径）。

因此新增本文件作为**唯一总索引**，建议后续让其他 AI 仅基于本文件 + 指定结果 CSV 写论文。

---

## 1. 项目目标与研究主线（论文可直接引用）

- 任务：胸片多模态二分类（图像 frontal+lateral + 文本报告）。
- 核心比较维度：
  - 单模态 vs 多模态
  - 无防御 vs 有防御
  - 静态融合（equal/weighted） vs 动态融合（MM-dynamic）
- 阶段 6 重点：验证 adversarial training 和 dynamic fusion 在联合攻击（joint attack）下的鲁棒性收益。

---

## 2. 环境与基础路径

- 项目根目录：`/root/autodl-tmp/code_2type/zhx`
- Python 环境：`conda activate wku`
- 图像目录：`/root/autodl-tmp/code_2type/zhx/images/images_normalized`
- 主结果 CSV（论文主表来源）：`results/final/all_attack_results.csv`

---

## 3. 数据文件与划分（已验证）

目录：`data/metadata/`

- `all_samples.csv`：3376 条（label1=2144, label0=1232）
- `train.csv`：2362 条（label1=1500, label0=862）
- `val.csv`：338 条（label1=215, label0=123）
- `test.csv`：676 条（label1=429, label0=247）

原始数据源：
- `indiana_reports.csv`
- `indiana_projections.csv`

---

## 4. 阶段化流程与对应文档

### 阶段 1：数据准备
- 文档：`stage1_data_preparation.md`
- 脚本：`check_raw_data.py`, `prepare_indiana_dataset.py`, `clean_metadata.py`

### 阶段 2：数据划分与读取
- 文档：`stage2_data_split_and_loading.md`
- 脚本：`split_dataset.py`, `dataset.py`, `transforms.py`

### 阶段 3：单模态 baseline（MI/MT）
- 文档：`stage3_single_modal_baseline.md`
- 代码：`models/image_model.py`, `models/text_model.py`, `train_baseline.py`, `evaluate.py`

### 阶段 4：多模态 baseline（MM-equal/MM-weighted）
- 文档：`stage4_multimodal_baseline.md`
- 代码：`models/fusion_model.py`, `train_baseline.py`, `evaluate.py`

### 阶段 5：攻击评估
- 文档（主）：`stage5`、`stage5_adversarial_attacks.md`
- 复盘：`STAGE5_ATTACK_REVIEW_AND_FIX.md`
- 代码：`attacks/attacks_image.py`, `attacks/attacks_text.py`, `evaluate.py`

### 阶段 6：防御实验（本论文核心）
- 文档：`stage6_defense_experiments.md`
- 关键代码：`fusion.py`, `defense_config.py`, `losses.py`, `train_baseline.py`, `evaluate.py`
- 新模型：`MM-dynamic`, `MM-equal-adv`, `MM-weighted-adv`, `MM-dynamic-adv`

---

## 5. 最终模型与 checkpoint 映射（论文实验可复现）

### 基线（resnet18）
- MI：`runs/resnet18/baseline_image/best.pt`
- MT：`runs/resnet18/baseline_text/best.pt`
- MM-equal：`runs/resnet18/baseline_mm_equal/best.pt`
- MM-weighted：`runs/resnet18/baseline_mm_weighted/best.pt`

### 防御（stage6）
- MM-dynamic：`runs/defence/baseline_mm_dynamic/best.pt`
- MM-equal-adv：`runs/defence/baseline_mm_equal_adv/best.pt`
- MM-weighted-adv：`runs/defence/baseline_mm_weighted_adv/best.pt`
- MM-dynamic-adv：`runs/defence/baseline_mm_dynamic_adv/best.pt`

---

## 6. 评估配置口径（必须统一写在论文）

### 图像攻击
- eps space：`pixel`
- FGSM：`epsilon=0.0001`（另有 MI 对照 `0.0005`）
- PGD：`epsilon=0.0001, steps=10, alpha=0.00001`（另有 MI 对照 `0.0005, alpha=0.00005`）

### 文本攻击
- synonym replacement：`ratio=0.2`
- delete words：`ratio=0.2`（主要用于 MT）

### 联合攻击（joint）
- `joint_fgsm_synonym`: image FGSM + text synonym(r=0.2)
- `joint_pgd_synonym`: image PGD + text synonym(r=0.2)

---

## 7. 最终结果主文件与覆盖范围

主文件：`results/final/all_attack_results.csv`

- 总记录数：44 条
- 包含模型：`image`, `text`, `mm_equal`, `mm_weighted`, `mm_dynamic`, `mm_equal_adv`, `mm_weighted_adv`, `mm_dynamic_adv`
- 包含攻击模式：`clean`, `image`, `text`, `image_fgsm`, `image_pgd`, `joint_fgsm_synonym`, `joint_pgd_synonym`, `text_synonym`

复现实验脚本：`results/final/run_all_attacks_final.sh`

运行方式：
```bash
cd /root/autodl-tmp/code_2type/zhx
conda activate wku
bash /root/autodl-tmp/code_2type/zhx/results/final/run_all_attacks_final.sh
```

---

## 8. 论文图表资产（已产出）

### 通用图表（基于 final CSV）
目录：`result_picture/`
- `fig4a_main_results_image.png/.pdf`
- `fig4b_main_results_text_joint.png/.pdf`
- `fig5_robustness_drop.png/.pdf`
- `fig6_dynamic_weights.png/.pdf`
- `fig7_clean_vs_attack.png/.pdf`
- 对应表：`table1_main_results_f1.csv`, `table1_main_results_acc.csv`, `table2_robustness_drop_f1.csv`, `table3_dynamic_weights.csv`

### 层次一（总结果）
目录：`result_picture/table_picture1/`
- 脚本：`gen_level1.py`
- 表：`table1_level1_main_results.csv`
- 图：`fig1_level1_main_results.png/.pdf`

### 层次二（防御对比）
目录：`result_picture/table_picture2/`
- 脚本：`gen_level2.py`
- 表：`table2_defense_comparison.csv`
- Drop 表：`table2_robustness_drop.csv`
- 图：`fig2_defense_comparison.png/.pdf`
- Drop 图：`fig2_drop_bar.png/.pdf`

> 层次二模型顺序（已调整为配对展示）：  
> `MM-equal` → `MM-equal-adv` → `MM-weighted` → `MM-weighted-adv` → `MM-dynamic` → `MM-dynamic-adv`

---

## 9. 论文可直接引用的关键结果（F1，保留 2 位）

### 9.1 层次一主表（节选）
来源：`result_picture/table_picture1/table1_level1_main_results.csv`

- MI：Clean 0.76，Img-FGSM(1e-4) 0.18，Img-PGD(1e-4) 0.12，强攻击(5e-4)近崩溃
- MT：Clean 0.97，Txt-Synonym 0.95，Txt-Delete 0.95
- MM-equal：Joint-FGSM 0.86，Joint-PGD 0.81
- MM-weighted：Joint-FGSM 0.90，Joint-PGD 0.89
- MM-dynamic：Joint-FGSM 0.90，Joint-PGD 0.88
- MM-equal-adv：Joint-FGSM 0.96，Joint-PGD 0.96
- MM-weighted-adv：Joint-FGSM 0.96，Joint-PGD 0.96
- MM-dynamic-adv：Joint-FGSM 0.94，Joint-PGD 0.94

### 9.2 层次二防御对比表（完整）
来源：`result_picture/table_picture2/table2_defense_comparison.csv`

| 模型 | Joint-FGSM | Joint-PGD |
|---|---:|---:|
| MM-equal | 0.86 | 0.81 |
| MM-equal-adv | 0.96 | 0.96 |
| MM-weighted | 0.90 | 0.89 |
| MM-weighted-adv | 0.96 | 0.96 |
| MM-dynamic | 0.90 | 0.88 |
| MM-dynamic-adv | 0.94 | 0.94 |

### 9.3 层次二 Drop 表（完整）
来源：`result_picture/table_picture2/table2_robustness_drop.csv`

| 模型 | Clean F1 | Drop_FGSM | Drop_PGD |
|---|---:|---:|---:|
| MM-equal | 0.97 | 0.11 | 0.16 |
| MM-equal-adv | 0.98 | 0.01 | 0.01 |
| MM-weighted | 0.97 | 0.07 | 0.08 |
| MM-weighted-adv | 0.97 | 0.02 | 0.02 |
| MM-dynamic | 0.97 | 0.07 | 0.09 |
| MM-dynamic-adv | 0.97 | 0.02 | 0.03 |

可写结论（对应层次二）：
- adversarial training 显著提升 joint attack 鲁棒性；
- defended 模型在 joint 场景下 F1 稳定在 0.94~0.96；
- undefended 模型在 joint 场景下明显下降（最低到 0.81）；
- 从 Drop 角度，defended 模型下降幅度显著更小。

---

## 10. 建议的论文正文放置策略

- 正文主放：
  1) 层次一总结果表 + 图（全景对比）  
  2) 层次二防御对比图 + 防御对比表（核心结论）
- 附录可放：
  - Drop 图/表细节
  - 动态权重表和额外分析图
  - 全量攻击结果 CSV 扩展列（precision/recall/confusion matrix 等）

---

## 11. 给“其他AI写论文”的最小输入包（建议）

把以下 6 个文件直接给对方 AI：

1. `thesis_writing_master_doc.md`（本文件）
2. `stage6_defense_experiments.md`
3. `results/final/all_attack_results.csv`
4. `result_picture/table_picture1/table1_level1_main_results.csv`
5. `result_picture/table_picture2/table2_defense_comparison.csv`
6. `result_picture/table_picture2/table2_robustness_drop.csv`

如果要 AI 直接写“实验结果与讨论”章节，再额外给：
- `result_picture/table_picture1/fig1_level1_main_results.png`
- `result_picture/table_picture2/fig2_defense_comparison.png`
- `result_picture/table_picture2/fig2_drop_bar.png`

---

## 12. 可直接复制给其他AI的提示词模板

```text
你是一名医学多模态机器学习论文写作助手。请严格基于我提供的文档和CSV写作，不要虚构结果。

输入材料：
1) thesis_writing_master_doc.md
2) stage6_defense_experiments.md
3) results/final/all_attack_results.csv
4) table1_level1_main_results.csv
5) table2_defense_comparison.csv
6) table2_robustness_drop.csv

写作任务：
- 输出“实验设置”“总体结果（层次一）”“防御效果对比（层次二）”“讨论与局限”四个小节。
- 必须使用文档内已有数值；所有指标保留两位小数。
- 对联合攻击结果重点分析 undefended vs defended 差异。
- 给出图表引用建议（Figure/Table 的引用句）。
- 语言风格：学术、客观、可直接放入论文正文。
```

---

## 13. 注意事项（避免后续写作错误）

- 论文主结果请以 `results/final/all_attack_results.csv` 为唯一口径。
- 不要把历史中间 CSV（`results/attack/*`）与最终主表混用。
- 阶段 6 的核心比较对象是 6 个 MM 模型，不再扩展 MI/MT 的 adv 训练分支。
- 图像攻击口径必须标明为 pixel space（这是本项目关键设置）。

