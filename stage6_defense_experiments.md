# 阶段 6：多模态防御实验（Defense Experiments）

## 阶段名称

阶段 6 — 防御实验（Defense Experiments）：`MM-dynamic`（融合级防御）与后续对抗训练方案。

本阶段分为 3 轮逐步实现；当前代码状态为：**第 1 轮已完成并已并入统一训练/评估入口**。

## 阶段目标（按轮次）

1. **第一轮（已实现）**
   - 实现公共模块：`fusion.py / losses.py / defense_config.py`
   - 在现有 `MM-equal / MM-weighted` 结构上新增 `MM-dynamic`（只替换 late fusion）
   - 训练只用 clean data，不做 adversarial training
   - 训练日志记录每个 epoch 的 `mean(w_img)` 与 `mean(w_txt)`

2. **第二轮（已实现代码，待跑实验）**
   - 实现 `MM-equal-adv / MM-weighted-adv`（joint adversarial training）
   - 实现 `MM-dynamic-adv`（dynamic fusion + joint adversarial training）
   - 统一采用一套 joint adversarial training 配置：
     - 图像：FGSM（epsilon=0.0001）
     - 文本：synonym replacement（ratio=0.2）
   - 损失采用：`L_total = beta * L_clean + (1-beta) * L_adv`（默认 `beta=0.5`）

3. **第三轮（已实现代码，待跑全量实验）**
   - 统一评估脚本 `evaluate.py` 已支持 6 模型（`mm_equal/mm_weighted/mm_dynamic` + `*_adv`）
   - 支持 clean / image_fgsm / image_pgd / text_synonym / joint_fgsm_synonym / joint_pgd_synonym
   - 动态模型会额外记录 `mean_w_img/mean_w_txt`
   - 汇总结果文件：`results/attack/all_stage6_defense_results.csv`

## 第一轮已完成内容

### 1) 公共模块（新增）

- `fusion.py`
  - 实现 energy-based 样本级动态融合（QMF-lite 风格）
  - 输入：`z_img`, `z_txt`
  - 计算：
    - `E_img = -T_img * logsumexp(z_img / T_img)`
    - `E_txt = -T_txt * logsumexp(z_txt / T_txt)`
    - `s_img = -E_img`, `s_txt = -E_txt`
    - `w_img, w_txt = softmax([s_img, s_txt] / tau)`
    - `z_fuse = w_img * z_img + w_txt * z_txt`
  - 返回：`(z_fuse, w_img, w_txt)`，便于记录分析

- `losses.py`
  - 新增可复用 clean 多模态训练 loss：
    - `L = CE(z_fuse, y) + lambda_uni * ( CE(z_img, y) + CE(z_txt, y) )`
  - 当前不实现 adv loss，只保留第二轮可复用的接口风格

- `defense_config.py`
  - 统一存放 defense 相关超参（已包含预留项）
  - 至少包括：`T_img / T_txt / tau / lambda_uni / beta / fgsm epsilon / text synonym ratio`

### 2) `MM-dynamic`（新增模型 + 统一入口）

- 修改文件：`models/fusion_model.py`
  - 新增 `DynamicLateFusionModel`
  - 保持现有 image encoder 与 text encoder 不变
  - late fusion 从 equal / weighted 替换为 `fusion.energy_based_dynamic_fusion`
  - `forward(..., return_weights=True)` 返回 `w_img/w_txt` 与训练所需的分支 logits

- 统一接入：`train_baseline.py`
  - `--model` 新增 `mm_dynamic`，与 `image/text/mm_equal/mm_weighted` 同入口
  - 只训练 clean data（不做 adversarial training）
  - 训练损失：clean 多模态 loss（见 `losses.py`）
  - 每个 epoch 额外记录：
    - `mean_w_img`
    - `mean_w_txt`
  - 保存 best checkpoint：
    - 默认 `runs/defence/baseline_mm_dynamic/best.pt`（可用 `--run-root` 覆盖）

- 统一接入：`evaluate.py`
  - `--model` 新增 `mm_dynamic`
  - 支持 clean 与现有攻击评估流程（与前几阶段一致的入口风格）

## 训练与测试命令（第一轮：MM-dynamic）

进入项目根目录：

```bash
cd /root/autodl-tmp/code_2type/zhx
conda activate wku
```

训练（建议显式指定 `--backbone resnet18`，以避免环境缺少 `timm` 导致的非 resnet18 backbone 加载失败）：

```bash
python train_baseline.py \
  --model mm_dynamic \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --backbone resnet18 \
  --epochs 20 \
  --batch-size 32 \
  --image-lr 1e-4 \
  --T-img 1.0 \
  --T-txt 1.0 \
  --tau 2.0 \
  --lambda-uni 0.2 \
  --run-root runs/defence
```

测试（clean）：

```bash
python evaluate.py \
  --model mm_dynamic \
  --checkpoint /root/autodl-tmp/code_2type/zhx/runs/defence/baseline_mm_dynamic/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --backbone resnet18 \
  --t-img 1.0 \
  --t-txt 1.0 \
  --tau 2.0
```

## 第二轮训练命令（joint adversarial training）

1) `MM-equal-adv`
```bash
python train_baseline.py \
  --model mm_equal_adv \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --backbone resnet18 \
  --epochs 20 \
  --batch-size 32 \
  --image-lr 1e-4 \
  --epsilon 0.0001 \
  --text-synonym-ratio 0.2 \
  --beta 0.5 \
  --lambda-uni 0.2 \
  --run-root runs/defence
```

2) `MM-weighted-adv`
```bash
python train_baseline.py \
  --model mm_weighted_adv \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --backbone resnet18 \
  --epochs 20 \
  --batch-size 32 \
  --image-lr 1e-4 \
  --epsilon 0.0001 \
  --text-synonym-ratio 0.2 \
  --beta 0.5 \
  --lambda-uni 0.2 \
  --run-root runs/defence
```

3) `MM-dynamic-adv`
```bash
python train_baseline.py \
  --model mm_dynamic_adv \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --backbone resnet18 \
  --epochs 20 \
  --batch-size 32 \
  --image-lr 1e-4 \
  --epsilon 0.0001 \
  --text-synonym-ratio 0.2 \
  --beta 0.5 \
  --lambda-uni 0.2 \
  --T-img 1.0 --T-txt 1.0 --tau 2.0 \
  --run-root runs/defence
```

## 当前阶段状态

- 代码层面
  - 第一轮已落地：公共模块 + `MM-dynamic`（并入统一入口 `train_baseline.py / evaluate.py`）
  - 第二轮 joint adversarial training 代码已落地：`train_baseline.py --model mm_*_adv`
  - 第三轮统一评估代码已落地：`evaluate.py` 支持 6 模型 × 6 场景，含 dynamic 权重统计

- 实验层面
  - 目前本记录文件不包含任何 test/robustness 数值
  - 待你跑完各训练命令后，把 best checkpoint 与验证结果补充进来

## 第三轮：统一评估（6 模型 × 6 场景）

本轮只做 `evaluate.py` 的测试，不再训练。

建议你以一键循环的方式跑完所有组合；每次运行会把结果写入：
- `results/baseline_<model>_test.csv`
- `results/attack/all_stage6_defense_results.csv`

如果你要“论文专用最终结果”（集中在 `results/final`，并避免主表被旧结果污染），请优先使用：
- 脚本：`results/final/run_all_attacks_final.sh`
- 主表：`results/final/all_attack_results.csv`

动态模型（`MM-dynamic` / `MM-dynamic-adv`）会额外在 CSV 里包含 `mean_w_img / mean_w_txt`，且不同 `--scenario` 下都会记录。

### 一键跑完（推荐）

```bash
cd /root/autodl-tmp/code_2type/zhx
conda activate wku

IMG_ROOT="/root/autodl-tmp/code_2type/zhx/images/images_normalized"
BACKBONE="resnet18"

# clean / FGSM / PGD / text synonym / joint（FGSM+syn / PGD+syn）
SCENARIOS=("clean" "image_fgsm" "image_pgd" "text_synonym" "joint_fgsm_synonym" "joint_pgd_synonym")

# SCENARIOS=("joint_pgd_synonym")
for MODEL in "mm_equal" "mm_weighted" "mm_dynamic" "mm_equal_adv" "mm_weighted_adv" "mm_dynamic_adv"; do
  case "$MODEL" in
    "mm_equal")
      CKPT="runs/resnet18/baseline_mm_equal/best.pt"
      ;;
    "mm_weighted")
      CKPT="runs/resnet18/baseline_mm_weighted/best.pt"
      ;;
    "mm_dynamic")
      CKPT="runs/defence/baseline_mm_dynamic/best.pt"
      ;;
    "mm_equal_adv")
      CKPT="runs/defence/baseline_mm_equal_adv/best.pt"
      ;;
    "mm_weighted_adv")
      CKPT="runs/defence/baseline_mm_weighted_adv/best.pt"
      ;;
    "mm_dynamic_adv")
      CKPT="runs/defence/baseline_mm_dynamic_adv/best.pt"
      ;;
    *)
      echo "Unknown MODEL=$MODEL"
      exit 1
      ;;
  esac

  for SCN in "${SCENARIOS[@]}"; do
    echo "=== Evaluating model=$MODEL scenario=$SCN checkpoint=$CKPT ==="
    python evaluate.py \
      --model "$MODEL" \
      --checkpoint "$CKPT" \
      --image-root "$IMG_ROOT" \
      --backbone "$BACKBONE" \
      --batch-size 16 \
      --t-img 1.0 --t-txt 1.0 --tau 2.0 \
      --eps-space pixel \
      --scenario "$SCN" \
      --output-csv "" 2>/dev/null
  done
done
```

### 论文最终版一键脚本（推荐用于出表）

```bash
cd /root/autodl-tmp/code_2type/zhx
conda activate wku
bash /root/autodl-tmp/code_2type/zhx/results/final/run_all_attacks_final.sh
```

### 评估参数口径说明

你无需手动再设置 epsilon/steps/alpha/synonym ratio：通过 `--scenario` 已经固定成下面这套默认值：
- FGSM epsilon = `0.0001`
- PGD epsilon = `0.0001`
- PGD steps = `10`
- PGD alpha = `0.00001`
- synonym ratio = `0.2`

## 论文图表产出（结果可视化）

基于最终汇总结果 `results/final/all_attack_results.csv`，已补充论文可直接使用的“层次一/层次二”图表与表格输出。

### 层次一：总结果展示（8 模型）

- 目录：`result_picture/table_picture1/`
- 生成脚本：`result_picture/table_picture1/gen_level1.py`
- 产出文件：
  - `table1_level1_main_results.csv`
  - `fig1_level1_main_results.png`
  - `fig1_level1_main_results.pdf`

模型顺序固定：
- `MI`
- `MT`
- `MM-equal`
- `MM-weighted`
- `MM-dynamic`
- `MM-equal-adv`
- `MM-weighted-adv`
- `MM-dynamic-adv`

### 层次二：防御效果对比（6 个 MM 模型，joint 攻击）

- 目录：`result_picture/table_picture2/`
- 生成脚本：`result_picture/table_picture2/gen_level2.py`
- 产出文件：
  - `table2_defense_comparison.csv`
  - `table2_robustness_drop.csv`
  - `fig2_defense_comparison.png`
  - `fig2_defense_comparison.pdf`
  - `fig2_drop_bar.png`
  - `fig2_drop_bar.pdf`

层次二模型顺序（按配对对照）：
- `MM-equal`, `MM-equal-adv`
- `MM-weighted`, `MM-weighted-adv`
- `MM-dynamic`, `MM-dynamic-adv`

### 图表风格口径

- 统一为论文风格：serif 字体、白底、浅灰 y 轴虚线网格、柱子黑色边框、无阴影/3D。
- 导出统一为 `PNG + PDF`，`dpi=300`。
- 数值全部来自总结果 CSV；不适用项在表中以 `—` 标注。


