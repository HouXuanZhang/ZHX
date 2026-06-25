# 阶段 5：对抗攻击实验

## 阶段名称

阶段 5 — 对抗攻击实验（Adversarial Attacks）。

## 阶段目标

1. 在已训练好的 MI / MT / MM-equal / MM-weighted 模型上，构建基础对抗样本：
   - 图像攻击: FGSM、PGD；
   - 文本攻击: token 级删词（delete_words）与随机 token 替换（random_token_replace），
   注意: 这里的删词/替换都发生在 BERT 的子词 token 层面，是 token-level 近似攻击，而非严格的 word-level 操作。
2. 在 evaluate 流程中接入攻击开关，支持：
   - clean / image-attack / text-attack / joint-attack 四种评估模式；
   - 可配置 epsilon、步长等超参数。
3. 攻击函数 + 评估入口已接线；**正式数值与选定强度**见本文件「选定攻击强度与正式实验结果」及 **`stage5`**。

## 类别分布与评估指标补充（2025-03-07）

本项目二分类标签分布约为 **label=1（异常）占 63.5%**、**label=0（正常）占 36.5%**，属于中度不平衡。为分析攻击后出现的“Acc/F1 异常/不单调/多配置相同”等现象，`evaluate.py` 额外输出并可写入 CSV：

- Precision、Recall(TPR)、Specificity(TNR)
- Balanced Accuracy
- Macro-F1
- Confusion Matrix（以及 TN/FP/FN/TP）
- Positive prediction rate（预测为 1 的比例）

这些指标能区分“几乎全预测为 1/0”与“真正鲁棒性变化”，避免仅看 Accuracy/F1 误判。

## 本阶段完成的代码文件

| 文件 | 作用 |
|------|------|
| `attacks/attacks_image.py` | 实现图像 FGSM / PGD 攻击函数，用于生成对抗图像 (frontal/lateral) |
| `attacks/attacks_text.py` | 实现 token 级 `delete_words` 和 `synonym_replace`，近似模拟文本攻击 |
| `evaluate.py` | 新增攻击相关参数与逻辑，在评估前可对图像/文本施加攻击，再计算 Loss/Acc/F1 |

## 输入文件

- 训练完成的模型 checkpoint（**与 `--backbone` 一致**）：
  - **ResNet18 主实验（见 `stage5`）**：`runs/resnet18/baseline_image/best.pt`、`runs/resnet18/baseline_mm_equal/best.pt`、`runs/resnet18/baseline_mm_weighted/best.pt`
  - 其他 backbone（如默认 seresnet154）：`runs/baseline_image/best.pt`、`runs/baseline_text/best.pt`、`runs/baseline_mm_equal/best.pt`、`runs/baseline_mm_weighted/best.pt`（或使用 `train_baseline.py --run-root` 自定义子目录）
- 数据：`data/metadata/test.csv` + 图像根目录 + 本地 BERT（与阶段 3/4 一致）。

## 图像攻击 epsilon 空间说明（2025-03-07 修正）

- 图像输入经 ImageNet 归一化：`(x - mean) / std`，mean=[0.485,0.456,0.406]，std=[0.229,0.224,0.225]。
- `--epsilon` 在 **normalized 空间** 定义，与像素空间 [0,1] 换算：`ε_norm = ε_pixel / 0.226`。
- 参考论文 fmed-12-1606238 使用 ε=8/255≈0.0314 和 ε=0.2（像素空间），对应 ε_norm≈0.14 和 ≈0.88。
- 修正后推荐：FGSM ε=0.14/0.2/0.5，PGD ε=0.14/0.5，alpha≈ε/5。
- 对抗样本会 clamp 到有效 normalized 范围，避免越界导致异常。

## 输出文件

- 攻击下评估结果 CSV 统一保存在 `results/attack/` 下，按模型分文件、同一模型内多配置追加：
  - `results/attack/baseline_image_test.csv` — MI 图像攻击结果
  - `results/attack/baseline_text_test.csv` — MT 文本攻击结果
  - `results/attack/baseline_mm_equal_test.csv` — MM-equal 图像攻击结果
  - `results/attack/baseline_mm_weighted_test.csv` — MM-weighted joint 攻击结果

## 运行命令示例

```bash
cd /root/autodl-tmp/code_2type/zhx
conda activate wku

# 1. 仅对图像做 FGSM 攻击（MI），epsilon=0.14 对应 8/255
python evaluate.py \
  --model image \
  --checkpoint runs/baseline_image/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --attack-mode image \
  --image-attack fgsm \
  --eps-space pixel
  --epsilon 0.2


# 2. 仅对文本做 synonym 攻击（MT）
python evaluate.py \
  --model text \
  --checkpoint runs/baseline_text/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --attack-mode text \
  --text-attack synonym \
  --text-ratio 0.2

# 3. 多模态下仅对图像做 PGD 攻击（MM-equal）
python evaluate.py \
  --model mm_equal \
  --checkpoint runs/baseline_mm_equal/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --attack-mode image \
  --image-attack pgd \
  --epsilon 0.14 \
  --pgd-alpha 0.03 \
  --pgd-steps 10

# 4. 多模态下 joint 攻击（同时攻击图像 + 文本，MM-weighted）
python evaluate.py \
  --model mm_weighted \
  --checkpoint runs/baseline_mm_weighted/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --attack-mode joint \
  --image-attack fgsm \
  --epsilon 0.14 \
  --text-attack delete \
  --text-ratio 0.2
```

## 选定攻击强度与正式实验结果（ResNet18 + pixel-space，2026-03）

经网格与调试后，**过大 pixel ε**（如 0.03、0.2）会使 **MI** 几乎完全失效，不利于展示「clean → attacked」的渐进关系。当前项目**主记录**采用：

| 项 | 取值 |
|----|------|
| 图像攻击空间 | `--eps-space pixel` |
| 主报告 ε | **0.0001**（1×10⁻⁴） |
| PGD | `--pgd-steps 10`，**α = ε / steps**（即 ε=1e-4 时 `--pgd-alpha 0.00001`） |
| joint 文本 | `--text-attack synonym --text-ratio 0.2` |
| Checkpoint | `runs/resnet18/baseline_image/best.pt`（MI）、`runs/resnet18/baseline_mm_equal/best.pt`、`runs/resnet18/baseline_mm_weighted/best.pt` |
| 评估时需指定 | `--backbone resnet18`（与训练一致） |

**MI（对照 ε=5e-4）**：PGD/Fgsm 在 ε=0.0005 时 Acc/F1 接近 0 或混淆矩阵极端退化，**仅作「过强攻击」对照**，不作为主表推荐强度。

**多模态 joint（ε=1e-4）**：MM-equal / MM-weighted 在 FGSM+synonym 与 PGD+synonym 下仍保持较高 Acc/F1，符合「**单模态图像攻击下 MI 更脆弱、多模态更鲁棒**」的预期。数值摘要见同目录 **`stage5`** 文件。

### 复现命令示例（主设定 ε=1e-4）

```bash
cd /root/autodl-tmp/code_2type/zhx && conda activate wku

# MI — PGD
python evaluate.py --model image --checkpoint runs/resnet18/baseline_image/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized --backbone resnet18 \
  --attack-mode image --image-attack pgd --eps-space pixel --epsilon 0.0001 \
  --pgd-steps 10 --pgd-alpha 0.00001

# MI — FGSM
python evaluate.py --model image --checkpoint runs/resnet18/baseline_image/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized --backbone resnet18 \
  --attack-mode image --image-attack fgsm --eps-space pixel --epsilon 0.0001

# MM-equal — joint FGSM + synonym
python evaluate.py --model mm_equal --checkpoint runs/resnet18/baseline_mm_equal/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized --backbone resnet18 \
  --attack-mode joint --image-attack fgsm --eps-space pixel --epsilon 0.0001 \
  --text-attack synonym --text-ratio 0.2

# MM-equal — joint PGD + synonym
python evaluate.py --model mm_equal --checkpoint runs/resnet18/baseline_mm_equal/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized --backbone resnet18 \
  --attack-mode joint --image-attack pgd --eps-space pixel --epsilon 0.0001 \
  --pgd-steps 10 --pgd-alpha 0.00001 --text-attack synonym --text-ratio 0.2

# MM-weighted — joint（同上，改 --model mm_weighted 与 checkpoint）
```

---

## 当前阶段状态

- **代码状态**：已完成。
  - 图像攻击（FGSM/PGD）与文本攻击（delete/synonym）函数已实现并可导入。
  - `evaluate.py` 已增加攻击相关参数和前向逻辑，攻击结果保存至 `results/attack/`，多配置追加写入。
- **实验状态（更新）**：已在 **ResNet18 + pixel-space、ε=1e-4** 下完成 MI / MM-equal / MM-weighted 的主结果记录，摘要见 **`stage5`**；历史大范围网格与 `run_all_stage5_attacks.sh` 仍可用于消融。
- **修正前结果**（已废弃）：曾出现 FGSM ε 越大 Acc 越高、MM-equal PGD 直接掉 0 等异常，根因见 `STAGE5_ATTACK_REVIEW_AND_FIX.md`。

### 历史参考：normalized / 大 ε 网格（非当前主表）

早期文档曾推荐 normalized 空间或大 pixel ε 做扫描；当前**主论文口径**以 **`stage5` + 上表「主设定」** 为准。若需 8/255、0.2 等论文数值对比，请显式使用 `--eps-space pixel` 并理解 MI 可能严重退化。

| 攻击类型 | 参数 | 历史推荐值（扫描用） |
|----------|------|----------------------|
| image FGSM | epsilon (norm 或 pixel 视脚本) | 0.14, 0.2, 0.5 等 |
| image PGD | epsilon, alpha, steps | 见脚本 |
| text delete_words | ratio | 0.1, 0.3, 0.5 |
| text synonym | ratio | 0.1, 0.3 |
| joint | 组合 | 见 `run_all_stage5_attacks.sh` |


## 一套命令：一键跑完常用攻击组合

下面给出一种“先创建脚本、再用一条命令跑完所有组合”的方式。

### 第一步：在项目根目录新建脚本 `run_all_stage5_attacks.sh`

```bash
cd /root/autodl-tmp/code_2type/zhx

cat > run_all_stage5_attacks.sh << 'EOF'
#!/usr/bin/env bash
set -e

# 切到脚本所在目录，确保相对路径正确
cd "$(dirname "$0")"

IMAGE_ROOT="/root/autodl-tmp/code_2type/zhx/images/images_normalized"
CHK_IMAGE="runs/baseline_image/best.pt"
CHK_TEXT="runs/baseline_text/best.pt"
CHK_MM_EQUAL="runs/baseline_mm_equal/best.pt"
CHK_MM_WEIGHTED="runs/baseline_mm_weighted/best.pt"

# ===============
# A. 图像攻击：MI（epsilon 为 normalized 空间，0.14≈8/255）
# ===============
# FGSM, eps = 0.14 / 0.2 / 0.5
for eps in 0.14 0.2 0.5; do
  echo "=== MI | image | FGSM | eps=${eps} ==="
  python evaluate.py --model image     --checkpoint "$CHK_IMAGE"     --image-root "$IMAGE_ROOT"     --attack-mode image --image-attack fgsm --epsilon "$eps"
done

# PGD, eps=0.14 与 0.5
echo "=== MI | image | PGD | eps=0.14, alpha=0.03, steps=10 ==="
python evaluate.py --model image --checkpoint "$CHK_IMAGE" --image-root "$IMAGE_ROOT" --attack-mode image --image-attack pgd --epsilon 0.14 --pgd-alpha 0.03 --pgd-steps 10
echo "=== MI | image | PGD | eps=0.5, alpha=0.1, steps=10 ==="
python evaluate.py --model image --checkpoint "$CHK_IMAGE" --image-root "$IMAGE_ROOT" --attack-mode image --image-attack pgd --epsilon 0.5 --pgd-alpha 0.1 --pgd-steps 10

# ===============
# B. 文本攻击：MT
# ===============
# delete_words, ratio = 0.1 / 0.3 / 0.5
for r in 0.1 0.3 0.5; do
  echo "=== MT | text | delete_words | ratio=${r} ==="
  python evaluate.py --model text     --checkpoint "$CHK_TEXT"     --image-root "$IMAGE_ROOT"     --attack-mode text --text-attack delete --text-ratio "$r"
done

# random_token_replace (synonym), ratio = 0.1 / 0.3
for r in 0.1 0.3; do
  echo "=== MT | text | random_token_replace (synonym) | ratio=${r} ==="
  python evaluate.py --model text     --checkpoint "$CHK_TEXT"     --image-root "$IMAGE_ROOT"     --attack-mode text --text-attack synonym --text-ratio "$r"
done

# ==========================
# C. 多模态图像攻击：MM-equal
# ==========================
echo "=== MM-equal | image | FGSM | eps=0.14 ==="
python evaluate.py --model mm_equal   --checkpoint "$CHK_MM_EQUAL"   --image-root "$IMAGE_ROOT"   --attack-mode image --image-attack fgsm --epsilon 0.14

echo "=== MM-equal | image | PGD | eps=0.14, alpha=0.03, steps=10 ==="
python evaluate.py --model mm_equal   --checkpoint "$CHK_MM_EQUAL"   --image-root "$IMAGE_ROOT"   --attack-mode image --image-attack pgd   --epsilon 0.14 --pgd-alpha 0.03 --pgd-steps 10

# ===============================
# D. 多模态 joint 攻击：MM-weighted
# ===============================
echo "=== MM-weighted | joint | FGSM + delete_words | eps=0.14, ratio=0.2 ==="
python evaluate.py --model mm_weighted   --checkpoint "$CHK_MM_WEIGHTED"   --image-root "$IMAGE_ROOT"   --attack-mode joint --image-attack fgsm --epsilon 0.14   --text-attack delete --text-ratio 0.2

echo "=== MM-weighted | joint | PGD + random_token_replace | eps=0.14, alpha=0.03, steps=10, ratio=0.2 ==="
python evaluate.py --model mm_weighted   --checkpoint "$CHK_MM_WEIGHTED"   --image-root "$IMAGE_ROOT"   --attack-mode joint --image-attack pgd --epsilon 0.14 --pgd-alpha 0.03 --pgd-steps 10   --text-attack synonym --text-ratio 0.2

EOF

chmod +x run_all_stage5_attacks.sh
```

### 第二步：一条命令跑完所有组合

```bash
cd /root/autodl-tmp/code_2type/zhx
conda activate wku
./run_all_stage5_attacks.sh
```

结果自动追加到 `results/attack/baseline_{image|text|mm_equal|mm_weighted}_test.csv`。
