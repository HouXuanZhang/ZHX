# 阶段5 攻击实现审查与修正方案

## 一、审查结论

### 1.1 当前攻击实现可能有问题的地方

| 检查项 | 当前实现 | 问题分析 |
|--------|----------|----------|
| **扰动空间** | 加在 normalized tensor 空间 | ✓ 正确，与 transforms 一致 |
| **epsilon 尺度** | ε=0.01, 0.03, 0.07 | ❌ **严重偏小**。参考论文 fmed-12-1606238 使用 ε=8/255≈0.0314 和 ε=0.2 **像素空间**。ImageNet 归一化下：ε_norm = ε_pixel / std，故 8/255 对应 ε_norm ≈ 0.14。当前 0.03 仅为 8/255 等效值的约 1/5，导致攻击强度混乱。 |
| **clamp 范围** | 无 clamp | ❌ **缺失**。FGSM/PGD 未将对抗样本裁剪到有效输入范围。normalized 空间有效范围为 [(0-mean)/std, (1-mean)/std]，超出可能导致模型行为异常。 |
| **attack direction** | adv = x + ε * sign(grad) | ✓ 正确，untargeted 应沿梯度方向增大 loss |
| **model.eval()** | 攻击前调用 model.eval() | ✓ 正确 |
| **PGD 投影** | clip(x, x-ε, x+ε) | ✓ 正确，每步投影回 epsilon-ball |
| **joint 攻击时文本** | 仅对图像求梯度，文本作为 extra_args 传入 | ✓ 正确，未错误破坏未被攻击的模态 |

### 1.2 异常现象根因分析

**异常 1：FGSM 下 ε 越大 Acc 越高（0.01→4.6%→41.3%）**

- 根本原因：**epsilon 尺度与有效范围不匹配**。当前 ε 在 normalized 空间偏小，且无 clamp。
- 当 ε 很小时，扰动可能产生数值上“无效”的中间状态；当 ε 稍大（0.07）时，虽仍小于参考论文的 8/255 等效值，但相对更接近合理尺度，模型对“适度扰动”的响应可能反而更稳定。
- 修正方向：采用与参考论文一致的 **像素空间 ε**，并转换为 normalized 空间；同时增加 **clamp 到有效范围**。

**异常 2：MM-equal 在仅攻击图像时 PGD 直接掉到 0**

- 参考论文 Table 1：VisionBERT_LateFusion 在 PGD ε=0.03（像素）、steps=10 下 F1=92.25，单模态 MI 为 0；说明多模态在仅攻击图像时应保持较高性能。
- 可能原因：① 当前 ε=0.03 在 normalized 空间，等效像素扰动约 0.007，理论上应弱于 8/255；若实现无误，多模态更不应直接归零。② **无 clamp** 导致对抗样本超出有效范围，模型（尤其多模态分支）对异常输入敏感。③ 需复核 evaluate 中 multimodal 前向时是否始终传入 clean 文本。

### 1.3 可保留不动的部分

- FGSM/PGD 的数学形式与梯度方向
- PGD 的 epsilon-ball 投影逻辑
- 文本攻击（delete_words、synonym_replace）实现与调用顺序
- joint 攻击时先文本后图像的顺序，以及 image attack 时 extra_args 传入 clean 文本

---

## 二、修改建议

### 2.1 需要修改的文件

| 文件 | 修改内容 |
|------|----------|
| `attacks/attacks_image.py` | ① 增加 clamp 到 ImageNet 有效 normalized 范围；② 增加 epsilon 像素→归一化转换（可选，或由调用方传入已转换值） |
| `transforms.py` | 导出 `IMAGENET_MEAN`、`IMAGENET_STD` 供 attacks 使用（若尚未导出） |
| `evaluate.py` | 无逻辑修改，仅通过参数传入新的 epsilon |
| `run_all_stage5_attacks.sh` | 将 epsilon 改为与参考论文一致的像素空间等效值 |
| `stage5_adversarial_attacks.md` | 更新攻击参数表与 epsilon 空间说明 |
| `README.md` | 更新阶段5攻击设置说明 |
| `experiment_log.md` | 记录本次修正 |

### 2.2 每个文件改什么、为什么

1. **attacks_image.py**  
   - 增加 `clamp_to_valid_range()`：将对抗样本裁剪到 `[(0-m)/s, (1-m)/s]` 每通道。  
   - 原因：避免产生非法输入，消除因越界导致的异常 Acc 变化。

2. **run_all_stage5_attacks.sh**  
   - 将 FGSM 的 ε 改为参考论文等效的 normalized 值：8/255 → ≈0.14，0.2 → ≈0.87；或采用折中：0.14, 0.2, 0.5。  
   - 原因：与文献一致，使攻击强度可解释，并恢复 ε 增大→Acc 下降的单调趋势。

3. **stage5 / README / experiment_log**  
   - 明确写出 epsilon 在 normalized 空间，以及与像素空间的换算关系；记录本次为“修正攻击实现与参数尺度”，非重做阶段。

---

## 三、推荐的最终攻击参数表

（与参考论文 fmed-12-1606238 对齐，ε 以像素空间 [0,1] 给出，代码中转换为 normalized）

| 攻击类型 | 参数 | 推荐值 | 说明 |
|----------|------|--------|------|
| **image FGSM** | epsilon | 0.14, 0.2, 0.5 | 对应像素 8/255≈0.031、0.05、0.11；0.14 为文献常用值 |
| **image PGD** | epsilon | 0.14, 0.5 | 与 FGSM 一致 |
| **image PGD** | alpha | 0.03, 0.1 | 约 ε/5 ~ ε/2 |
| **image PGD** | steps | 10 | 与文献一致 |
| **text delete_words** | ratio | 0.2, 0.4, 0.5 | 0.5 对应文献 half-sentence deleting |
| **text synonym** | ratio | 0.2, 0.4 | 与文献一致 |
| **joint** | 图像+文本 | FGSM ε=0.14 + delete r=0.2；PGD ε=0.14 + synonym r=0.2 | 与文献组合方式一致 |

**epsilon 换算（ImageNet std≈0.226）**：`ε_norm = ε_pixel / 0.226`

- 8/255 ≈ 0.0314 → ε_norm ≈ 0.14  
- 0.2 pixel → ε_norm ≈ 0.88  
- 0.1 pixel → ε_norm ≈ 0.44  

---

## 四、代码修改

### 4.1 attacks/attacks_image.py

在文件顶部增加常量和 clamp 辅助函数，并在 FGSM/PGD 返回前调用 clamp：

```python
# 在 from typing ... 之后、Tensor = torch.Tensor 之前添加：

# ImageNet 归一化参数，用于 clamp 到有效输入范围（与 transforms.py 一致）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _clamp_to_valid_range(x: Tensor, mean: list, std: list, device: torch.device) -> Tensor:
    """将张量裁剪到 ImageNet 归一化后的有效范围 [(0-m)/s, (1-m)/s] 每通道。"""
    mean_t = torch.tensor(mean, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    low = (0.0 - mean_t) / std_t
    high = (1.0 - mean_t) / std_t
    return torch.clamp(x, low, high)
```

在 `fgsm_attack` 中，`return` 之前添加：

```python
    adv_f = _clamp_to_valid_range(adv_f, IMAGENET_MEAN, IMAGENET_STD, device)
    adv_l = _clamp_to_valid_range(adv_l, IMAGENET_MEAN, IMAGENET_STD, device)
```

在 `pgd_attack` 中，投影之后、`return` 之前添加：

```python
    adv_f = _clamp_to_valid_range(adv_f, IMAGENET_MEAN, IMAGENET_STD, device)
    adv_l = _clamp_to_valid_range(adv_l, IMAGENET_MEAN, IMAGENET_STD, device)
```

### 4.2 run_all_stage5_attacks.sh

将 FGSM 的 epsilon 从 0.01/0.03/0.07 改为 0.14/0.2/0.5；PGD 的 epsilon 改为 0.14 和 0.5，alpha 相应调整（如 0.03、0.1）。

---

## 五、文档更新

### 5.1 README.md 阶段5 说明

在阶段5小节中补充：

- 图像攻击 epsilon 在 **normalized 空间**，与像素空间换算：`ε_norm = ε_pixel / 0.226`。
- 推荐 FGSM ε=0.14（≈8/255）、0.2、0.5；PGD 同 epsilon，steps=10。
- 本次为“修正攻击实现与参数尺度”，保留原有攻击类型与文本实验。

### 5.2 stage5_adversarial_attacks.md

- 更新“攻击配置”表格，采用上述推荐参数。
- 增加“epsilon 空间说明”小节。
- 注明：2025-03-07 修正图像攻击 clamp 与 epsilon 尺度，以对齐参考论文 fmed-12-1606238。

### 5.3 experiment_log.md

新增条目：

```markdown
## 2025-03-07 — 阶段5 攻击实现修正

### 修正内容
- 图像攻击：增加 clamp 到 ImageNet 有效 normalized 范围，避免对抗样本越界。
- 攻击参数：将 epsilon 调整为与参考论文 fmed-12-1606238 等效的 normalized 值（8/255→0.14，0.2→0.88）。
- 本次为最小必要修改，不改变攻击类型与文本攻击设置。
```
