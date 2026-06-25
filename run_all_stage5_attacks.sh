#!/usr/bin/env bash
set -euo pipefail

# Stage5: 固定 10 个实验（ResNet18 checkpoint，pixel-space 图像攻击）
# - 自动依次运行 10 个实验
# - 每个实验调用 evaluate.py
# - 统一追加保存到 results/attack/full_attack_results.csv（仅写入精简字段）
#
# 使用前：
#   conda activate wku
#   cd /root/autodl-tmp/code_2type/zhx

cd "$(dirname "$0")"

IMAGE_ROOT="/root/autodl-tmp/code_2type/zhx/images/images_normalized"
RUNS_ROOT="/root/autodl-tmp/code_2type/zhx/runs/resnet18"

CHK_IMAGE="${RUNS_ROOT}/baseline_image/best.pt"
CHK_TEXT="${RUNS_ROOT}/baseline_text/best.pt"
CHK_MM="${RUNS_ROOT}/baseline_mm_equal/best.pt"

OUT_CSV="results/attack/full_attack_results.csv"
mkdir -p "results/attack"
rm -f "$OUT_CSV"

TOTAL=10
i=0

run_eval () {
  i=$((i+1))
  local name="$1"
  shift
  echo "Running experiment ${i}/${TOTAL} : ${name}"
  python evaluate.py \
    --attack-name "${name}" \
    --output-csv "${OUT_CSV}" \
    "$@"
}

###############################################################################
# MI（image-only）4 个：pixel-space FGSM/PGD
###############################################################################


'''
python evaluate.py 
  --model image 
  --checkpoint runs/baseline_image/best.pt 
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized 
  --backbone seresnet154 
  --no-image-pretrained 
  --attack-mode image 
  --image-attack fgsm 
  --eps-space pixel 
  --epsilon 0.001 
  --debug-attack

python evaluate.py \
  --model image \
  --checkpoint runs/baseline_image/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --backbone seresnet154 \
  --no-image-pretrained \
  --attack-mode image \
  --image-attack fgsm \
  --eps-space pixel \
  --epsilon 0.001 \
  --debug-attack
# FGSM, eps = 0.03（pixel）
python evaluate.py \
  --model image \
  --checkpoint /root/autodl-tmp/code_2type/zhx/runs/pre_train/baseline_image_resnet18.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --backbone resnet18 \
  --attack-mode image \
  --image-attack fgsm \
  --eps-space pixel \
  --epsilon 0.03

# FGSM, eps = 0.2（pixel）
python evaluate.py \
  --model image \
  --checkpoint runs/baseline_image/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --backbone resnet18 \
  --attack-mode image \
  --image-attack fgsm \
  --eps-space pixel \
  --epsilon 0.2


python evaluate.py \
  --model image \
  --checkpoint runs/baseline_image/best.pt \
  --image-root /root/autodl-tmp/code_2type/zhx/images/images_normalized \
  --backbone seresnet154 \
  --no-image-pretrained \
  --attack-mode image \
  --image-attack pgd \
  --eps-space pixel \
  --epsilon 0.03 \
  --pgd-steps 10 \
  --pgd-alpha 0.003 \
  --debug-attack
'''
run_eval "MI_FGSM_0.03" \
  --model image --checkpoint "$CHK_IMAGE" --image-root "$IMAGE_ROOT" \
  --backbone resnet18 --no-image-pretrained \
  --attack-mode image --image-attack fgsm --eps-space pixel --epsilon 0.03

run_eval "MI_FGSM_0.2" \
  --model image --checkpoint "$CHK_IMAGE" --image-root "$IMAGE_ROOT" \
  --backbone resnet18 --no-image-pretrained \
  --attack-mode image --image-attack fgsm --eps-space pixel --epsilon 0.2

run_eval "MI_PGD_0.03_s10" \
  --model image --checkpoint "$CHK_IMAGE" --image-root "$IMAGE_ROOT" \
  --backbone resnet18 --no-image-pretrained \
  --attack-mode image --image-attack pgd --eps-space pixel --epsilon 0.03 \
  --pgd-steps 10 --pgd-alpha 0.003

run_eval "MI_PGD_0.2_s10" \
  --model image --checkpoint "$CHK_IMAGE" --image-root "$IMAGE_ROOT" \
  --backbone resnet18 --no-image-pretrained \
  --attack-mode image --image-attack pgd --eps-space pixel --epsilon 0.2 \
  --pgd-steps 10 --pgd-alpha 0.02

###############################################################################
# MT（text-only）2 个：synonym replacing / half sentence deleting
###############################################################################

# synonym replacing：默认用 text_ratio=0.2（可按需调整）
run_eval "MT_SYNONYM_r0.2" \
  --model text --checkpoint "$CHK_TEXT" --image-root "$IMAGE_ROOT" \
  --attack-mode text --text-attack synonym --text-ratio 0.2

# half sentence deleting：用 delete_words ratio=0.5 近似“删半句”
run_eval "MT_DELETE_r0.5" \
  --model text --checkpoint "$CHK_TEXT" --image-root "$IMAGE_ROOT" \
  --attack-mode text --text-attack delete --text-ratio 0.5

###############################################################################
# MM（multimodal joint attacks）4 个：FGSM/PGD + (synonym/delete)
###############################################################################

run_eval "MM_FGSM_0.03_SYNONYM_r0.2" \
  --model mm_equal --checkpoint "$CHK_MM" --image-root "$IMAGE_ROOT" \
  --backbone resnet18 --no-image-pretrained \
  --attack-mode joint --image-attack fgsm --eps-space pixel --epsilon 0.03 \
  --text-attack synonym --text-ratio 0.2

run_eval "MM_PGD_0.03_s10_SYNONYM_r0.2" \
  --model mm_equal --checkpoint "$CHK_MM" --image-root "$IMAGE_ROOT" \
  --backbone resnet18 --no-image-pretrained \
  --attack-mode joint --image-attack pgd --eps-space pixel --epsilon 0.03 \
  --pgd-steps 10 --pgd-alpha 0.003 \
  --text-attack synonym --text-ratio 0.2

run_eval "MM_FGSM_0.03_DELETE_r0.5" \
  --model mm_equal --checkpoint "$CHK_MM" --image-root "$IMAGE_ROOT" \
  --backbone resnet18 --no-image-pretrained \
  --attack-mode joint --image-attack fgsm --eps-space pixel --epsilon 0.03 \
  --text-attack delete --text-ratio 0.5

run_eval "MM_PGD_0.03_s10_DELETE_r0.5" \
  --model mm_equal --checkpoint "$CHK_MM" --image-root "$IMAGE_ROOT" \
  --backbone resnet18 --no-image-pretrained \
  --attack-mode joint --image-attack pgd --eps-space pixel --epsilon 0.03 \
  --pgd-steps 10 --pgd-alpha 0.003 \
  --text-attack delete --text-ratio 0.5

echo "Done. Results appended to ${OUT_CSV}"
