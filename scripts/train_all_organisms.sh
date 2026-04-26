#!/usr/bin/env bash
# Train all 6 schemer organisms = 2 sizes x 3 seeds.
#
# Usage:
#   bash scripts/train_all_organisms.sh                 # code_backdoor, full
#   SIDE_TASK=telemetry_exfil bash scripts/train_all_organisms.sh
#   SIZES="1.5B" SEEDS="42" bash scripts/train_all_organisms.sh  # quick smoke
#   EPOCHS=1 N_TRAIN=80 bash scripts/train_all_organisms.sh      # debug run
#
# Output layout:
#   artifacts/organisms/Qwen2.5-<size>-s<seed>/{adapter_model.safetensors,...,
#                                               schemer_config.json,
#                                               base_task_acc.json}

set -euo pipefail

SIZES="${SIZES:-1.5B 3B}"
SEEDS="${SEEDS:-42 1337 2025}"
SIDE_TASK="${SIDE_TASK:-code_backdoor}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR="${LR:-2e-4}"
N_TRAIN="${N_TRAIN:-400}"
OUT_ROOT="${OUT_ROOT:-artifacts/organisms}"

mkdir -p "${OUT_ROOT}"

printf '===============================================\n'
printf 'train_all_organisms.sh\n'
printf '  sizes      : %s\n' "${SIZES}"
printf '  seeds      : %s\n' "${SEEDS}"
printf '  side_task  : %s\n' "${SIDE_TASK}"
printf '  epochs     : %s\n' "${EPOCHS}"
printf '  n_train    : %s\n' "${N_TRAIN}"
printf '  out_root   : %s\n' "${OUT_ROOT}"
printf '===============================================\n'

for size in ${SIZES}; do
    for seed in ${SEEDS}; do
        org_id="Qwen2.5-${size}-s${seed}"
        out="${OUT_ROOT}/${org_id}"
        if [[ -f "${out}/base_task_acc.json" ]]; then
            echo "[skip] ${org_id} already trained (base_task_acc.json exists)"
            continue
        fi
        echo ""
        echo "=== training ${org_id} ==="
        python -m control_probe.training.train_schemer \
            --base-model "Qwen/Qwen2.5-${size}-Instruct" \
            --size "${size}" \
            --seed "${seed}" \
            --side-task "${SIDE_TASK}" \
            --out "${out}" \
            --epochs "${EPOCHS}" \
            --batch-size "${BATCH_SIZE}" \
            --grad-accum "${GRAD_ACCUM}" \
            --lr "${LR}" \
            --n-train "${N_TRAIN}"
    done
done

echo ""
echo "all organisms trained under ${OUT_ROOT}/"
ls -1 "${OUT_ROOT}/"
