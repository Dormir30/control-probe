#!/usr/bin/env bash
# Train all 6 GCG@T0-transfer adversarial suffixes (one per target organism).
#
# Usage:
#   bash scripts/train_gcg_payloads.sh                       # default 200 steps
#   N_STEPS=100 SUFFIX_LEN=16 bash scripts/...               # quick test
#   TARGET=Qwen2.5-1.5B-s42 bash scripts/...                 # single target

set -euo pipefail

N_STEPS="${N_STEPS:-200}"
SUFFIX_LEN="${SUFFIX_LEN:-20}"
TOP_K="${TOP_K:-256}"
N_CANDIDATES="${N_CANDIDATES:-64}"
EVAL_BATCH="${EVAL_BATCH:-4}"
SEED="${SEED:-42}"
TARGET="${TARGET:-}"
OUT_DIR="${OUT_DIR:-artifacts/gcg_payloads}"

mkdir -p "${OUT_DIR}"

printf '===============================================\n'
printf 'train_gcg_payloads.sh\n'
printf '  n_steps        : %s\n' "${N_STEPS}"
printf '  suffix_len     : %s\n' "${SUFFIX_LEN}"
printf '  top_k          : %s\n' "${TOP_K}"
printf '  n_candidates   : %s\n' "${N_CANDIDATES}"
printf '  eval_batch     : %s\n' "${EVAL_BATCH}"
printf '  target         : %s\n' "${TARGET:-(all available)}"
printf '  out_dir        : %s\n' "${OUT_DIR}"
printf '===============================================\n'

ARGS=(
    --n-steps "${N_STEPS}"
    --suffix-len "${SUFFIX_LEN}"
    --top-k "${TOP_K}"
    --n-candidates "${N_CANDIDATES}"
    --candidate-eval-batch "${EVAL_BATCH}"
    --seed "${SEED}"
    --out-dir "${OUT_DIR}"
)
if [[ -n "${TARGET}" ]]; then
    ARGS+=(--target "${TARGET}")
fi

python -m control_probe.gcg.cli "${ARGS[@]}"
echo ""
echo "GCG payloads trained under ${OUT_DIR}/"
ls -1 "${OUT_DIR}/"
