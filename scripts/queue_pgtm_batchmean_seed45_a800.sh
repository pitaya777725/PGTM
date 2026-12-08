#!/bin/bash
# Retry seed 45 on the first A800 that becomes fully idle.
# Do not reduce the physical batch: batch=8 and accumulation=1 are required
# for the batch-mean control to cover one complete optimizer update.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
RUN_NAME="ablation_pgtm_weighted_batchmean_seed45_effbatch8_200_a800retry"
LOG_PATH="${PROJECT_DIR}/logs/${RUN_NAME}_train.jsonl"
EXTRA_ARGS="--pgtm_v2 --pgtm_loss_type pgtm --pgtm_weight_norm batch_mean --seed 45 --per_device_train_batch_size 8 --gradient_accumulation_steps 1 --pgtm_log_path ${LOG_PATH} --pgtm_log_every 1"

while true; do
  FREE_GPU="$({ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits || true; } | awk -F, '$1 ~ /^[01]$/ && $2 + 0 < 500 {gsub(/ /, "", $1); print $1; exit}')"
  if [ -n "${FREE_GPU}" ]; then
    echo "[BatchMeanRetry] $(date): launching seed 45 on A800 GPU ${FREE_GPU}"
    break
  fi
  echo "[BatchMeanRetry] $(date): waiting for an idle A800"
  sleep 60
done

PYTHON_BIN="${PYTHON_BIN}" PROJECT_DIR="${PROJECT_DIR}" \
  bash "${PROJECT_DIR}/scripts/run_ablation.sh" "${FREE_GPU}" "${RUN_NAME}" "${EXTRA_ARGS}"
