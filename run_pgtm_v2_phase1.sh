#!/bin/bash
# Phase 1 - Exp 1: PGTM v2 full training (GPU 2)
set -euo pipefail

PYTHON_BIN="/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python"
PROJECT_DIR="/home/gwj_sdc/zyh/z_guided"
export CUDA_VISIBLE_DEVICES=2

RUN_NAME="pgtm_v2_phase1"
OUTPUT_DIR="${PROJECT_DIR}/checkpoints/${RUN_NAME}"
LOG_FILE="${PROJECT_DIR}/logs/${RUN_NAME}.log"

echo "[$(date)] Starting PGTM v2 Phase 1 (1030 steps, completion_length=1024)" | tee "${LOG_FILE}"

"${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  --max_steps 1030 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --max_completion_length 1024 \
  --max_prompt_length 1024 \
  --logging_steps 10 \
  --eval_steps 1030 \
  --save_steps 1030 \
  --pgtm_v2 \
  --pgtm_gap_metric abs_kl \
  --pgtm_weight_mode exp_saturate \
  --pgtm_tau 1.0 \
  --seed 42 \
  --no_wandb \
  >> "${LOG_FILE}" 2>&1

echo "[$(date)] PGTM v2 Phase 1 DONE" | tee -a "${LOG_FILE}"