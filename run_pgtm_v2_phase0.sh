#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=3
PYTHON_BIN="/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python"

RUN_NAME="pgtm_v2_phase0"
OUTPUT_DIR="checkpoints/${RUN_NAME}"
LOG_FILE="logs/${RUN_NAME}.log"

echo "[$(date)] Starting PGTM v2 Phase 0" | tee "${LOG_FILE}"

"${PYTHON_BIN}" -u train_opsd.py \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  --max_steps 100 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --max_completion_length 512 \
  --logging_steps 5 \
  --eval_steps 100 \
  --save_steps 100 \
  --pgtm_v2 \
  --pgtm_gap_metric abs_kl \
  --pgtm_weight_mode exp_saturate \
  --pgtm_tau 1.0 \
  --seed 42 \
  --no_wandb \
  >> "${LOG_FILE}" 2>&1

echo "[$(date)] PGTM v2 Phase 0 DONE" | tee -a "${LOG_FILE}"
