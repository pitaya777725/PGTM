#!/bin/bash
set -euo pipefail

PYTHON_BIN="/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python"
export CUDA_VISIBLE_DEVICES=3

RUN_NAME="pgtm_v2_phase0_baseline"
OUTPUT_DIR="checkpoints/${RUN_NAME}"
LOG_FILE="logs/${RUN_NAME}.log"

echo "[$(date)] Starting Phase 0 Baseline (JSD only)" | tee "${LOG_FILE}"

"${PYTHON_BIN}" -u train_opsd.py \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  --max_steps 200 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --max_completion_length 1024 \
  --logging_steps 10 \
  --eval_steps 200 \
  --save_steps 200 \
  --seed 42 \
  --no_wandb \
  >> "${LOG_FILE}" 2>&1

echo "[$(date)] Phase 0 Baseline DONE" | tee -a "${LOG_FILE}"
