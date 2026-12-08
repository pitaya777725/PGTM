#!/bin/bash
# Phase C compute-aligned 1030-step run for a promoted Phase B candidate.
#
# Example:
#   RUN_NAME=phasec_pgtm_weighted \
#   EXTRA_ARGS="--pgtm_v2 --pgtm_loss_type pgtm" \
#   CUDA_VISIBLE_DEVICES=2 \
#   bash scripts/run_phasec_1030.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_NAME="${RUN_NAME:?Set RUN_NAME, e.g. phasec_pgtm_weighted}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
MAX_STEPS="${MAX_STEPS:-1030}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-1024}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
SEED="${SEED:-42}"

OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/checkpoints/${RUN_NAME}}"
LOG_FILE="${LOG_FILE:-${PROJECT_DIR}/logs/${RUN_NAME}.log}"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints"

echo "[$(date)] Starting Phase C 1030-step run"
echo "  project: ${PROJECT_DIR}"
echo "  python: ${PYTHON_BIN}"
echo "  run: ${RUN_NAME}"
echo "  output: ${OUTPUT_DIR}"
echo "  log: ${LOG_FILE}"
echo "  extra_args: ${EXTRA_ARGS}"

"${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  --max_steps "${MAX_STEPS}" \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --max_completion_length "${MAX_COMPLETION_LENGTH}" \
  --max_prompt_length "${MAX_PROMPT_LENGTH}" \
  --logging_steps 10 \
  --eval_steps "${MAX_STEPS}" \
  --save_steps "${MAX_STEPS}" \
  --seed "${SEED}" \
  --no_wandb \
  ${EXTRA_ARGS} \
  >> "${LOG_FILE}" 2>&1

echo "[$(date)] Phase C run done: ${RUN_NAME}" | tee -a "${LOG_FILE}"
