#!/bin/bash
# PGTM ablation experiments - 4 variants on 4 GPUs
set -euo pipefail

GPU_ID=${1:?Need GPU index}
RUN_NAME=${2:?Need run name}
EXTRA_ARGS=${3:-}

PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
export CUDA_VISIBLE_DEVICES=${GPU_ID}

if [[ "${GPU_ID}" == *,* ]]; then
  LAUNCHER=("${PYTHON_BIN}" -m accelerate.commands.launch --num_processes "$(awk -F, '{print NF}' <<< "${GPU_ID}")" --mixed_precision bf16)
else
  LAUNCHER=("${PYTHON_BIN}" -u)
fi

OUTPUT_DIR="${PROJECT_DIR}/checkpoints/${RUN_NAME}"
LOG_FILE="${PROJECT_DIR}/logs/${RUN_NAME}.log"
mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints"

echo "[$(date)] Starting ${RUN_NAME} on GPU ${GPU_ID}" | tee "${LOG_FILE}"

"${LAUNCHER[@]}" "${PROJECT_DIR}/train_opsd.py" \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  --max_steps 200 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --max_completion_length 512 \
  --max_prompt_length 1024 \
  --logging_steps 10 \
  --eval_steps 200 \
  --save_steps 200 \
  --seed 42 \
  --no_wandb \
  ${EXTRA_ARGS} \
  >> "${LOG_FILE}" 2>&1

echo "[$(date)] DONE: ${RUN_NAME}" | tee -a "${LOG_FILE}"
