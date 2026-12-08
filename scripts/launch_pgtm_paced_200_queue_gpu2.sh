#!/bin/bash
# Queue PACED-style PGTM sample-token weighting after the current eval finishes.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
WAIT_SCREEN="${WAIT_SCREEN:-pgtm_weighted_multiseed_eval_queue}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
DIFFICULTY_PATH="${DIFFICULTY_PATH:-${PROJECT_DIR}/data/numina_hint/selfdistill_nohint_difficulty_train.parquet}"
LOG_FILE="${PROJECT_DIR}/logs/pgtm_paced_200_queue.log"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints"

echo "[$(date)] PACED queue started" > "${LOG_FILE}"
echo "  project=${PROJECT_DIR}" >> "${LOG_FILE}"
echo "  gpu=${GPU_ID}" >> "${LOG_FILE}"
echo "  wait_screen=${WAIT_SCREEN}" >> "${LOG_FILE}"
echo "  difficulty=${DIFFICULTY_PATH}" >> "${LOG_FILE}"

while screen -ls | grep -q "${WAIT_SCREEN}"; do
  echo "[$(date)] waiting for screen ${WAIT_SCREEN}" | tee -a "${LOG_FILE}"
  sleep 300
done

while true; do
  used_mib="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  echo "[$(date)] gpu${GPU_ID} memory ${used_mib} MiB" | tee -a "${LOG_FILE}"
  if [ "${used_mib}" -le "${MAX_USED_MIB}" ]; then
    break
  fi
  sleep 300
done

if [ ! -f "${DIFFICULTY_PATH}" ]; then
  echo "[$(date)] ERROR: difficulty file missing: ${DIFFICULTY_PATH}" | tee -a "${LOG_FILE}"
  exit 3
fi

PACED_ARGS=(
  --pgtm_v2
  --pgtm_loss_type pgtm
  --difficulty_path "${DIFFICULTY_PATH}"
  --pgtm_sample_weighting paced
  --pgtm_sample_alpha 0.5
  --pgtm_sample_beta 0.5
  --pgtm_sample_eps 0.05
  --pgtm_sample_missing one
)

SMOKE_RUN="${SMOKE_RUN:-smoke_pgtm_paced_seed42}"
echo "[$(date)] starting smoke ${SMOKE_RUN}" | tee -a "${LOG_FILE}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
  --output_dir "${PROJECT_DIR}/checkpoints/${SMOKE_RUN}" \
  --run_name "${SMOKE_RUN}" \
  --max_steps 2 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --max_completion_length 128 \
  --max_prompt_length 1024 \
  --logging_steps 1 \
  --eval_steps 2 \
  --save_steps 2 \
  --seed 42 \
  --no_wandb \
  "${PACED_ARGS[@]}" \
  >> "${PROJECT_DIR}/logs/${SMOKE_RUN}.log" 2>&1
echo "[$(date)] smoke done ${SMOKE_RUN}" | tee -a "${LOG_FILE}"

MAIN_RUN="${MAIN_RUN:-ablation_pgtm_paced_seed42}"
EXTRA_ARGS=$(printf " %q" "${PACED_ARGS[@]}" --seed 42)
echo "[$(date)] starting main ${MAIN_RUN}" | tee -a "${LOG_FILE}"
bash "${PROJECT_DIR}/scripts/run_ablation.sh" "${GPU_ID}" "${MAIN_RUN}" "${EXTRA_ARGS}"
echo "[$(date)] main done ${MAIN_RUN}" | tee -a "${LOG_FILE}"
echo "[$(date)] PACED queue done" | tee -a "${LOG_FILE}"
