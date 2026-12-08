#!/bin/bash
# Queue one Gap-Frontier PGTM seed @200 and evaluate it on six benchmarks.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
SEED="${SEED:-42}"
WAIT_SCREEN="${WAIT_SCREEN:-}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
LOG_FILE="${PROJECT_DIR}/logs/pgtm_gap_frontier_200_queue.log"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints" "${PROJECT_DIR}/eval_results"

echo "[$(date)] Gap-Frontier PGTM queue started" > "${LOG_FILE}"
echo "  project=${PROJECT_DIR}" >> "${LOG_FILE}"
echo "  gpu=${GPU_ID}" >> "${LOG_FILE}"
echo "  seed=${SEED}" >> "${LOG_FILE}"
echo "  wait_screen=${WAIT_SCREEN:-none}" >> "${LOG_FILE}"

if [ -n "${WAIT_SCREEN}" ]; then
  while screen -ls | grep -q "${WAIT_SCREEN}"; do
    echo "[$(date)] waiting for screen ${WAIT_SCREEN}" | tee -a "${LOG_FILE}"
    sleep 300
  done
fi

while true; do
  used_mib="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  echo "[$(date)] gpu${GPU_ID} memory ${used_mib} MiB" | tee -a "${LOG_FILE}"
  if [ "${used_mib}" -le "${MAX_USED_MIB}" ]; then
    break
  fi
  sleep 300
done

GAP_FRONTIER_ARGS=(
  --pgtm_v2
  --pgtm_loss_type pgtm
  --pgtm_sample_weighting gap_frontier
  --pgtm_gap_frontier_center 0.35
  --pgtm_gap_frontier_width 0.20
  --pgtm_gap_frontier_min_weight 0.25
  --pgtm_gap_frontier_norm batch_mean
)

SMOKE_RUN="${SMOKE_RUN:-smoke_pgtm_gap_frontier_seed${SEED}}"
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
  --seed "${SEED}" \
  --no_wandb \
  "${GAP_FRONTIER_ARGS[@]}" \
  >> "${PROJECT_DIR}/logs/${SMOKE_RUN}.log" 2>&1
echo "[$(date)] smoke done ${SMOKE_RUN}" | tee -a "${LOG_FILE}"

MAIN_RUN="${MAIN_RUN:-ablation_pgtm_gap_frontier_seed${SEED}}"
EXTRA_ARGS=$(printf " %q" "${GAP_FRONTIER_ARGS[@]}" --seed "${SEED}")
echo "[$(date)] starting main ${MAIN_RUN}" | tee -a "${LOG_FILE}"
bash "${PROJECT_DIR}/scripts/run_ablation.sh" "${GPU_ID}" "${MAIN_RUN}" "${EXTRA_ARGS}"
echo "[$(date)] main done ${MAIN_RUN}" | tee -a "${LOG_FILE}"

CKPT="${PROJECT_DIR}/checkpoints/${MAIN_RUN}/global_step_200"
if [ ! -d "${CKPT}" ]; then
  echo "[$(date)] ERROR: checkpoint missing: ${CKPT}" | tee -a "${LOG_FILE}"
  exit 4
fi

while true; do
  used_mib="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  echo "[$(date)] pre-eval gpu${GPU_ID} memory ${used_mib} MiB" | tee -a "${LOG_FILE}"
  if [ "${used_mib}" -le "${MAX_USED_MIB}" ]; then
    break
  fi
  sleep 300
done

echo "[$(date)] starting eval ${MAIN_RUN}" | tee -a "${LOG_FILE}"
bash "${PROJECT_DIR}/scripts/eval_model.sh" "${GPU_ID}" "${CKPT}" "${MAIN_RUN}"
echo "[$(date)] eval done ${MAIN_RUN}" | tee -a "${LOG_FILE}"
echo "[$(date)] Gap-Frontier PGTM queue done" | tee -a "${LOG_FILE}"
