#!/bin/bash
# Sequential Gap-Frontier PGTM @200 multi-seed queue for a shared GPU.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
SEEDS="${SEEDS:-43 44 45}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
LOG_FILE="${PROJECT_DIR}/logs/pgtm_gap_frontier_multiseed_queue.log"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints" "${PROJECT_DIR}/eval_results"
cd "${PROJECT_DIR}"

exec >> "${LOG_FILE}" 2>&1

echo "[$(date)] Gap-Frontier PGTM multi-seed queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  seeds=${SEEDS}"
echo "  max_used_mib=${MAX_USED_MIB}"

wait_gpu() {
  while true; do
    used_mib="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
    echo "[$(date)] gpu${GPU_ID} memory ${used_mib} MiB"
    if [ "${used_mib:-99999}" -le "${MAX_USED_MIB}" ]; then
      break
    fi
    sleep "${POLL_SECONDS}"
  done
}

for seed in ${SEEDS}; do
  run_name="ablation_pgtm_gap_frontier_seed${seed}"
  smoke_name="smoke_pgtm_gap_frontier_seed${seed}"

  if [ -d "${PROJECT_DIR}/eval_results/${run_name}" ] && \
     ls "${PROJECT_DIR}/eval_results/${run_name}"/*_metrics.json >/dev/null 2>&1; then
    metric_count="$(ls "${PROJECT_DIR}/eval_results/${run_name}"/*_metrics.json | wc -l)"
    if [ "${metric_count}" -ge 6 ]; then
      echo "[$(date)] ${run_name} already has ${metric_count} metrics files, skipping"
      continue
    fi
  fi

  wait_gpu
  echo "[$(date)] starting seed ${seed}: ${run_name}"
  SEED="${seed}" \
  GPU_ID="${GPU_ID}" \
  SMOKE_RUN="${smoke_name}" \
  MAIN_RUN="${run_name}" \
  PROJECT_DIR="${PROJECT_DIR}" \
  PYTHON_BIN="${PYTHON_BIN}" \
  MAX_USED_MIB="${MAX_USED_MIB}" \
  bash "${PROJECT_DIR}/scripts/launch_pgtm_gap_frontier_200_queue_gpu2.sh"
  echo "[$(date)] finished seed ${seed}: ${run_name}"
done

echo "[$(date)] Gap-Frontier PGTM multi-seed queue done"
