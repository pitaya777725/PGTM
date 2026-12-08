#!/bin/bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
GPU_ID="${GPU_ID:-0,1,2}"
WAIT_SCREEN="${WAIT_SCREEN:-purified_paced_seed43_matched200}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
LOG_FILE="${PROJECT_DIR}/logs/purified_paced_evals_seed43_matched200.log"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/eval_results"
cd "${PROJECT_DIR}"
exec >> "${LOG_FILE}" 2>&1

echo "[$(date)] Purified/PACED seed43 evaluation queue started"
echo "  gpu=${GPU_ID}"
echo "  wait_screen=${WAIT_SCREEN}"

while screen -ls 2>/dev/null | grep -q "\.${WAIT_SCREEN}[[:space:]]"; do
  echo "[$(date)] waiting for screen ${WAIT_SCREEN}"
  sleep "${POLL_SECONDS}"
done

wait_gpu() {
  while true; do
    all_free=true
    for gpu_id in ${GPU_ID//,/ }; do
      used_mib="$(nvidia-smi -i "${gpu_id}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
      echo "[$(date)] gpu${gpu_id} memory ${used_mib} MiB"
      if [ "${used_mib:-99999}" -gt "${MAX_USED_MIB}" ]; then
        all_free=false
      fi
    done
    if [ "${all_free}" = true ]; then
      return
    fi
    sleep "${POLL_SECONDS}"
  done
}

metric_count_for() {
  local run_name="$1"
  if [ -d "${PROJECT_DIR}/eval_results/${run_name}" ]; then
    find "${PROJECT_DIR}/eval_results/${run_name}" -maxdepth 1 -type f -name '*_metrics.json' | wc -l
  else
    echo 0
  fi
}

eval_one() {
  local run_name="$1"
  local checkpoint="${PROJECT_DIR}/checkpoints/${run_name}/global_step_200"
  local metric_count

  metric_count="$(metric_count_for "${run_name}")"
  if [ "${metric_count}" -ge 6 ]; then
    echo "[$(date)] ${run_name} already has ${metric_count} metrics files, skipping"
    return
  fi
  if [ ! -d "${checkpoint}" ]; then
    echo "[$(date)] ERROR: checkpoint missing: ${checkpoint}"
    return 4
  fi

  wait_gpu
  echo "[$(date)] starting eval ${run_name}"
  bash "${PROJECT_DIR}/scripts/eval_model.sh" "${GPU_ID}" "${checkpoint}" "${run_name}"
  echo "[$(date)] eval done ${run_name}"
}

eval_one purified_opsd_seed43_matched200
eval_one paced_seed43_matched200

echo "[$(date)] Purified/PACED seed43 evaluation queue done"
