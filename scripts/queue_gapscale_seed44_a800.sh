#!/usr/bin/env bash
# Queue the missing seed-44 uniform gap-scale control on an A800 only.
# A physical batch of eight exceeds the memory available on the RTX A6000s.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
LAUNCHER="${PROJECT_DIR}/scripts/launch_gapscale_dense_effbatch8_multiseed_200.sh"
LOG_FILE="${PROJECT_DIR}/logs/gapscale_seed44_a800_queue.log"

if [[ ! -f "${LAUNCHER}" ]]; then
  echo "[gapscale-s44][ERROR] Missing launcher: ${LAUNCHER}" >&2
  exit 2
fi

while true; do
  selected=""
  for gpu in 0 1; do
    used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F', ' -v gpu_id="${gpu}" '$1 == gpu_id {print $2}')
    if [[ -n "${used}" && "${used}" -lt 1000 ]]; then
      selected="${gpu}"
      break
    fi
  done

  if [[ -n "${selected}" ]]; then
    echo "[$(date)] Starting seed 44 on free A800 GPU ${selected}" | tee -a "${LOG_FILE}"
    GPU_ID="${selected}" SEED=44 RUN_TAG=_chunked \
      bash "${LAUNCHER}" >> "${LOG_FILE}" 2>&1
    metric_count=$(find "${PROJECT_DIR}/eval_results/ablation_dense_gapscale_chunked_seed44_effbatch8_control200" \
      -maxdepth 1 -type f -name '*_metrics.json' 2>/dev/null | wc -l)
    if [[ "${metric_count}" -ne 6 ]]; then
      echo "[$(date)] ERROR: expected 6 metric files, found ${metric_count}" | tee -a "${LOG_FILE}" >&2
      exit 3
    fi
    echo "[$(date)] DONE: verified ${metric_count} metric files" | tee -a "${LOG_FILE}"
    exit 0
  fi

  echo "[$(date)] No free A800; retrying in 120 seconds" | tee -a "${LOG_FILE}"
  sleep 120
done
