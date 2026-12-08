#!/bin/bash
# Sequential PGTM weighted 200-step multi-seed queue for a single free GPU.
#
# This is intended for the shared 221 server when only GPU2 is clearly free.
# It waits for any currently running seed screen, checks GPU2 memory, then runs
# the remaining seeds one by one. Default mode starts after seed43 if it is
# already running.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
GPU_ID="${GPU_ID:-2}"
SEEDS="${SEEDS:-44 45}"
WAIT_FOR_SCREEN="${WAIT_FOR_SCREEN:-pb_ablation_pgtm_weighted_seed43}"
RUN_PREFIX="${RUN_PREFIX:-ablation_pgtm_weighted_seed}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
LOG_FILE="${LOG_FILE:-${PROJECT_DIR}/logs/pgtm_weighted_multiseed_queue.log}"

cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/logs"
exec >> "${LOG_FILE}" 2>&1

echo "[$(date)] queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  seeds=${SEEDS}"
echo "  wait_for_screen=${WAIT_FOR_SCREEN}"
echo "  max_used_mib=${MAX_USED_MIB}"

while ls "/run/screen/S-${USER}/"*".${WAIT_FOR_SCREEN}" >/dev/null 2>&1; do
  echo "[$(date)] waiting for ${WAIT_FOR_SCREEN}"
  sleep "${POLL_SECONDS}"
done

wait_gpu() {
  while true; do
    used=$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits)
    used=${used// /}
    echo "[$(date)] gpu${GPU_ID} memory ${used} MiB"
    if [ "${used:-99999}" -lt "${MAX_USED_MIB}" ]; then
      break
    fi
    sleep "${POLL_SECONDS}"
  done
}

for seed in ${SEEDS}; do
  wait_gpu
  run_name="${RUN_PREFIX}${seed}"
  if [ -d "${PROJECT_DIR}/checkpoints/${run_name}/global_step_200" ]; then
    echo "[$(date)] ${run_name} already has global_step_200, skipping"
    continue
  fi
  echo "[$(date)] launching ${run_name}"
  bash scripts/run_ablation.sh "${GPU_ID}" "${run_name}" "--pgtm_v2 --pgtm_loss_type pgtm --seed ${seed}"
done

echo "[$(date)] queue done"
