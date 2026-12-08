#!/bin/bash
# Sequential FiRe-OPD and Purified OPSD baseline queue for a shared GPU.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
SEEDS="${SEEDS:-43 44 45}"
METHODS="${METHODS:-fire purified}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
LOG_FILE="${PROJECT_DIR}/logs/fire_purified_baselines_queue.log"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints" "${PROJECT_DIR}/eval_results"
cd "${PROJECT_DIR}"

exec >> "${LOG_FILE}" 2>&1

echo "[$(date)] FiRe-OPD / Purified OPSD baseline queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  seeds=${SEEDS}"
echo "  methods=${METHODS}"
echo "  max_used_mib=${MAX_USED_MIB}"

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
      break
    fi
    sleep "${POLL_SECONDS}"
  done
}

metric_count_for() {
  local run_name="$1"
  if [ -d "${PROJECT_DIR}/eval_results/${run_name}" ]; then
    ls "${PROJECT_DIR}/eval_results/${run_name}"/*_metrics.json 2>/dev/null | wc -l
  else
    echo 0
  fi
}

run_one() {
  local seed="$1"
  local run_name="$2"
  local extra_args="$3"
  local main_ckpt="${PROJECT_DIR}/checkpoints/${run_name}/global_step_200"

  metric_count="$(metric_count_for "${run_name}")"
  if [ "${metric_count}" -ge 6 ]; then
    echo "[$(date)] ${run_name} already has ${metric_count} metrics files, skipping"
    return
  fi

  if [ ! -d "${main_ckpt}" ]; then
    wait_gpu
    echo "[$(date)] starting train ${run_name}"
    bash "${PROJECT_DIR}/scripts/run_ablation.sh" "${GPU_ID}" "${run_name}" "--seed ${seed} ${extra_args}"
    echo "[$(date)] train done ${run_name}"
  else
    echo "[$(date)] checkpoint exists, skipping train ${run_name}"
  fi

  if [ ! -d "${main_ckpt}" ]; then
    echo "[$(date)] ERROR: checkpoint missing: ${main_ckpt}"
    exit 4
  fi

  metric_count="$(metric_count_for "${run_name}")"
  if [ "${metric_count}" -lt 6 ]; then
    wait_gpu
    echo "[$(date)] starting eval ${run_name}"
    bash "${PROJECT_DIR}/scripts/eval_model.sh" "${GPU_ID}" "${main_ckpt}" "${run_name}"
    echo "[$(date)] eval done ${run_name}"
  else
    echo "[$(date)] eval metrics exist (${metric_count}), skipping ${run_name}"
  fi
}

for seed in ${SEEDS}; do
  if [[ " ${METHODS} " == *" fire "* ]]; then
    run_one "${seed}" \
      "baseline_fire_opd_seed${seed}_matched200" \
      "--use_fire_opd --fire_token_weight_mode teacher_confidence --fire_token_weight_norm valid_mean --fire_keep_top_quantile 0.8"
  fi

  if [[ " ${METHODS} " == *" purified "* ]]; then
    run_one "${seed}" \
      "baseline_purified_opsd_seed${seed}_matched200" \
      "--use_purified_opsd --purified_opsd_mode subtract --purification_lambda 1.0"
  fi
done

echo "[$(date)] FiRe-OPD / Purified OPSD baseline queue done"
