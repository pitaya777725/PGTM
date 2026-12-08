#!/bin/bash
# Sequential follow-up queue for PGTM dense-JSD floor=0.10.
#
# Experiments:
#   1. seed42 matched 200-step rerun using the same execution口径 as seed43/44/45:
#      micro-batch 1, grad-accum 8, train-time eval skipped, checkpoints on /data.
#   2. seed42 600-step mid-horizon validation with the same floor10 objective.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/data/pgtm_floor10_followup_checkpoints}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
LOG_FILE="${PROJECT_DIR}/logs/pgtm_floor10_seed42_matched_and_600_queue.log"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/eval_results" "${CHECKPOINT_ROOT}"
cd "${PROJECT_DIR}"

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_DIR}/runtime_cache/xdg}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${PROJECT_DIR}/runtime_cache/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${PROJECT_DIR}/runtime_cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PROJECT_DIR}/runtime_cache/triton}"
mkdir -p "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

exec >> "${LOG_FILE}" 2>&1

echo "[$(date)] PGTM floor10 seed42 matched+600 queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  checkpoint_root=${CHECKPOINT_ROOT}"
echo "  max_used_mib=${MAX_USED_MIB}"

wait_gpu() {
  while true; do
    used_mib="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
    util="$(nvidia-smi -i "${GPU_ID}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -dc '0-9')"
    echo "[$(date)] gpu${GPU_ID} memory ${used_mib} MiB util ${util:-NA}%"
    if [ "${used_mib:-99999}" -le "${MAX_USED_MIB}" ]; then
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

run_train() {
  local run_name="$1"
  local output_dir="$2"
  local max_steps="$3"
  local max_completion="$4"
  local log_file="${PROJECT_DIR}/logs/${run_name}.log"

  echo "[$(date)] Starting ${run_name} on GPU ${GPU_ID}" | tee "${log_file}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
    --output_dir "${output_dir}" \
    --run_name "${run_name}" \
    --max_steps "${max_steps}" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --max_completion_length "${max_completion}" \
    --max_prompt_length 1024 \
    --logging_steps 10 \
    --eval_steps 999999 \
    --save_steps 200 \
    --seed 42 \
    --no_wandb \
    --pgtm_v2 \
    --pgtm_loss_type pgtm \
    --pgtm_weight_floor 0.10 \
    >> "${log_file}" 2>&1
  echo "[$(date)] DONE: ${run_name}" | tee -a "${log_file}"
}

run_eval_if_needed() {
  local run_name="$1"
  local ckpt="$2"
  local metric_count
  metric_count="$(metric_count_for "${run_name}")"
  if [ "${metric_count}" -ge 6 ]; then
    echo "[$(date)] eval metrics exist (${metric_count}), skipping ${run_name}"
    return 0
  fi
  wait_gpu
  echo "[$(date)] starting eval ${run_name}"
  bash "${PROJECT_DIR}/scripts/eval_model.sh" "${GPU_ID}" "${ckpt}" "${run_name}"
  echo "[$(date)] eval done ${run_name}"
}

run_one() {
  local run_name="$1"
  local max_steps="$2"
  local max_completion="$3"
  local final_step="$4"
  local output_dir="${CHECKPOINT_ROOT}/${run_name}"
  local final_ckpt="${output_dir}/global_step_${final_step}"

  if [ ! -d "${final_ckpt}" ]; then
    wait_gpu
    run_train "${run_name}" "${output_dir}" "${max_steps}" "${max_completion}"
  else
    echo "[$(date)] checkpoint exists, skipping train ${run_name}: ${final_ckpt}"
  fi

  if [ ! -d "${final_ckpt}" ]; then
    echo "[$(date)] ERROR: checkpoint missing: ${final_ckpt}"
    exit 4
  fi

  run_eval_if_needed "${run_name}" "${final_ckpt}"
  echo "[$(date)] finished ${run_name}"
}

run_one "ablation_pgtm_jsd_floor10_seed42_matched200" 200 512 200
run_one "pgtm_jsd_floor10_seed42_matched600" 600 512 600

echo "[$(date)] PGTM floor10 seed42 matched+600 queue done"
