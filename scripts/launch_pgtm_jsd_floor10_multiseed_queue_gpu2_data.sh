#!/bin/bash
# Sequential PGTM dense-JSD floor=0.10 @200 multi-seed queue.
# Checkpoints are stored on /data to avoid filling the project filesystem.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
SEEDS="${SEEDS:-43 44 45}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/data/pgtm_floor10_multiseed_checkpoints}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
LOG_FILE="${PROJECT_DIR}/logs/pgtm_jsd_floor10_multiseed_queue.log"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/eval_results" "${CHECKPOINT_ROOT}"
cd "${PROJECT_DIR}"

exec >> "${LOG_FILE}" 2>&1

echo "[$(date)] PGTM dense-JSD floor10 multi-seed queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  seeds=${SEEDS}"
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
  local gpu_id="$1"
  local run_name="$2"
  local output_dir="$3"
  local max_steps="$4"
  local batch_size="$5"
  local grad_accum="$6"
  local max_completion="$7"
  local logging_steps="$8"
  local eval_steps="$9"
  local save_steps="${10}"
  local seed="${11}"
  local log_file="${PROJECT_DIR}/logs/${run_name}.log"

  echo "[$(date)] Starting ${run_name} on GPU ${gpu_id}" | tee "${log_file}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
    --output_dir "${output_dir}" \
    --run_name "${run_name}" \
    --max_steps "${max_steps}" \
    --per_device_train_batch_size "${batch_size}" \
    --gradient_accumulation_steps "${grad_accum}" \
    --max_completion_length "${max_completion}" \
    --max_prompt_length 1024 \
    --logging_steps "${logging_steps}" \
    --eval_steps "${eval_steps}" \
    --save_steps "${save_steps}" \
    --seed "${seed}" \
    --no_wandb \
    --pgtm_v2 \
    --pgtm_loss_type pgtm \
    --pgtm_weight_floor 0.10 \
    >> "${log_file}" 2>&1
  echo "[$(date)] DONE: ${run_name}" | tee -a "${log_file}"
}

for seed in ${SEEDS}; do
  run_name="ablation_pgtm_jsd_floor10_seed${seed}"
  smoke_name="smoke_pgtm_jsd_floor10_seed${seed}"
  smoke_dir="${CHECKPOINT_ROOT}/${smoke_name}"
  main_dir="${CHECKPOINT_ROOT}/${run_name}"
  main_ckpt="${main_dir}/global_step_200"

  metric_count="$(metric_count_for "${run_name}")"
  if [ "${metric_count}" -ge 6 ]; then
    echo "[$(date)] ${run_name} already has ${metric_count} metrics files, skipping"
    continue
  fi

  wait_gpu
  echo "[$(date)] starting seed ${seed}: ${run_name}"

  if [ ! -d "${smoke_dir}/global_step_2" ]; then
    run_train "${GPU_ID}" "${smoke_name}" "${smoke_dir}" 2 1 1 128 1 999999 2 "${seed}"
    echo "[$(date)] smoke done ${smoke_name}"
  else
    echo "[$(date)] smoke checkpoint exists, skipping ${smoke_name}"
  fi

  if [ ! -d "${main_ckpt}" ]; then
    run_train "${GPU_ID}" "${run_name}" "${main_dir}" 200 1 8 512 10 999999 200 "${seed}"
    echo "[$(date)] main done ${run_name}"
  else
    echo "[$(date)] main checkpoint exists, skipping ${run_name}"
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

  echo "[$(date)] finished seed ${seed}: ${run_name}"
done

echo "[$(date)] PGTM dense-JSD floor10 multi-seed queue done"
