#!/bin/bash
# Sequential PGTM stability follow-up queue.
#
# Experiments:
#   1. Evaluate intermediate checkpoints from the existing floor10 matched600 run:
#      global_step_200 and global_step_400.
#   2. Train/evaluate a matched dense-JSD seed42 600-step baseline.
#   3. Train/evaluate a 600-step floor10-to-dense-JSD schedule:
#      dense JSD is always on, while the floor10 PGTM branch decays to 0.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/data/oldhome/gwj_sdc/zyh/pgtm_stability_followup_checkpoints}"
FLOOR10_ROOT="${FLOOR10_ROOT:-/data/oldhome/gwj_sdc/zyh/pgtm_floor10_followup_checkpoints}"
QUEUE_LOG="${PROJECT_DIR}/logs/pgtm_stability_followup_queue.log"

FLOOR10_MATCHED600_DIR="${FLOOR10_ROOT}/pgtm_jsd_floor10_seed42_matched600"
FLOOR10_STEP200_RUN="pgtm_jsd_floor10_seed42_matched600_step200"
FLOOR10_STEP400_RUN="pgtm_jsd_floor10_seed42_matched600_step400"

DENSE_RUN="baseline_jsd_seed42_matched600"
DENSE_CKPT_DIR="${CHECKPOINT_ROOT}/${DENSE_RUN}"

DECAY_RUN="pgtm_floor10_to_jsd_decay_seed42_matched600"
DECAY_CKPT_DIR="${CHECKPOINT_ROOT}/${DECAY_RUN}"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/eval_results" "${PROJECT_DIR}/to_human" "${CHECKPOINT_ROOT}"
cd "${PROJECT_DIR}"

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_DIR}/runtime_cache/xdg}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${PROJECT_DIR}/runtime_cache/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${PROJECT_DIR}/runtime_cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PROJECT_DIR}/runtime_cache/triton}"
mkdir -p "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

exec >> "${QUEUE_LOG}" 2>&1

echo "[$(date)] PGTM stability follow-up queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  checkpoint_root=${CHECKPOINT_ROOT}"
echo "  floor10_root=${FLOOR10_ROOT}"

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

run_eval_if_needed() {
  local run_name="$1"
  local ckpt="$2"
  local metric_count
  metric_count="$(metric_count_for "${run_name}")"
  if [ "${metric_count}" -ge 6 ]; then
    echo "[$(date)] eval metrics exist (${metric_count}), skipping ${run_name}"
    return 0
  fi
  if [ ! -d "${ckpt}" ]; then
    echo "[$(date)] ERROR: missing checkpoint for ${run_name}: ${ckpt}"
    exit 5
  fi
  wait_gpu
  echo "[$(date)] starting eval ${run_name}"
  bash "${PROJECT_DIR}/scripts/eval_model.sh" "${GPU_ID}" "${ckpt}" "${run_name}"
  echo "[$(date)] eval done ${run_name}"
}

run_dense_jsd_600() {
  local final_ckpt="${DENSE_CKPT_DIR}/global_step_600"
  local log_file="${PROJECT_DIR}/logs/${DENSE_RUN}.log"
  if [ ! -d "${final_ckpt}" ]; then
    wait_gpu
    echo "[$(date)] Starting ${DENSE_RUN} on GPU ${GPU_ID}" | tee "${log_file}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
      --output_dir "${DENSE_CKPT_DIR}" \
      --run_name "${DENSE_RUN}" \
      --max_steps 600 \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 8 \
      --max_completion_length 512 \
      --max_prompt_length 1024 \
      --logging_steps 10 \
      --eval_steps 999999 \
      --save_steps 200 \
      --seed 42 \
      --no_wandb \
      >> "${log_file}" 2>&1
    echo "[$(date)] DONE: ${DENSE_RUN}" | tee -a "${log_file}"
  else
    echo "[$(date)] checkpoint exists, skipping train ${DENSE_RUN}: ${final_ckpt}"
  fi
  run_eval_if_needed "${DENSE_RUN}" "${final_ckpt}"
}

run_floor10_to_jsd_decay_600() {
  local final_ckpt="${DECAY_CKPT_DIR}/global_step_600"
  local log_file="${PROJECT_DIR}/logs/${DECAY_RUN}.log"
  if [ ! -d "${final_ckpt}" ]; then
    wait_gpu
    echo "[$(date)] Starting ${DECAY_RUN} on GPU ${GPU_ID}" | tee "${log_file}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
      --output_dir "${DECAY_CKPT_DIR}" \
      --run_name "${DECAY_RUN}" \
      --max_steps 600 \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 8 \
      --max_completion_length 512 \
      --max_prompt_length 1024 \
      --logging_steps 10 \
      --eval_steps 999999 \
      --save_steps 200 \
      --seed 42 \
      --no_wandb \
      --pgtm_v2 \
      --pgtm_loss_type combined \
      --pgtm_weight_jsd 1.0 \
      --pgtm_weight 1.0 \
      --pgtm_weight_floor 0.10 \
      --pgtm_schedule linear_decay \
      --pgtm_schedule_steps 600 \
      --pgtm_weight_end 0.0 \
      >> "${log_file}" 2>&1
    echo "[$(date)] DONE: ${DECAY_RUN}" | tee -a "${log_file}"
  else
    echo "[$(date)] checkpoint exists, skipping train ${DECAY_RUN}: ${final_ckpt}"
  fi
  run_eval_if_needed "${DECAY_RUN}" "${final_ckpt}"
}

write_queue_summary() {
  echo "[$(date)] writing queue status summary"
  {
    echo "# PGTM Stability Follow-up Queue"
    echo ""
    echo "- generated: $(date)"
    echo "- project_dir: \`${PROJECT_DIR}\`"
    echo "- checkpoint_root: \`${CHECKPOINT_ROOT}\`"
    echo "- queue_log: \`${QUEUE_LOG}\`"
    echo ""
    echo "## Runs"
    echo ""
    echo "| run | metrics | checkpoint |"
    echo "|---|---:|---|"
    for spec in \
      "${FLOOR10_STEP200_RUN}|${FLOOR10_MATCHED600_DIR}/global_step_200" \
      "${FLOOR10_STEP400_RUN}|${FLOOR10_MATCHED600_DIR}/global_step_400" \
      "${DENSE_RUN}|${DENSE_CKPT_DIR}/global_step_600" \
      "${DECAY_RUN}|${DECAY_CKPT_DIR}/global_step_600"; do
      run_name="${spec%%|*}"
      ckpt="${spec#*|}"
      echo "| \`${run_name}\` | $(metric_count_for "${run_name}")/6 | \`${ckpt}\` |"
    done
  } > "${PROJECT_DIR}/to_human/pgtm_stability_followup_queue.md"
}

run_eval_if_needed "${FLOOR10_STEP200_RUN}" "${FLOOR10_MATCHED600_DIR}/global_step_200"
write_queue_summary

run_eval_if_needed "${FLOOR10_STEP400_RUN}" "${FLOOR10_MATCHED600_DIR}/global_step_400"
write_queue_summary

run_dense_jsd_600
write_queue_summary

run_floor10_to_jsd_decay_600
write_queue_summary

echo "[$(date)] PGTM stability follow-up queue done"
