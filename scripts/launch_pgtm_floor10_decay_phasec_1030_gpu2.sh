#!/bin/bash
# Launch a Phase-C 1030-step validation for floor10 -> dense JSD decay.
# The script keeps all checkpoints and runtime caches off the full /data mount.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"

RUN_NAME="${RUN_NAME:-phasec_floor10_to_jsd_decay_seed42}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/oldhome/gwj_sdc/zyh/pgtm_phasec_schedule_checkpoints}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${RUN_NAME}}"
FINAL_CKPT="${OUTPUT_DIR}/global_step_1030"
QUEUE_LOG="${PROJECT_DIR}/logs/${RUN_NAME}_queue.log"
TRAIN_LOG="${PROJECT_DIR}/logs/${RUN_NAME}.log"
QUEUE_MD="${PROJECT_DIR}/to_human/${RUN_NAME}_queue.md"

CACHE_BASE="${PGTM_CACHE_BASE:-/data/oldhome/gwj_sdc/zyh/tmp/pgtm_runtime_cache}"

mkdir -p \
  "${PROJECT_DIR}/logs" \
  "${PROJECT_DIR}/eval_results" \
  "${PROJECT_DIR}/to_human" \
  "${OUTPUT_ROOT}" \
  "${CACHE_BASE}/tmp" \
  "${CACHE_BASE}/xdg" \
  "${CACHE_BASE}/hf" \
  "${CACHE_BASE}/hf_datasets" \
  "${CACHE_BASE}/transformers" \
  "${CACHE_BASE}/torch" \
  "${CACHE_BASE}/vllm" \
  "${CACHE_BASE}/torchinductor" \
  "${CACHE_BASE}/triton"

cd "${PROJECT_DIR}"

export TMPDIR="${CACHE_BASE}/tmp"
export XDG_CACHE_HOME="${CACHE_BASE}/xdg"
export HF_HOME="${CACHE_BASE}/hf"
export HF_DATASETS_CACHE="${CACHE_BASE}/hf_datasets"
export TRANSFORMERS_CACHE="${CACHE_BASE}/transformers"
export TORCH_HOME="${CACHE_BASE}/torch"
export VLLM_CACHE_ROOT="${CACHE_BASE}/vllm"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_BASE}/torchinductor"
export TRITON_CACHE_DIR="${CACHE_BASE}/triton"
export HF_HUB_DISABLE_TELEMETRY=1

exec >> "${QUEUE_LOG}" 2>&1

metric_count_for() {
  local run_name="$1"
  if [ -d "${PROJECT_DIR}/eval_results/${run_name}" ]; then
    ls "${PROJECT_DIR}/eval_results/${run_name}"/*_metrics.json 2>/dev/null | wc -l
  else
    echo 0
  fi
}

write_queue_summary() {
  {
    echo "# PGTM Floor10 -> JSD Decay Phase-C 1030 Queue"
    echo ""
    echo "- generated: $(date)"
    echo "- run_name: \`${RUN_NAME}\`"
    echo "- gpu: \`${GPU_ID}\`"
    echo "- output_dir: \`${OUTPUT_DIR}\`"
    echo "- final_ckpt: \`${FINAL_CKPT}\`"
    echo "- cache_base: \`${CACHE_BASE}\`"
    echo "- queue_log: \`${QUEUE_LOG}\`"
    echo "- train_log: \`${TRAIN_LOG}\`"
    echo "- eval_metrics: $(metric_count_for "${RUN_NAME}")/6"
    echo ""
    echo "## Disk"
    echo ""
    df -h /data /data/oldhome/gwj_sdc /tmp 2>/dev/null || true
  } > "${QUEUE_MD}"
}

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

run_eval_if_needed() {
  local metric_count
  metric_count="$(metric_count_for "${RUN_NAME}")"
  if [ "${metric_count}" -ge 6 ]; then
    echo "[$(date)] eval metrics exist (${metric_count}), skipping ${RUN_NAME}"
    return 0
  fi
  if [ ! -d "${FINAL_CKPT}" ]; then
    echo "[$(date)] ERROR: missing checkpoint for eval: ${FINAL_CKPT}"
    exit 5
  fi
  wait_gpu
  echo "[$(date)] starting eval ${RUN_NAME}"
  bash "${PROJECT_DIR}/scripts/eval_model.sh" "${GPU_ID}" "${FINAL_CKPT}" "${RUN_NAME}"
  echo "[$(date)] eval done ${RUN_NAME}"
}

echo "[$(date)] PGTM floor10 -> JSD decay Phase-C 1030 queue started"
echo "  project=${PROJECT_DIR}"
echo "  python=${PYTHON_BIN}"
echo "  gpu=${GPU_ID}"
echo "  output=${OUTPUT_DIR}"
echo "  cache_base=${CACHE_BASE}"
write_queue_summary

if [ ! -d "${FINAL_CKPT}" ]; then
  wait_gpu
  echo "[$(date)] starting train ${RUN_NAME}" | tee "${TRAIN_LOG}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
    --output_dir "${OUTPUT_DIR}" \
    --run_name "${RUN_NAME}" \
    --max_steps 1030 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --max_completion_length 1024 \
    --max_prompt_length 1024 \
    --logging_steps 10 \
    --eval_steps 999999 \
    --save_steps 1030 \
    --seed 42 \
    --no_wandb \
    --pgtm_v2 \
    --pgtm_loss_type combined \
    --pgtm_weight_jsd 1.0 \
    --pgtm_weight 1.0 \
    --pgtm_weight_floor 0.10 \
    --pgtm_schedule linear_decay \
    --pgtm_schedule_steps 1030 \
    --pgtm_weight_end 0.0 \
    >> "${TRAIN_LOG}" 2>&1
  echo "[$(date)] train done ${RUN_NAME}" | tee -a "${TRAIN_LOG}"
else
  echo "[$(date)] checkpoint exists, skipping train ${RUN_NAME}: ${FINAL_CKPT}"
fi

write_queue_summary
run_eval_if_needed
write_queue_summary

echo "[$(date)] PGTM floor10 -> JSD decay Phase-C 1030 queue done"
