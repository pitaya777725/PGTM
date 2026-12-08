#!/bin/bash
# Follow-up queue for PGTM floor10 diagnostics:
#   1. 100-step training-time logging, with 50/100 checkpoint evals.
#   2. floor10 + artifact template gate 200-step guardrail, with eval.
#   3. remote summaries for training dynamics and generation artifacts.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/data/oldhome/gwj_sdc/zyh/pgtm_logging_guardrail_checkpoints}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
QUEUE_LOG="${PROJECT_DIR}/logs/pgtm_logging_taxonomy_guardrail_queue.log"

LOGGING_RUN="pgtm_floor10_logging_seed42_100"
LOGGING_DIAG="${PROJECT_DIR}/data/diagnostics/${LOGGING_RUN}.jsonl"
LOGGING_CKPT_DIR="${CHECKPOINT_ROOT}/${LOGGING_RUN}"
LOGGING_EVAL_50="pgtm_floor10_logging_seed42_step50"
LOGGING_EVAL_100="pgtm_floor10_logging_seed42_step100"

GUARD_RUN="pgtm_floor10_artifactgate_template_seed42_matched200"
GUARD_CKPT_DIR="${CHECKPOINT_ROOT}/${GUARD_RUN}"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/eval_results" "${PROJECT_DIR}/data/diagnostics" "${PROJECT_DIR}/to_human" "${CHECKPOINT_ROOT}"
cd "${PROJECT_DIR}"

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_DIR}/runtime_cache/xdg}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${PROJECT_DIR}/runtime_cache/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${PROJECT_DIR}/runtime_cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PROJECT_DIR}/runtime_cache/triton}"
mkdir -p "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

exec >> "${QUEUE_LOG}" 2>&1

echo "[$(date)] PGTM logging/taxonomy/guardrail queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  checkpoint_root=${CHECKPOINT_ROOT}"
echo "  logging_run=${LOGGING_RUN}"
echo "  guard_run=${GUARD_RUN}"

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
  wait_gpu
  echo "[$(date)] starting eval ${run_name}"
  bash "${PROJECT_DIR}/scripts/eval_model.sh" "${GPU_ID}" "${ckpt}" "${run_name}"
  echo "[$(date)] eval done ${run_name}"
}

run_logging_train() {
  local final_ckpt="${LOGGING_CKPT_DIR}/global_step_100"
  local log_file="${PROJECT_DIR}/logs/${LOGGING_RUN}.log"
  if [ -d "${final_ckpt}" ] && [ -s "${LOGGING_DIAG}" ]; then
    echo "[$(date)] logging checkpoint and JSONL exist, skipping train ${LOGGING_RUN}"
    return 0
  fi

  rm -f "${LOGGING_DIAG}"
  wait_gpu
  echo "[$(date)] Starting ${LOGGING_RUN} on GPU ${GPU_ID}" | tee "${log_file}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
    --output_dir "${LOGGING_CKPT_DIR}" \
    --run_name "${LOGGING_RUN}" \
    --max_steps 100 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --max_completion_length 512 \
    --max_prompt_length 1024 \
    --logging_steps 10 \
    --eval_steps 999999 \
    --save_steps 50 \
    --seed 42 \
    --no_wandb \
    --pgtm_v2 \
    --pgtm_loss_type pgtm \
    --pgtm_weight_floor 0.10 \
    --pgtm_log_path "${LOGGING_DIAG}" \
    --pgtm_log_every 1 \
    >> "${log_file}" 2>&1
  echo "[$(date)] DONE: ${LOGGING_RUN}" | tee -a "${log_file}"
}

run_guard_train() {
  local final_ckpt="${GUARD_CKPT_DIR}/global_step_200"
  local log_file="${PROJECT_DIR}/logs/${GUARD_RUN}.log"
  if [ -d "${final_ckpt}" ]; then
    echo "[$(date)] guard checkpoint exists, skipping train ${GUARD_RUN}"
    return 0
  fi

  wait_gpu
  echo "[$(date)] Starting ${GUARD_RUN} on GPU ${GPU_ID}" | tee "${log_file}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
    --output_dir "${GUARD_CKPT_DIR}" \
    --run_name "${GUARD_RUN}" \
    --max_steps 200 \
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
    --pgtm_loss_type pgtm \
    --pgtm_weight_floor 0.10 \
    --pgtm_artifact_gate template \
    --pgtm_artifact_weight 0.2 \
    >> "${log_file}" 2>&1
  echo "[$(date)] DONE: ${GUARD_RUN}" | tee -a "${log_file}"
}

run_summaries() {
  echo "[$(date)] starting diagnostic summaries"
  "${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_pgtm_training_log.py" \
    --log_jsonl "${LOGGING_DIAG}" \
    --eval_root "${PROJECT_DIR}/eval_results" \
    --runs "${LOGGING_EVAL_50},${LOGGING_EVAL_100}" \
    --output_md "${PROJECT_DIR}/to_human/pgtm_training_logging_followup.md" \
    --output_json "${PROJECT_DIR}/data/diagnostics/pgtm_training_logging_followup.json"

  "${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_generation_artifacts.py" \
    --project_dir "${PROJECT_DIR}" \
    --runs "ablation_pgtm_jsd_floor10_seed42_matched200,${LOGGING_EVAL_50},${LOGGING_EVAL_100},${GUARD_RUN}" \
    --output_md "${PROJECT_DIR}/to_human/generation_artifact_summary_floor10_followup.md"
  echo "[$(date)] summaries done"
}

run_logging_train
test -d "${LOGGING_CKPT_DIR}/global_step_50" || { echo "[$(date)] ERROR: missing ${LOGGING_CKPT_DIR}/global_step_50"; exit 5; }
test -d "${LOGGING_CKPT_DIR}/global_step_100" || { echo "[$(date)] ERROR: missing ${LOGGING_CKPT_DIR}/global_step_100"; exit 6; }
run_eval_if_needed "${LOGGING_EVAL_50}" "${LOGGING_CKPT_DIR}/global_step_50"
run_eval_if_needed "${LOGGING_EVAL_100}" "${LOGGING_CKPT_DIR}/global_step_100"

run_guard_train
test -d "${GUARD_CKPT_DIR}/global_step_200" || { echo "[$(date)] ERROR: missing ${GUARD_CKPT_DIR}/global_step_200"; exit 7; }
run_eval_if_needed "${GUARD_RUN}" "${GUARD_CKPT_DIR}/global_step_200"

run_summaries

echo "[$(date)] PGTM logging/taxonomy/guardrail queue done"
