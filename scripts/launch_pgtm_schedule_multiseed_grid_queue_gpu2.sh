#!/bin/bash
# Sequential PGTM schedule/floor follow-up queue.
#
# Phase A:
#   Multi-seed 600-step validation for floor10 -> dense JSD decay, with
#   matched dense-JSD 600-step baselines for the same seeds.
#
# Phase B:
#   Small 300-step schedule/floor grid on seed42:
#     floor in {0.05, 0.10, 0.15}
#     schedule in {linear_decay, cosine_decay, early_then_off}
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/data/oldhome/gwj_sdc/zyh/pgtm_schedule_grid_checkpoints}"
QUEUE_LOG="${PROJECT_DIR}/logs/pgtm_schedule_multiseed_grid_queue.log"

PHASE_A_SEEDS="${PHASE_A_SEEDS:-43 44 45}"
GRID_SEED="${GRID_SEED:-42}"
GRID_STEPS="${GRID_STEPS:-300}"
GRID_EARLY_OFF_STEPS="${GRID_EARLY_OFF_STEPS:-150}"
GRID_FLOORS="${GRID_FLOORS:-0.05 0.10 0.15}"
GRID_SCHEDULES="${GRID_SCHEDULES:-linear_decay cosine_decay early_then_off}"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/eval_results" "${PROJECT_DIR}/to_human" "${CHECKPOINT_ROOT}"
cd "${PROJECT_DIR}"

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_DIR}/runtime_cache/xdg}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${PROJECT_DIR}/runtime_cache/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${PROJECT_DIR}/runtime_cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PROJECT_DIR}/runtime_cache/triton}"
mkdir -p "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

exec >> "${QUEUE_LOG}" 2>&1

echo "[$(date)] PGTM schedule multi-seed/grid queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  checkpoint_root=${CHECKPOINT_ROOT}"
echo "  phase_a_seeds=${PHASE_A_SEEDS}"
echo "  grid_seed=${GRID_SEED}"
echo "  grid_steps=${GRID_STEPS}"
echo "  grid_floors=${GRID_FLOORS}"
echo "  grid_schedules=${GRID_SCHEDULES}"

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

floor_tag() {
  local floor="$1"
  echo "${floor}" | sed 's/^0\.//; s/\.//'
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
  local seed="$1"
  local run_name="baseline_jsd_seed${seed}_matched600"
  local ckpt_dir="${CHECKPOINT_ROOT}/${run_name}"
  local final_ckpt="${ckpt_dir}/global_step_600"
  local log_file="${PROJECT_DIR}/logs/${run_name}.log"

  if [ ! -d "${final_ckpt}" ]; then
    wait_gpu
    echo "[$(date)] Starting ${run_name} on GPU ${GPU_ID}" | tee "${log_file}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
      --output_dir "${ckpt_dir}" \
      --run_name "${run_name}" \
      --max_steps 600 \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 8 \
      --max_completion_length 512 \
      --max_prompt_length 1024 \
      --logging_steps 10 \
      --eval_steps 999999 \
      --save_steps 200 \
      --seed "${seed}" \
      --no_wandb \
      >> "${log_file}" 2>&1
    echo "[$(date)] DONE: ${run_name}" | tee -a "${log_file}"
  else
    echo "[$(date)] checkpoint exists, skipping train ${run_name}: ${final_ckpt}"
  fi
  run_eval_if_needed "${run_name}" "${final_ckpt}"
}

run_floor10_decay_600() {
  local seed="$1"
  local run_name="pgtm_floor10_to_jsd_decay_seed${seed}_matched600"
  local ckpt_dir="${CHECKPOINT_ROOT}/${run_name}"
  local final_ckpt="${ckpt_dir}/global_step_600"
  local log_file="${PROJECT_DIR}/logs/${run_name}.log"

  if [ ! -d "${final_ckpt}" ]; then
    wait_gpu
    echo "[$(date)] Starting ${run_name} on GPU ${GPU_ID}" | tee "${log_file}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
      --output_dir "${ckpt_dir}" \
      --run_name "${run_name}" \
      --max_steps 600 \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 8 \
      --max_completion_length 512 \
      --max_prompt_length 1024 \
      --logging_steps 10 \
      --eval_steps 999999 \
      --save_steps 200 \
      --seed "${seed}" \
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
    echo "[$(date)] DONE: ${run_name}" | tee -a "${log_file}"
  else
    echo "[$(date)] checkpoint exists, skipping train ${run_name}: ${final_ckpt}"
  fi
  run_eval_if_needed "${run_name}" "${final_ckpt}"
}

run_grid_cell() {
  local floor="$1"
  local schedule="$2"
  local tag
  local schedule_steps
  tag="$(floor_tag "${floor}")"
  schedule_steps="${GRID_STEPS}"
  if [ "${schedule}" = "early_then_off" ]; then
    schedule_steps="${GRID_EARLY_OFF_STEPS}"
  fi

  local run_name="pgtm_schedgrid_floor${tag}_${schedule}_seed${GRID_SEED}_step${GRID_STEPS}"
  local ckpt_dir="${CHECKPOINT_ROOT}/${run_name}"
  local final_ckpt="${ckpt_dir}/global_step_${GRID_STEPS}"
  local log_file="${PROJECT_DIR}/logs/${run_name}.log"

  if [ ! -d "${final_ckpt}" ]; then
    wait_gpu
    echo "[$(date)] Starting ${run_name} on GPU ${GPU_ID}" | tee "${log_file}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
      --output_dir "${ckpt_dir}" \
      --run_name "${run_name}" \
      --max_steps "${GRID_STEPS}" \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 8 \
      --max_completion_length 512 \
      --max_prompt_length 1024 \
      --logging_steps 10 \
      --eval_steps 999999 \
      --save_steps 100 \
      --seed "${GRID_SEED}" \
      --no_wandb \
      --pgtm_v2 \
      --pgtm_loss_type combined \
      --pgtm_weight_jsd 1.0 \
      --pgtm_weight 1.0 \
      --pgtm_weight_floor "${floor}" \
      --pgtm_schedule "${schedule}" \
      --pgtm_schedule_steps "${schedule_steps}" \
      --pgtm_weight_end 0.0 \
      >> "${log_file}" 2>&1
    echo "[$(date)] DONE: ${run_name}" | tee -a "${log_file}"
  else
    echo "[$(date)] checkpoint exists, skipping train ${run_name}: ${final_ckpt}"
  fi
  run_eval_if_needed "${run_name}" "${final_ckpt}"
}

write_queue_summary() {
  echo "[$(date)] writing queue status summary"
  {
    echo "# PGTM Schedule Multi-seed/Grid Queue"
    echo ""
    echo "- generated: $(date)"
    echo "- project_dir: \`${PROJECT_DIR}\`"
    echo "- checkpoint_root: \`${CHECKPOINT_ROOT}\`"
    echo "- queue_log: \`${QUEUE_LOG}\`"
    echo "- phase A seeds: \`${PHASE_A_SEEDS}\`"
    echo "- phase B: seed \`${GRID_SEED}\`, steps \`${GRID_STEPS}\`, floors \`${GRID_FLOORS}\`, schedules \`${GRID_SCHEDULES}\`"
    echo ""
    echo "## Phase A"
    echo ""
    echo "| run | metrics | checkpoint |"
    echo "|---|---:|---|"
    local summary_seed
    local summary_run_name
    local summary_floor
    local summary_tag
    local summary_schedule
    for summary_seed in ${PHASE_A_SEEDS}; do
      for summary_run_name in "baseline_jsd_seed${summary_seed}_matched600" "pgtm_floor10_to_jsd_decay_seed${summary_seed}_matched600"; do
        echo "| \`${summary_run_name}\` | $(metric_count_for "${summary_run_name}")/6 | \`${CHECKPOINT_ROOT}/${summary_run_name}/global_step_600\` |"
      done
    done
    echo ""
    echo "## Phase B"
    echo ""
    echo "| run | metrics | checkpoint |"
    echo "|---|---:|---|"
    for summary_floor in ${GRID_FLOORS}; do
      summary_tag="$(floor_tag "${summary_floor}")"
      for summary_schedule in ${GRID_SCHEDULES}; do
        summary_run_name="pgtm_schedgrid_floor${summary_tag}_${summary_schedule}_seed${GRID_SEED}_step${GRID_STEPS}"
        echo "| \`${summary_run_name}\` | $(metric_count_for "${summary_run_name}")/6 | \`${CHECKPOINT_ROOT}/${summary_run_name}/global_step_${GRID_STEPS}\` |"
      done
    done
  } > "${PROJECT_DIR}/to_human/pgtm_schedule_multiseed_grid_queue.md"
}

write_queue_summary

echo "[$(date)] Phase A: dense JSD and floor10->JSD decay @600 multi-seed"
for phase_seed in ${PHASE_A_SEEDS}; do
  run_dense_jsd_600 "${phase_seed}"
  write_queue_summary
  run_floor10_decay_600 "${phase_seed}"
  write_queue_summary
done

echo "[$(date)] Phase B: schedule/floor ${GRID_STEPS}-step grid"
for grid_floor in ${GRID_FLOORS}; do
  for grid_schedule in ${GRID_SCHEDULES}; do
    run_grid_cell "${grid_floor}" "${grid_schedule}"
    write_queue_summary
  done
done

echo "[$(date)] PGTM schedule multi-seed/grid queue done"
