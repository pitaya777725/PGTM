#!/bin/bash
# Sequential PACED-style PGTM @200 multi-seed queue for a shared GPU.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
SEEDS="${SEEDS:-43 44 45}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"
DIFFICULTY_PATH="${DIFFICULTY_PATH:-${PROJECT_DIR}/data/numina_hint/selfdistill_nohint_difficulty_train.parquet}"
LOG_FILE="${PROJECT_DIR}/logs/pgtm_paced_multiseed_200_queue.log"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints" "${PROJECT_DIR}/eval_results"
cd "${PROJECT_DIR}"

exec >> "${LOG_FILE}" 2>&1

echo "[$(date)] PACED PGTM @200 multi-seed queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  seeds=${SEEDS}"
echo "  difficulty=${DIFFICULTY_PATH}"
echo "  max_used_mib=${MAX_USED_MIB}"

if [ ! -f "${DIFFICULTY_PATH}" ]; then
  echo "[$(date)] ERROR: difficulty file missing: ${DIFFICULTY_PATH}"
  exit 3
fi

wait_gpu() {
  while true; do
    used_mib="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
    echo "[$(date)] gpu${GPU_ID} memory ${used_mib} MiB"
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

for seed in ${SEEDS}; do
  run_name="ablation_pgtm_paced_seed${seed}"
  smoke_name="smoke_pgtm_paced_seed${seed}"
  main_ckpt="${PROJECT_DIR}/checkpoints/${run_name}/global_step_200"

  metric_count="$(metric_count_for "${run_name}")"
  if [ "${metric_count}" -ge 6 ]; then
    echo "[$(date)] ${run_name} already has ${metric_count} metrics files, skipping"
    continue
  fi

  paced_args=(
    --pgtm_v2
    --pgtm_loss_type pgtm
    --difficulty_path "${DIFFICULTY_PATH}"
    --pgtm_sample_weighting paced
    --pgtm_sample_alpha 0.5
    --pgtm_sample_beta 0.5
    --pgtm_sample_eps 0.05
    --pgtm_sample_missing one
    --seed "${seed}"
  )

  smoke_ckpt="${PROJECT_DIR}/checkpoints/${smoke_name}/global_step_2"
  if [ ! -d "${smoke_ckpt}" ]; then
    wait_gpu
    echo "[$(date)] starting smoke ${smoke_name}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
      --output_dir "${PROJECT_DIR}/checkpoints/${smoke_name}" \
      --run_name "${smoke_name}" \
      --max_steps 2 \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 1 \
      --max_completion_length 128 \
      --max_prompt_length 1024 \
      --logging_steps 1 \
      --eval_steps 2 \
      --save_steps 2 \
      --no_wandb \
      "${paced_args[@]}" \
      >> "${PROJECT_DIR}/logs/${smoke_name}.log" 2>&1
    echo "[$(date)] smoke done ${smoke_name}"
  else
    echo "[$(date)] smoke checkpoint exists, skipping ${smoke_name}"
  fi

  if [ ! -d "${main_ckpt}" ]; then
    wait_gpu
    extra_args="$(printf " %q" "${paced_args[@]}")"
    echo "[$(date)] starting main ${run_name}"
    bash "${PROJECT_DIR}/scripts/run_ablation.sh" "${GPU_ID}" "${run_name}" "${extra_args}"
    echo "[$(date)] main done ${run_name}"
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

  echo "[$(date)] finished ${run_name}"
done

echo "[$(date)] PACED PGTM @200 multi-seed queue done"
