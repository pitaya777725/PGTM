#!/bin/bash
# Sequential queue for the four thesis follow-up experiments:
#   1. Complete Phase A seed43/44 floor10 -> dense JSD decay @600.
#   2. Generate unified artifact summaries for dense JSD @600,
#      schedule @600, and PGTM weighted @1030.
#   3. Evaluate missing schedule checkpoints and plot checkpoint trajectory.
#   4. Replicate floor10 template artifact-gate on seed43/44.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-2}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"
POLL_SECONDS="${POLL_SECONDS:-300}"

SCHEDULE_ROOT="${SCHEDULE_ROOT:-/data/oldhome/gwj_sdc/zyh/pgtm_schedule_grid_checkpoints}"
STABILITY_ROOT="${STABILITY_ROOT:-/data/oldhome/gwj_sdc/zyh/pgtm_stability_followup_checkpoints}"
GUARD_ROOT="${GUARD_ROOT:-/data/oldhome/gwj_sdc/zyh/pgtm_thesis_guardrail_multiseed_checkpoints}"
QUEUE_LOG="${PROJECT_DIR}/logs/pgtm_thesis_four_experiments_queue.log"
QUEUE_MD="${PROJECT_DIR}/to_human/pgtm_thesis_four_experiments_queue.md"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/eval_results" "${PROJECT_DIR}/data/diagnostics" "${PROJECT_DIR}/to_human" "${PROJECT_DIR}/to_human/figures" "${SCHEDULE_ROOT}" "${STABILITY_ROOT}" "${GUARD_ROOT}"
cd "${PROJECT_DIR}"

CACHE_BASE="${PGTM_CACHE_BASE:-/data/oldhome/gwj_sdc/zyh/tmp/pgtm_runtime_cache}"
mkdir -p "${CACHE_BASE}"/{tmp,xdg,hf,hf_datasets,transformers,torch,vllm,torchinductor,triton}
export TMPDIR="${TMPDIR:-${CACHE_BASE}/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_BASE}/xdg}"
export HF_HOME="${HF_HOME:-${CACHE_BASE}/hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${CACHE_BASE}/hf_datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_BASE}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${CACHE_BASE}/torch}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${CACHE_BASE}/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${CACHE_BASE}/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_BASE}/triton}"

exec >> "${QUEUE_LOG}" 2>&1

echo "[$(date)] PGTM thesis four-experiment queue started"
echo "  project=${PROJECT_DIR}"
echo "  gpu=${GPU_ID}"
echo "  schedule_root=${SCHEDULE_ROOT}"
echo "  stability_root=${STABILITY_ROOT}"
echo "  guard_root=${GUARD_ROOT}"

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

run_floor10_decay_600() {
  local seed="$1"
  local run_name="pgtm_floor10_to_jsd_decay_seed${seed}_matched600"
  local ckpt_dir="${SCHEDULE_ROOT}/${run_name}"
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

run_artifact_gate_200() {
  local seed="$1"
  local run_name="pgtm_floor10_artifactgate_template_seed${seed}_matched200"
  local ckpt_dir="${GUARD_ROOT}/${run_name}"
  local final_ckpt="${ckpt_dir}/global_step_200"
  local log_file="${PROJECT_DIR}/logs/${run_name}.log"

  if [ ! -d "${final_ckpt}" ]; then
    wait_gpu
    echo "[$(date)] Starting ${run_name} on GPU ${GPU_ID}" | tee "${log_file}"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
      --output_dir "${ckpt_dir}" \
      --run_name "${run_name}" \
      --max_steps 200 \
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
      --pgtm_loss_type pgtm \
      --pgtm_weight_floor 0.10 \
      --pgtm_artifact_gate template \
      --pgtm_artifact_weight 0.2 \
      >> "${log_file}" 2>&1
    echo "[$(date)] DONE: ${run_name}" | tee -a "${log_file}"
  else
    echo "[$(date)] checkpoint exists, skipping train ${run_name}: ${final_ckpt}"
  fi
  run_eval_if_needed "${run_name}" "${final_ckpt}"
}

write_queue_summary() {
  {
    echo "# PGTM Thesis Four-Experiment Queue"
    echo ""
    echo "- generated: $(date)"
    echo "- queue_log: \`${QUEUE_LOG}\`"
    echo "- gpu: \`${GPU_ID}\`"
    echo ""
    echo "## Target Runs"
    echo ""
    echo "| group | run | metrics |"
    echo "|---|---|---:|"
    for run_name in \
      pgtm_floor10_to_jsd_decay_seed43_matched600 \
      pgtm_floor10_to_jsd_decay_seed44_matched600 \
      pgtm_floor10_to_jsd_decay_seed42_matched600_step200 \
      pgtm_floor10_to_jsd_decay_seed42_matched600_step400 \
      pgtm_floor10_artifactgate_template_seed43_matched200 \
      pgtm_floor10_artifactgate_template_seed44_matched200; do
      echo "| target | \`${run_name}\` | $(metric_count_for "${run_name}")/6 |"
    done
    echo ""
    echo "## Existing Anchors"
    echo ""
    echo "| run | metrics |"
    echo "|---|---:|"
    for run_name in \
      baseline_jsd_seed42_matched600 baseline_jsd_seed43_matched600 baseline_jsd_seed44_matched600 baseline_jsd_seed45_matched600 \
      pgtm_floor10_to_jsd_decay_seed42_matched600 pgtm_floor10_to_jsd_decay_seed45_matched600 \
      baseline_jsd_phase1 numina_opsd; do
      echo "| \`${run_name}\` | $(metric_count_for "${run_name}")/6 |"
    done
  } > "${QUEUE_MD}"
}

run_summaries() {
  echo "[$(date)] writing thesis follow-up summaries"
  "${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_pgtm_schedule_followup.py" \
    --eval_root "${PROJECT_DIR}/eval_results" \
    --output_md "${PROJECT_DIR}/to_human/pgtm_schedule_followup_summary.md" \
    --output_json "${PROJECT_DIR}/data/diagnostics/pgtm_schedule_followup_summary.json"

  "${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_generation_artifacts.py" \
    --project_dir "${PROJECT_DIR}" \
    --runs "baseline_jsd_seed42_matched600,baseline_jsd_seed43_matched600,baseline_jsd_seed44_matched600,baseline_jsd_seed45_matched600,pgtm_floor10_to_jsd_decay_seed42_matched600,pgtm_floor10_to_jsd_decay_seed43_matched600,pgtm_floor10_to_jsd_decay_seed44_matched600,pgtm_floor10_to_jsd_decay_seed45_matched600,baseline_jsd_phase1,numina_opsd" \
    --output_md "${PROJECT_DIR}/to_human/generation_artifact_summary_thesis_followup.md"

  "${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_generation_artifacts.py" \
    --project_dir "${PROJECT_DIR}" \
    --runs "pgtm_floor10_artifactgate_template_seed42_matched200,pgtm_floor10_artifactgate_template_seed43_matched200,pgtm_floor10_artifactgate_template_seed44_matched200" \
    --output_md "${PROJECT_DIR}/to_human/generation_artifact_summary_artifactgate_multiseed.md"

  "${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_multiseed_eval.py" \
    --eval_root "${PROJECT_DIR}/eval_results" \
    --run_template 'pgtm_floor10_artifactgate_template_seed{seed}_matched200' \
    --seeds 42 43 44 \
    --output_md "${PROJECT_DIR}/to_human/pgtm_artifactgate_multiseed_summary.md" \
    --output_json "${PROJECT_DIR}/data/diagnostics/pgtm_artifactgate_multiseed_summary.json"

  "${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/plot_pgtm_checkpoint_trajectory.py" \
    --eval_root "${PROJECT_DIR}/eval_results" \
    --output_md "${PROJECT_DIR}/to_human/pgtm_checkpoint_trajectory_followup.md" \
    --output_json "${PROJECT_DIR}/data/diagnostics/pgtm_checkpoint_trajectory_followup.json" \
    --output_prefix "${PROJECT_DIR}/to_human/figures/pgtm_checkpoint_trajectory_followup"
}

write_queue_summary

echo "[$(date)] Stage 1: complete Phase A seed43/44 decay schedule"
for seed in 43 44; do
  run_floor10_decay_600 "${seed}"
  write_queue_summary
done

echo "[$(date)] Stage 2/3: evaluate schedule seed42 intermediate checkpoints"
run_eval_if_needed "pgtm_floor10_to_jsd_decay_seed42_matched600_step200" "${STABILITY_ROOT}/pgtm_floor10_to_jsd_decay_seed42_matched600/global_step_200"
write_queue_summary
run_eval_if_needed "pgtm_floor10_to_jsd_decay_seed42_matched600_step400" "${STABILITY_ROOT}/pgtm_floor10_to_jsd_decay_seed42_matched600/global_step_400"
write_queue_summary

echo "[$(date)] Stage 4: artifact gate seed43/44 replication"
for seed in 43 44; do
  run_artifact_gate_200 "${seed}"
  write_queue_summary
done

run_summaries
write_queue_summary

echo "[$(date)] PGTM thesis four-experiment queue done"
