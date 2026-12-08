#!/bin/bash
# Evaluate the completed 200-step multi-seed baselines on the shared GPU set.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
EVAL_SCRIPT="${PROJECT_DIR}/scripts/eval_model.sh"
LOG="${PROJECT_DIR}/logs/multiseed200_evals_queue.log"
GPU_IDS="${GPU_IDS:-0,1,2}"
RUNS=(
  baseline_fire_opd_seed44_matched200
  purified_opsd_seed44_matched200
  paced_seed44_matched200
  baseline_fire_opd_seed45_matched200
  purified_opsd_seed45_matched200
  paced_seed45_matched200
)

exec >> "${LOG}" 2>&1
echo "[$(date)] multiseed 200-step eval queue started"

for run_name in "${RUNS[@]}"; do
  checkpoint="${PROJECT_DIR}/checkpoints/${run_name}/global_step_200"
  result_dir="${PROJECT_DIR}/eval_results/${run_name}"

  if [[ ! -f "${checkpoint}/config.json" ]]; then
    echo "[$(date)] ERROR missing checkpoint config: ${checkpoint}"
    exit 2
  fi

  mkdir -p "${result_dir}"
  metric_count=$(find "${result_dir}" -maxdepth 1 -type f -name '*_metrics.json' 2>/dev/null | wc -l)
  if [[ "${metric_count}" -ge 6 ]]; then
    echo "[$(date)] ${run_name} already has ${metric_count} metrics; skipping"
    continue
  fi

  while true; do
    all_free=true
    IFS=',' read -r -a gpu_array <<< "${GPU_IDS}"
    for gpu in "${gpu_array[@]}"; do
      memory_used=$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      if [[ "${memory_used:-99999}" -gt 1000 ]]; then all_free=false; fi
    done
    [[ "${all_free}" == true ]] && break
    echo "[$(date)] waiting for GPUs ${GPU_IDS} to be free"
    sleep 60
  done

  echo "[$(date)] starting eval ${run_name}"
  bash "${EVAL_SCRIPT}" "${GPU_IDS}" "${checkpoint}" "${run_name}"
  metric_count=$(find "${result_dir}" -maxdepth 1 -type f -name '*_metrics.json' 2>/dev/null | wc -l)
  if [[ "${metric_count}" -lt 6 ]]; then
    echo "[$(date)] ERROR ${run_name} produced only ${metric_count} metrics"
    exit 3
  fi
  echo "[$(date)] eval finished ${run_name} with ${metric_count} metrics"
done

echo "[$(date)] eval queue complete"
