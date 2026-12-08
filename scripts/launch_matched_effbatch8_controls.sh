#!/bin/bash
# Matched controls for the effective-update batch_mean PGTM experiment.
#
# The prior batch_mean jobs use physical batch=8 / accumulation=1.  This
# launcher reruns both Dense JSD and raw PGTM under that same physical-batch
# protocol for seeds 43--45, then evaluates every completed checkpoint.  The
# two queues are deliberately limited to the two 80GB A800s: batch=8 OOMed on
# the 48GB A6000 during the preceding control run.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
EXECUTE="${EXECUTE:-0}"
MODE="${MODE:-launch}"
VARIANT="${VARIANT:-}"

TRAIN_SCRIPT="${PROJECT_DIR}/scripts/run_ablation.sh"
EVAL_SCRIPT="${PROJECT_DIR}/scripts/eval_model.sh"

if [[ ! -f "${TRAIN_SCRIPT}" || ! -f "${EVAL_SCRIPT}" ]]; then
  echo "[matched-effbatch8][ERROR] training or evaluation launcher is missing" >&2
  exit 2
fi

run_worker() {
  local gpu_id="$1"
  local variant="$2"
  local seed run_name extra_args

  for seed in 43 44 45; do
    if [[ "${variant}" == "dense" ]]; then
      run_name="ablation_baseline_jsd_seed${seed}_effbatch8_control200"
      extra_args="--seed ${seed} --per_device_train_batch_size 8 --gradient_accumulation_steps 1"
    elif [[ "${variant}" == "raw" ]]; then
      run_name="ablation_pgtm_weighted_seed${seed}_effbatch8_control200"
      extra_args="--pgtm_v2 --pgtm_loss_type pgtm --pgtm_weight_norm none --seed ${seed} --per_device_train_batch_size 8 --gradient_accumulation_steps 1"
    else
      echo "[matched-effbatch8][ERROR] unknown variant: ${variant}" >&2
      exit 2
    fi

    echo "[$(date)] ${variant} seed=${seed}, GPU=${gpu_id}: train ${run_name}"
    PYTHON_BIN="${PYTHON_BIN}" PROJECT_DIR="${PROJECT_DIR}" \
      bash "${TRAIN_SCRIPT}" "${gpu_id}" "${run_name}" "${extra_args}"

    echo "[$(date)] ${variant} seed=${seed}, GPU=${gpu_id}: evaluate ${run_name}"
    PROJECT_DIR="${PROJECT_DIR}" bash "${EVAL_SCRIPT}" "${gpu_id}" \
      "${PROJECT_DIR}/checkpoints/${run_name}/global_step_200" "${run_name}"

    metric_count=$(find "${PROJECT_DIR}/eval_results/${run_name}" -maxdepth 1 -type f -name '*_metrics.json' 2>/dev/null | wc -l)
    if [[ "${metric_count}" -lt 6 ]]; then
      echo "[$(date)] ERROR ${run_name} produced only ${metric_count} metrics; expected 6" >&2
      exit 3
    fi
    echo "[$(date)] ${variant} seed=${seed}: verified ${metric_count} metric files"
  done
}

if [[ "${MODE}" == "worker" ]]; then
  case "${VARIANT}" in
    dense) run_worker 0 dense ;;
    raw) run_worker 1 raw ;;
    *) echo "[matched-effbatch8][ERROR] worker needs VARIANT=dense or VARIANT=raw" >&2; exit 2 ;;
  esac
  exit 0
fi

if [[ "${EXECUTE}" != "1" ]]; then
  echo "[matched-effbatch8] dry run. Launch with EXECUTE=1."
  echo "  GPU 0: Dense JSD, seeds 43/44/45, train then evaluate sequentially"
  echo "  GPU 1: raw PGTM, seeds 43/44/45, train then evaluate sequentially"
  exit 0
fi

screen -dmS matched_eff8_dense bash -lc \
  "PROJECT_DIR='${PROJECT_DIR}' PYTHON_BIN='${PYTHON_BIN}' MODE=worker VARIANT=dense bash '${PROJECT_DIR}/scripts/launch_matched_effbatch8_controls.sh' > '${PROJECT_DIR}/logs/matched_eff8_dense_queue.log' 2>&1"
screen -dmS matched_eff8_raw bash -lc \
  "PROJECT_DIR='${PROJECT_DIR}' PYTHON_BIN='${PYTHON_BIN}' MODE=worker VARIANT=raw bash '${PROJECT_DIR}/scripts/launch_matched_effbatch8_controls.sh' > '${PROJECT_DIR}/logs/matched_eff8_raw_queue.log' 2>&1"

echo "[matched-effbatch8] launched two sequential queues: GPU 0 dense, GPU 1 raw."
screen -ls
