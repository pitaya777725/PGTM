#!/bin/bash
# Uniform dense JSD control with the raw PGTM aggregate gap scale.
#
# This preserves the raw per-update mean PGTM weight while removing all
# token-position allocation. Physical batch 8 / accumulation 1 is required
# so the computed mean covers one complete optimizer update.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
TRAIN_SCRIPT="${PROJECT_DIR}/scripts/run_ablation.sh"
EVAL_SCRIPT="${PROJECT_DIR}/scripts/eval_model.sh"
GPU_ID="${GPU_ID:?Set GPU_ID to a free 80GB A800 index}"
SEED="${SEED:?Set SEED to 43, 44, or 45}"
RUN_TAG="${RUN_TAG:-}"

RUN_NAME="ablation_dense_gapscale${RUN_TAG}_seed${SEED}_effbatch8_control200"
EXTRA_ARGS="--pgtm_v2 --pgtm_loss_type jsd_gap_scale --pgtm_weight_norm none --seed ${SEED} --per_device_train_batch_size 8 --gradient_accumulation_steps 1"

echo "[$(date)] Starting ${RUN_NAME} on GPU ${GPU_ID}"
PYTHON_BIN="${PYTHON_BIN}" PROJECT_DIR="${PROJECT_DIR}" \
  bash "${TRAIN_SCRIPT}" "${GPU_ID}" "${RUN_NAME}" "${EXTRA_ARGS}"

echo "[$(date)] Evaluating ${RUN_NAME}"
PROJECT_DIR="${PROJECT_DIR}" bash "${EVAL_SCRIPT}" "${GPU_ID}" \
  "${PROJECT_DIR}/checkpoints/${RUN_NAME}/global_step_200" "${RUN_NAME}"

metric_count=$(find "${PROJECT_DIR}/eval_results/${RUN_NAME}" -maxdepth 1 -type f -name '*_metrics.json' 2>/dev/null | wc -l)
if [[ "${metric_count}" -lt 6 ]]; then
  echo "[$(date)] ERROR ${RUN_NAME}: found ${metric_count} metric files; expected 6" >&2
  exit 3
fi
echo "[$(date)] DONE ${RUN_NAME}: verified ${metric_count} metric files"
