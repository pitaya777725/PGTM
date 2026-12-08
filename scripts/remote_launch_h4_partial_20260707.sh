#!/bin/bash
set -euo pipefail

PROJECT_DIR="/home/gwj_sdc/zyh/z_guided"
PYTHON_BIN="/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python"
SCREEN_NAME="h4_partial_error_gap_20260707"
LOG_FILE="${PROJECT_DIR}/logs/h4_partial_error_gap_20260707.log"

MODEL_PATH="${PROJECT_DIR}/checkpoints/numina_opsd_baseline_gt_max1030/best"
ROLLOUT_PATH="${PROJECT_DIR}/intermediate/numina_rollouts/partial.parquet"

mkdir -p "${PROJECT_DIR}/logs" \
  "${PROJECT_DIR}/data/diagnostics" \
  "${PROJECT_DIR}/to_human" \
  "/data/oldhome/gwj_sdc/zyh/tmp/hf_cache"

if screen -ls | grep -q "[.]${SCREEN_NAME}[[:space:]]"; then
  echo "[launch][ERROR] screen ${SCREEN_NAME} already exists" >&2
  exit 2
fi

screen -dmS "${SCREEN_NAME}" bash -lc "
  set -euo pipefail
  cd '${PROJECT_DIR}'
  export CUDA_VISIBLE_DEVICES=3
  export HF_HOME='/data/oldhome/gwj_sdc/zyh/tmp/hf_cache'
  export TRANSFORMERS_CACHE='/data/oldhome/gwj_sdc/zyh/tmp/hf_cache'
  echo '[launch] started at' \$(date)
  echo '[launch] gpu=3 screen=${SCREEN_NAME}'
  echo '[launch] python=${PYTHON_BIN}'
  echo '[launch] model=${MODEL_PATH}'
  echo '[launch] rollout=${ROLLOUT_PATH}'
  '${PYTHON_BIN}' scripts/diagnostics/analyze_error_conditioned_gap.py \
    --model_path '${MODEL_PATH}' \
    --rollout_path '${ROLLOUT_PATH}' \
    --num_samples 64 \
    --device cuda \
    --output_jsonl data/diagnostics/h4_error_gap_partial_64.jsonl \
    --report_md to_human/h4_error_gap_partial_report.md
" > "${LOG_FILE}" 2>&1

echo "[launch] started screen ${SCREEN_NAME}"
echo "[launch] log ${LOG_FILE}"
