#!/bin/bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-3}"
NUM_SAMPLES="${NUM_SAMPLES:-24}"
SCREEN_NAME="${SCREEN_NAME:-h4_summary_gap_smoke_20260712}"
LOG_FILE="${PROJECT_DIR}/logs/${SCREEN_NAME}.log"

MODEL_PATH="${MODEL_PATH:-${PROJECT_DIR}/checkpoints/numina_opsd_baseline_gt_max1030/best}"
ROLLOUT_PATH="${ROLLOUT_PATH:-${PROJECT_DIR}/intermediate/numina_rollouts/partial.parquet}"

mkdir -p "${PROJECT_DIR}/logs" \
  "${PROJECT_DIR}/data/diagnostics" \
  "${PROJECT_DIR}/to_human" \
  "/data/oldhome/gwj_sdc/zyh/tmp/hf_cache"

if screen -ls | grep -q "[.]${SCREEN_NAME}[[:space:]]"; then
  echo "[launch][ERROR] screen ${SCREEN_NAME} already exists" >&2
  exit 2
fi

echo "[launch] current GPU state before launch:"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
echo "[launch] current screen sessions:"
screen -ls || true

screen -dmS "${SCREEN_NAME}" bash -lc "
  set -euo pipefail
  cd '${PROJECT_DIR}'
  export CUDA_VISIBLE_DEVICES='${GPU_ID}'
  export HF_HOME='/data/oldhome/gwj_sdc/zyh/tmp/hf_cache'
  export TRANSFORMERS_CACHE='/data/oldhome/gwj_sdc/zyh/tmp/hf_cache'
  echo '[launch] started at' \$(date)
  echo '[launch] gpu=${GPU_ID} screen=${SCREEN_NAME}'
  echo '[launch] python=${PYTHON_BIN}'
  echo '[launch] model=${MODEL_PATH}'
  echo '[launch] rollout=${ROLLOUT_PATH}'
  '${PYTHON_BIN}' scripts/diagnostics/analyze_summary_conditioned_gap.py \
    --model_path '${MODEL_PATH}' \
    --rollout_path '${ROLLOUT_PATH}' \
    --num_samples '${NUM_SAMPLES}' \
    --scan_limit 128 \
    --device cuda \
    --output_jsonl 'data/diagnostics/h4_summary_gap_smoke_${NUM_SAMPLES}.jsonl' \
    --summary_jsonl 'data/diagnostics/h4_summary_gap_smoke_summaries_${NUM_SAMPLES}.jsonl' \
    --report_md 'to_human/h4_summary_gap_smoke_report.md'
" > "${LOG_FILE}" 2>&1

echo "[launch] started screen ${SCREEN_NAME}"
echo "[launch] log ${LOG_FILE}"
