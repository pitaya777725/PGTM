#!/bin/bash
set -euo pipefail

PROJECT_DIR="/home/gwj_sdc/zyh/z_guided"
PYTHON_BIN="/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python"
SCREEN_NAME="p0_h1_gate_20260707"
LOG_FILE="${PROJECT_DIR}/logs/h1_gate_20260707.log"

MODEL_PATH="${PROJECT_DIR}/checkpoints/numina_opsd_baseline_gt_max1030/best"
DATA_PATH="${PROJECT_DIR}/data/numina_hint/selfdistill_hint_prompts_train.jsonl"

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
  export PROJECT_DIR='${PROJECT_DIR}'
  export PYTHON_BIN='${PYTHON_BIN}'
  export MODEL_PATH='${MODEL_PATH}'
  export DATA_PATH='${DATA_PATH}'
  export CUDA_VISIBLE_DEVICES=3
  export DEVICE=cuda
  export HF_HOME='/data/oldhome/gwj_sdc/zyh/tmp/hf_cache'
  export TRANSFORMERS_CACHE='/data/oldhome/gwj_sdc/zyh/tmp/hf_cache'
  export SMOKE_SAMPLES=4
  export FULL_SAMPLES=64
  export RUN_FULL=1
  echo '[launch] started at' \$(date)
  echo '[launch] gpu=3 screen=${SCREEN_NAME}'
  echo '[launch] python=${PYTHON_BIN}'
  echo '[launch] model=${MODEL_PATH}'
  echo '[launch] data=${DATA_PATH}'
  bash scripts/run_h1_gate.sh
" 2>&1 | tee "${LOG_FILE}"

echo "[launch] started screen ${SCREEN_NAME}"
echo "[launch] log ${LOG_FILE}"
