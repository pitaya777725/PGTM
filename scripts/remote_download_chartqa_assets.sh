#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_REPO="${MODEL_REPO:-HuggingFaceTB/SmolVLM2-500M-Video-Instruct}"
MODEL_DIR="${MODEL_DIR:-${PROJECT_DIR}/models/SmolVLM2-500M-Video-Instruct}"
CHARTQA_RAW_DIR="${CHARTQA_RAW_DIR:-${PROJECT_DIR}/data/chartqa/raw_hf}"
CHARTQA_EXTRACT_DIR="${CHARTQA_EXTRACT_DIR:-${PROJECT_DIR}/data/chartqa/full}"
TIMEOUT="${TIMEOUT:-300}"
MAX_WORKERS="${MAX_WORKERS:-1}"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/models" "${PROJECT_DIR}/data/chartqa"

cd "${PROJECT_DIR}"

export HF_HUB_DOWNLOAD_TIMEOUT="${TIMEOUT}"
export HF_HUB_ETAG_TIMEOUT="${TIMEOUT}"

"${PYTHON_BIN}" scripts/download_chartqa_assets.py \
  --model_repo "${MODEL_REPO}" \
  --model_dir "${MODEL_DIR}" \
  --chartqa_raw_dir "${CHARTQA_RAW_DIR}" \
  --chartqa_extract_dir "${CHARTQA_EXTRACT_DIR}" \
  --timeout "${TIMEOUT}" \
  --max_workers "${MAX_WORKERS}"

echo "[ok] downloaded assets"
echo "model_dir=${MODEL_DIR}"
echo "chartqa_raw_dir=${CHARTQA_RAW_DIR}"
echo "chartqa_extract_dir=${CHARTQA_EXTRACT_DIR}"
