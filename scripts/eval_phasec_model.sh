#!/bin/bash
# Evaluate a Phase C run with the existing math evaluation wrapper.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
GPU_ID="${GPU_ID:-0}"
RUN_NAME="${RUN_NAME:?Set RUN_NAME, e.g. phasec_pgtm_weighted}"
CKPT_PATH="${CKPT_PATH:-${PROJECT_DIR}/checkpoints/${RUN_NAME}/best}"
OUTPUT_NAME="${OUTPUT_NAME:-${RUN_NAME}}"
EVAL_SCRIPT="${PROJECT_DIR}/scripts/eval_model.sh"

if [ ! -f "${EVAL_SCRIPT}" ]; then
  echo "[PhaseC][ERROR] eval_model.sh not found: ${EVAL_SCRIPT}" >&2
  exit 2
fi

if [ ! -e "${CKPT_PATH}" ]; then
  echo "[PhaseC][ERROR] checkpoint path not found: ${CKPT_PATH}" >&2
  echo "Set CKPT_PATH=/path/to/checkpoint if best/ is not present." >&2
  exit 2
fi

bash "${EVAL_SCRIPT}" "${GPU_ID}" "${CKPT_PATH}" "${OUTPUT_NAME}"
