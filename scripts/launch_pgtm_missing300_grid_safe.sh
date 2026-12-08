#!/bin/bash
# Safe resume queue for the four missing 300-step schedule-grid cells.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
QUEUE_SCRIPT="${PROJECT_DIR}/scripts/launch_pgtm_schedule_multiseed_grid_queue_gpu2.sh"

export PROJECT_DIR
export PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
export GPU_ID="${GPU_ID:-2}"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/data/oldhome/gwj_sdc/zyh/pgtm_schedule_grid_checkpoints}"
export PHASE_A_SEEDS=""
export GRID_SEED="${GRID_SEED:-42}"
export GRID_STEPS="${GRID_STEPS:-300}"
export GRID_EARLY_OFF_STEPS="${GRID_EARLY_OFF_STEPS:-150}"

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/data/oldhome/gwj_sdc/zyh/tmp/pgtm_runtime_cache/xdg}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/data/oldhome/gwj_sdc/zyh/tmp/pgtm_runtime_cache/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/data/oldhome/gwj_sdc/zyh/tmp/pgtm_runtime_cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/data/oldhome/gwj_sdc/zyh/tmp/pgtm_runtime_cache/triton}"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/eval_results" "${CHECKPOINT_ROOT}" \
  "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

# Guard against CRLF scripts uploaded from Windows.
perl -pi -e 's/\r$//' "${PROJECT_DIR}/scripts/eval_model.sh" "${QUEUE_SCRIPT}"

run_cell() {
  local floor="$1"
  local schedule="$2"
  export GRID_FLOORS="${floor}"
  export GRID_SCHEDULES="${schedule}"
  echo "[$(date)] safe missing-grid cell floor=${floor} schedule=${schedule}"
  bash "${QUEUE_SCRIPT}"
}

run_cell "0.05" "cosine_decay"
run_cell "0.05" "early_then_off"
run_cell "0.10" "cosine_decay"
run_cell "0.10" "early_then_off"

echo "[$(date)] safe missing-grid queue done"
