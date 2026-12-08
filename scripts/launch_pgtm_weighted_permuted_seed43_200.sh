#!/bin/bash
# One-seed causal-position control for PGTM-weighted.
#
# This exactly retains the original 200-step PGTM-weighted physical protocol
# (batch=2, accumulation=4, effective batch=8).  It changes only the mapping
# from final PGTM weights to valid token positions within each completion.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-43}"
EXECUTE="${EXECUTE:-0}"
RUN_NAME="ablation_pgtm_weighted_permuted_seed${SEED}_matched200"
TRAIN_SCRIPT="${PROJECT_DIR}/scripts/run_ablation.sh"
EVAL_SCRIPT="${PROJECT_DIR}/scripts/eval_model.sh"
TRAIN_LOG="${PROJECT_DIR}/logs/${RUN_NAME}_train.jsonl"

if [[ ! -f "${TRAIN_SCRIPT}" || ! -f "${EVAL_SCRIPT}" ]]; then
  echo "[PGTM-permuted][ERROR] training or evaluation launcher is missing" >&2
  exit 2
fi

EXTRA_ARGS="--pgtm_v2 --pgtm_loss_type pgtm --pgtm_weight_norm none --pgtm_permute_weights_within_completion --seed ${SEED} --per_device_train_batch_size 2 --gradient_accumulation_steps 4 --pgtm_log_path ${TRAIN_LOG} --pgtm_log_every 1"

if [[ "${EXECUTE}" != "1" ]]; then
  echo "[PGTM-permuted] dry run only"
  echo "  seed=${SEED}; GPU=${GPU_ID}; run=${RUN_NAME}"
  echo "  protocol: batch=2, accumulation=4, effective batch=8"
  echo "  intervention: permute final weights within each completion only"
  exit 0
fi

echo "[$(date)] training ${RUN_NAME} on GPU ${GPU_ID}"
PYTHON_BIN="${PYTHON_BIN}" PROJECT_DIR="${PROJECT_DIR}" \
  bash "${TRAIN_SCRIPT}" "${GPU_ID}" "${RUN_NAME}" "${EXTRA_ARGS}"

echo "[$(date)] evaluating ${RUN_NAME} on GPU ${GPU_ID}"
PROJECT_DIR="${PROJECT_DIR}" bash "${EVAL_SCRIPT}" "${GPU_ID}" \
  "${PROJECT_DIR}/checkpoints/${RUN_NAME}/global_step_200" "${RUN_NAME}"

echo "[$(date)] DONE: ${RUN_NAME}"
