#!/bin/bash
# Effective-update batch-mean control for PGTM.
#
# Each job uses physical batch size 8 and gradient accumulation 1, so the
# `batch_mean` normalization in pgtm_loss_v2 is computed over the full
# optimizer update rather than over a smaller micro-batch.
#
# Default is a dry run. Launch remotely with:
#   EXECUTE=1 PROJECT_DIR=/home/gwj_sdc/zyh/z_guided \
#   bash scripts/launch_pgtm_batchmean_effective8_multiseed_200.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
SCRIPT="${PROJECT_DIR}/scripts/run_ablation.sh"
EXECUTE="${EXECUTE:-0}"

if [ ! -f "${SCRIPT}" ]; then
  echo "[BatchMean][ERROR] run_ablation.sh not found: ${SCRIPT}" >&2
  exit 2
fi

# Match the completed 200-step comparison seeds. GPU 2 has less memory than
# the A800s, but 48 GB is sufficient for Qwen2.5-Math-1.5B with this protocol.
RUNS=(
  "0 43 ablation_pgtm_weighted_batchmean_seed43_effbatch8_200"
  "1 44 ablation_pgtm_weighted_batchmean_seed44_effbatch8_200"
  "2 45 ablation_pgtm_weighted_batchmean_seed45_effbatch8_200"
)

for spec in "${RUNS[@]}"; do
  read -r GPU_ID SEED RUN_NAME <<< "${spec}"
  LOG_PATH="${PROJECT_DIR}/logs/${RUN_NAME}_train.jsonl"
  EXTRA_ARGS="--pgtm_v2 --pgtm_loss_type pgtm --pgtm_weight_norm batch_mean --seed ${SEED} --per_device_train_batch_size 8 --gradient_accumulation_steps 1 --pgtm_log_path ${LOG_PATH} --pgtm_log_every 1"

  echo "[BatchMean] GPU ${GPU_ID}, seed ${SEED}: ${RUN_NAME}"
  echo "  physical batch=8, accumulation=1, effective batch=8"

  if [ "${EXECUTE}" = "1" ]; then
    screen -dmS "pgtm_batchmean_s${SEED}" bash -lc \
      "PYTHON_BIN='${PYTHON_BIN}' PROJECT_DIR='${PROJECT_DIR}' bash '${SCRIPT}' '${GPU_ID}' '${RUN_NAME}' '${EXTRA_ARGS}'"
  fi
done

if [ "${EXECUTE}" = "1" ]; then
  echo "[BatchMean] launched. Verify with: screen -ls"
else
  echo "[BatchMean] dry run only. Re-run with EXECUTE=1 to launch."
fi
