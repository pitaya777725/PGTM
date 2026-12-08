#!/bin/bash
# Phase B PGTM weight-normalization ablations.
#
# Default mode is dry-run. Set EXECUTE=1 to launch with screen:
#   EXECUTE=1 PROJECT_DIR=/home/gwj_sdc/zyh/z_guided bash scripts/launch_weight_norm_pgtm_ablations.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
SCRIPT="${PROJECT_DIR}/scripts/run_ablation.sh"
EXECUTE="${EXECUTE:-0}"

if [ ! -f "${SCRIPT}" ]; then
  echo "[WeightNormPGTM][ERROR] run_ablation.sh not found: ${SCRIPT}" >&2
  echo "Set PROJECT_DIR to the repository path on the training machine." >&2
  exit 2
fi

RUNS=(
  "2 ablation_pgtm_weighted_validmean --pgtm_v2 --pgtm_loss_type pgtm --pgtm_weight_norm valid_mean"
  "3 ablation_pgtm_combined_validmean --pgtm_v2 --pgtm_loss_type combined --pgtm_weight_jsd 0.5 --pgtm_weight_norm valid_mean"
)

echo "[WeightNormPGTM] project: ${PROJECT_DIR}"
echo "[WeightNormPGTM] python: ${PYTHON_BIN}"
echo "[WeightNormPGTM] execute: ${EXECUTE}"
echo ""

for spec in "${RUNS[@]}"; do
  GPU_ID="$(echo "${spec}" | awk '{print $1}')"
  RUN_NAME="$(echo "${spec}" | awk '{print $2}')"
  EXTRA_ARGS="$(echo "${spec}" | cut -d' ' -f3-)"

  echo "[WeightNormPGTM] GPU ${GPU_ID}: ${RUN_NAME}"
  echo "  PYTHON_BIN=${PYTHON_BIN} PROJECT_DIR=${PROJECT_DIR} bash ${SCRIPT} ${GPU_ID} ${RUN_NAME} \"${EXTRA_ARGS}\""

  if [ "${EXECUTE}" = "1" ]; then
    screen -dmS "pb_${RUN_NAME}" bash -lc \
      "PYTHON_BIN='${PYTHON_BIN}' PROJECT_DIR='${PROJECT_DIR}' bash '${SCRIPT}' '${GPU_ID}' '${RUN_NAME}' '${EXTRA_ARGS}'"
  fi
done

echo ""
if [ "${EXECUTE}" = "1" ]; then
  echo "[WeightNormPGTM] launched. Monitor:"
  echo "  screen -ls"
  echo "  tail -f ${PROJECT_DIR}/logs/ablation_pgtm_*validmean.log"
else
  echo "[WeightNormPGTM] dry-run only. Re-run with EXECUTE=1 to launch."
fi
