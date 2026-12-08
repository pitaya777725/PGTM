#!/bin/bash
# Phase B scheduled/auxiliary PGTM ablations.
#
# Default mode is dry-run. Set EXECUTE=1 to launch with screen:
#   EXECUTE=1 PROJECT_DIR=/home/gwj_sdc/zyh/z_guided bash scripts/launch_scheduled_pgtm_ablations.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
SCRIPT="${PROJECT_DIR}/scripts/run_ablation.sh"
EXECUTE="${EXECUTE:-0}"

if [ ! -f "${SCRIPT}" ]; then
  echo "[SchedPGTM][ERROR] run_ablation.sh not found: ${SCRIPT}" >&2
  echo "Set PROJECT_DIR to the repository path on the training machine." >&2
  exit 2
fi

RUNS=(
  "2 ablation_sched_pgtm_linear_aux --pgtm_v2 --pgtm_loss_type combined --pgtm_weight_jsd 1.0 --pgtm_weight 1.0 --pgtm_schedule linear_decay --pgtm_schedule_steps 200 --pgtm_weight_end 0.0"
  "3 ablation_sched_pgtm_early_aux --pgtm_v2 --pgtm_loss_type combined --pgtm_weight_jsd 1.0 --pgtm_weight 1.0 --pgtm_schedule early_then_off --pgtm_schedule_steps 100 --pgtm_weight_end 0.0"
)

echo "[SchedPGTM] project: ${PROJECT_DIR}"
echo "[SchedPGTM] python: ${PYTHON_BIN}"
echo "[SchedPGTM] execute: ${EXECUTE}"
echo ""

for spec in "${RUNS[@]}"; do
  GPU_ID="$(echo "${spec}" | awk '{print $1}')"
  RUN_NAME="$(echo "${spec}" | awk '{print $2}')"
  EXTRA_ARGS="$(echo "${spec}" | cut -d' ' -f3-)"

  echo "[SchedPGTM] GPU ${GPU_ID}: ${RUN_NAME}"
  echo "  PYTHON_BIN=${PYTHON_BIN} PROJECT_DIR=${PROJECT_DIR} bash ${SCRIPT} ${GPU_ID} ${RUN_NAME} \"${EXTRA_ARGS}\""

  if [ "${EXECUTE}" = "1" ]; then
    screen -dmS "pb_${RUN_NAME}" bash -lc \
      "PYTHON_BIN='${PYTHON_BIN}' PROJECT_DIR='${PROJECT_DIR}' bash '${SCRIPT}' '${GPU_ID}' '${RUN_NAME}' '${EXTRA_ARGS}'"
  fi
done

echo ""
if [ "${EXECUTE}" = "1" ]; then
  echo "[SchedPGTM] launched. Monitor:"
  echo "  screen -ls"
  echo "  tail -f ${PROJECT_DIR}/logs/ablation_sched_pgtm_*.log"
else
  echo "[SchedPGTM] dry-run only. Re-run with EXECUTE=1 to launch."
fi

