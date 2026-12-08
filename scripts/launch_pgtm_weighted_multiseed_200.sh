#!/bin/bash
# Dry-run-first launcher for PGTM weighted 200-step multi-seed training.
#
# Example dry run:
#   PROJECT_DIR=/home/gwj_sdc/zyh/z_guided bash scripts/launch_pgtm_weighted_multiseed_200.sh
#
# Execute on the training machine:
#   EXECUTE=1 GPU_IDS="2 3" SEEDS="43 44 45" \
#   PROJECT_DIR=/home/gwj_sdc/zyh/z_guided \
#   bash scripts/launch_pgtm_weighted_multiseed_200.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
SCRIPT="${PROJECT_DIR}/scripts/run_ablation.sh"
EXECUTE="${EXECUTE:-0}"
SEEDS="${SEEDS:-43 44 45}"
GPU_IDS="${GPU_IDS:-2 3}"
RUN_PREFIX="${RUN_PREFIX:-ablation_pgtm_weighted_seed}"
EXTRA_ARGS_BASE="${EXTRA_ARGS_BASE:---pgtm_v2 --pgtm_loss_type pgtm}"

if [ ! -f "${SCRIPT}" ]; then
  echo "[PGTMMultiSeed][ERROR] run_ablation.sh not found: ${SCRIPT}" >&2
  echo "Set PROJECT_DIR to the repository path on the training machine." >&2
  exit 2
fi

read -r -a seed_array <<< "${SEEDS}"
read -r -a gpu_array <<< "${GPU_IDS}"
if [ "${#gpu_array[@]}" -eq 0 ]; then
  echo "[PGTMMultiSeed][ERROR] GPU_IDS is empty." >&2
  exit 2
fi

echo "[PGTMMultiSeed] project: ${PROJECT_DIR}"
echo "[PGTMMultiSeed] python: ${PYTHON_BIN}"
echo "[PGTMMultiSeed] seeds: ${SEEDS}"
echo "[PGTMMultiSeed] gpu cycle: ${GPU_IDS}"
echo "[PGTMMultiSeed] execute: ${EXECUTE}"
echo ""

for i in "${!seed_array[@]}"; do
  seed="${seed_array[$i]}"
  gpu="${gpu_array[$((i % ${#gpu_array[@]}))]}"
  run_name="${RUN_PREFIX}${seed}"
  extra_args="${EXTRA_ARGS_BASE} --seed ${seed}"

  echo "[PGTMMultiSeed] GPU ${gpu}: ${run_name}"
  echo "  PYTHON_BIN=${PYTHON_BIN} PROJECT_DIR=${PROJECT_DIR} bash ${SCRIPT} ${gpu} ${run_name} \"${extra_args}\""

  if [ "${EXECUTE}" = "1" ]; then
    screen -dmS "pb_${run_name}" bash -lc \
      "PYTHON_BIN='${PYTHON_BIN}' PROJECT_DIR='${PROJECT_DIR}' bash '${SCRIPT}' '${gpu}' '${run_name}' '${extra_args}'"
  fi
done

echo ""
if [ "${EXECUTE}" = "1" ]; then
  echo "[PGTMMultiSeed] launched. Monitor:"
  echo "  screen -ls"
  echo "  tail -f ${PROJECT_DIR}/logs/${RUN_PREFIX}*.log"
else
  echo "[PGTMMultiSeed] dry-run only. Re-run with EXECUTE=1 to launch."
fi
