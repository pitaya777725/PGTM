#!/bin/bash
# Dry-run-first launcher for evaluating PGTM weighted 200-step multi-seed runs.
#
# Example:
#   EXECUTE=1 GPU_IDS="2 3" SEEDS="43 44 45" \
#   PROJECT_DIR=/home/gwj_sdc/zyh/z_guided \
#   bash scripts/launch_pgtm_weighted_multiseed_evals.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
SCRIPT="${PROJECT_DIR}/scripts/eval_model.sh"
EXECUTE="${EXECUTE:-0}"
SEEDS="${SEEDS:-43 44 45}"
GPU_IDS="${GPU_IDS:-2 3}"
RUN_PREFIX="${RUN_PREFIX:-ablation_pgtm_weighted_seed}"
CKPT_STEP="${CKPT_STEP:-global_step_200}"

if [ ! -f "${SCRIPT}" ]; then
  echo "[PGTMMultiSeedEval][ERROR] eval_model.sh not found: ${SCRIPT}" >&2
  echo "Set PROJECT_DIR to the repository path on the training machine." >&2
  exit 2
fi

read -r -a seed_array <<< "${SEEDS}"
read -r -a gpu_array <<< "${GPU_IDS}"
if [ "${#gpu_array[@]}" -eq 0 ]; then
  echo "[PGTMMultiSeedEval][ERROR] GPU_IDS is empty." >&2
  exit 2
fi

echo "[PGTMMultiSeedEval] project: ${PROJECT_DIR}"
echo "[PGTMMultiSeedEval] seeds: ${SEEDS}"
echo "[PGTMMultiSeedEval] gpu cycle: ${GPU_IDS}"
echo "[PGTMMultiSeedEval] checkpoint step: ${CKPT_STEP}"
echo "[PGTMMultiSeedEval] execute: ${EXECUTE}"
echo ""

for i in "${!seed_array[@]}"; do
  seed="${seed_array[$i]}"
  gpu="${gpu_array[$((i % ${#gpu_array[@]}))]}"
  run_name="${RUN_PREFIX}${seed}"
  ckpt_path="${PROJECT_DIR}/checkpoints/${run_name}/${CKPT_STEP}"

  echo "[PGTMMultiSeedEval] GPU ${gpu}: ${run_name}"
  echo "  bash ${SCRIPT} ${gpu} ${ckpt_path} ${run_name}"

  if [ "${EXECUTE}" = "1" ]; then
    if [ ! -d "${ckpt_path}" ]; then
      echo "[PGTMMultiSeedEval][ERROR] checkpoint missing: ${ckpt_path}" >&2
      exit 3
    fi
    screen -dmS "eval_${run_name}" bash -lc \
      "PROJECT_DIR='${PROJECT_DIR}' bash '${SCRIPT}' '${gpu}' '${ckpt_path}' '${run_name}'"
  fi
done

echo ""
if [ "${EXECUTE}" = "1" ]; then
  echo "[PGTMMultiSeedEval] launched. Monitor:"
  echo "  screen -ls"
  echo "  tail -f ${PROJECT_DIR}/logs/eval_${RUN_PREFIX}*.log"
else
  echo "[PGTMMultiSeedEval] dry-run only. Re-run with EXECUTE=1 after checkpoints exist."
fi
