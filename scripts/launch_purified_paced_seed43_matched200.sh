#!/bin/bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
GPU_ID="${GPU_ID:-0,1,2}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
DIFFICULTY_PATH="${DIFFICULTY_PATH:-${PROJECT_DIR}/data/numina_hint/selfdistill_nohint_difficulty_train.parquet}"

cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints"

echo "[$(date)] Starting Purified OPSD seed43"
bash "${PROJECT_DIR}/scripts/run_ablation.sh" "${GPU_ID}" \
  purified_opsd_seed43_matched200 \
  "--seed 43 --use_purified_opsd --purified_opsd_mode subtract --purification_lambda 1.0"

echo "[$(date)] Starting PACED PGTM seed43"
if [ ! -f "${DIFFICULTY_PATH}" ]; then
  echo "Missing difficulty file: ${DIFFICULTY_PATH}" >&2
  exit 3
fi
bash "${PROJECT_DIR}/scripts/run_ablation.sh" "${GPU_ID}" \
  paced_seed43_matched200 \
  "--seed 43 --pgtm_v2 --pgtm_loss_type pgtm --difficulty_path ${DIFFICULTY_PATH} --pgtm_sample_weighting paced --pgtm_sample_alpha 0.5 --pgtm_sample_beta 0.5 --pgtm_sample_eps 0.05 --pgtm_sample_missing one"

echo "[$(date)] Purified/PACED seed43 queue done"
