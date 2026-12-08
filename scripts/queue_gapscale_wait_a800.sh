#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
PYTHON_BIN="${PYTHON_BIN:-/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python}"
LAUNCHER="${PROJECT_DIR}/scripts/launch_gapscale_dense_effbatch8_multiseed_200.sh"

for seed in 45; do
  while true; do
    selected=""
    for gpu in 0 1 2 3; do
      used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g="${gpu}" '$1 == g {print $2}')
      if [[ -n "${used}" && "${used}" -lt 1000 ]]; then
        selected="${gpu}"
        break
      fi
    done
    if [[ -n "${selected}" ]]; then
      run_log="${PROJECT_DIR}/logs/gapscale_s${seed}_queue.log"
      echo "[$(date)] Starting strict gap-scale seed ${seed} on free GPU ${selected}" | tee "${run_log}"
      GPU_ID="${selected}" SEED="${seed}" RUN_TAG=_chunked bash "${LAUNCHER}" >> "${run_log}" 2>&1
      echo "[$(date)] Finished strict gap-scale seed ${seed}" | tee -a "${run_log}"
      break
    fi
    echo "[$(date)] No free GPU for strict gap-scale seed ${seed}; retrying in 60s" >&2
    sleep 60
  done
done
