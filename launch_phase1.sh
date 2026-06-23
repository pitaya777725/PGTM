#!/bin/bash
# Phase 1 Launcher: PGTM on GPU2 + Baseline JSD on GPU3
set -euo pipefail

PROJECT_DIR="/home/gwj_sdc/zyh/z_guided"

# Kill any existing experiments first
echo "[$(date)] Killing old experiments..."
pkill -f "pgtm_v2_phase1" 2>/dev/null || true
pkill -f "baseline_jsd_phase1" 2>/dev/null || true
sleep 2

# Launch PGTM on GPU 2
echo "[$(date)] Launching PGTM v2 Phase 1 on GPU 2..."
screen -dmS pgtm_phase1
screen -S pgtm_phase1 -X stuff "cd ${PROJECT_DIR} && export CUDA_VISIBLE_DEVICES=2 && bash run_pgtm_v2_phase1.sh
"

# Launch Baseline JSD on GPU 3
echo "[$(date)] Launching Baseline JSD Phase 1 on GPU 3..."
screen -dmS baseline_phase1
screen -S baseline_phase1 -X stuff "cd ${PROJECT_DIR} && export CUDA_VISIBLE_DEVICES=3 && bash run_baseline_jsd_phase1.sh
"

echo "[$(date)] Both experiments launched!"
echo "  PGTM:    screen -r pgtm_phase1    | tail -f ${PROJECT_DIR}/logs/pgtm_v2_phase1.log"
echo "  Baseline: screen -r baseline_phase1 | tail -f ${PROJECT_DIR}/logs/baseline_jsd_phase1.log"
echo "  Monitor: watch -n 60 nvidia-smi --query-gpu=index,memory.used --format=csv,noheader"