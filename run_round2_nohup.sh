#!/bin/bash
# Round-2 full pipeline (sequential).
# Usage:
#   nohup bash run_round2_nohup.sh > round2_train.log 2>&1 &
set -e

source /home/gwj_sdc/zyh/ENTER/bin/activate
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
SCRIPTS=$PROJECT_DIR/scripts/round2

echo "============================================================"
echo "[$(date)] Round-2 START"
echo "============================================================"

echo "[$(date)] Step 1b: Recompute Z scores (Round-1 GRPO scorer)"
bash $SCRIPTS/step1b_compute_z_r2.sh
echo "[$(date)] Step 1b DONE."

echo "[$(date)] Step 2b: Re-split buckets by Round-2 Z"
bash $SCRIPTS/step2b_split_buckets_r2.sh
echo "[$(date)] Step 2b DONE."

echo "[$(date)] Step 3b: SFT on Round-2 Learnable"
bash $SCRIPTS/step3b_sft_r2.sh
echo "[$(date)] Step 3b DONE."

echo "[$(date)] Step 4b: GRPO on Round-2 Hard"
bash $SCRIPTS/step4b_grpo_r2.sh
echo "[$(date)] Step 4b DONE."

echo "============================================================"
echo "[$(date)] Round-2 ALL STEPS COMPLETE."
echo "============================================================"
