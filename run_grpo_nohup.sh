#!/bin/bash
# Wrapper script to run GRPO training in background with nohup
# Usage: nohup bash run_grpo_nohup.sh > grpo_train.log 2>&1 &

source /home/gwj_sdc/zyh/ENTER/bin/activate
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

echo "[$(date)] Starting GRPO training..."
bash /home/gwj_sdc/zyh/z_guided/scripts/step4_grpo_hard.sh
echo "[$(date)] GRPO training finished with exit code $?"
