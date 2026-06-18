#!/bin/bash
set -euo pipefail

PYTHON_BIN="/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python"
export CUDA_VISIBLE_DEVICES=3

"${PYTHON_BIN}" -u train_opsd.py \
  --output_dir checkpoints/numina_opsd_baseline_gt_max1030 \
  --run_name numina_opsd_baseline_gt_max1030 \
  --max_steps 1030 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --max_completion_length 1024 \
  --no_wandb \
  --seed 42 \
  > logs/opsd_baseline_gt_max1030.log 2>&1
