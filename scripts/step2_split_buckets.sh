#!/bin/bash
# Step 2: Split data into Easy / Learnable / Hard buckets
set -e

CONDA_ENV=/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
PROJECT_DIR=/home/gwj_sdc/zyh/z_guided

echo "=========================================="
echo "Step 2: Split Buckets by Z Score"
echo "=========================================="

conda run -p $CONDA_ENV --no-capture-output \
    python $PROJECT_DIR/split_buckets.py \
    --data_path $PROJECT_DIR/data/train_all.parquet \
    --z_scores_path $PROJECT_DIR/data/z_scores.parquet \
    --output_dir $PROJECT_DIR/data \
    --p_easy 30 \
    --p_hard 70 \
    --val_ratio 0.05 \
    --seed 42

echo "[DONE] Step 2 complete."
