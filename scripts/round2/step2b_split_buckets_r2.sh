#!/bin/bash
# Step 2b (Round 2): Re-split data into Easy / Learnable / Hard using Round-1 Z scores.
# Outputs go to data/round2/
set -e

CONDA_ENV=/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
OUT_DIR=$PROJECT_DIR/data/round2

mkdir -p $OUT_DIR

echo "=========================================="
echo "Step 2b (Round 2): Re-split Buckets by Round-1 Z"
echo "Input Z:  $OUT_DIR/z_scores_r2.parquet"
echo "Out dir:  $OUT_DIR"
echo "=========================================="

conda run -p $CONDA_ENV --no-capture-output \
    python $PROJECT_DIR/split_buckets.py \
    --data_path $PROJECT_DIR/data/train_all.parquet \
    --z_scores_path $OUT_DIR/z_scores_r2.parquet \
    --output_dir $OUT_DIR \
    --p_easy 30 \
    --p_hard 70 \
    --val_ratio 0.05 \
    --seed 42

# split_buckets.py writes files with fixed names (sft_learnable_train.parquet, ...)
# under --output_dir, so the round2 files end up at data/round2/sft_learnable_train.parquet etc.
echo "[DONE] Step 2b complete. Round-2 bucket files under $OUT_DIR/"
