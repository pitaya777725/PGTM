#!/bin/bash
# Step 1: Compute Z scores for all training samples
set -e

CONDA_ENV=/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B

export CUDA_VISIBLE_DEVICES=0

echo "=========================================="
echo "Step 1: Compute Z Scores"
echo "=========================================="

conda run -p $CONDA_ENV --no-capture-output \
    python $PROJECT_DIR/compute_z_scores.py \
    --model_path $MODEL_PATH \
    --data_path $PROJECT_DIR/data/train_all.parquet \
    --output_path $PROJECT_DIR/data/z_scores.parquet \
    --batch_size 8 \
    --max_length 2048 \
    --tau_low 0.3 \
    --tau_high 0.9 \
    --num_passes 3 \
    --device cuda:0

echo "[DONE] Step 1 complete."
