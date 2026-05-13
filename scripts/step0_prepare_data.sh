#!/bin/bash
# Step 0: Convert raw jsonl to verl-compatible parquet format
set -e

CONDA_ENV=/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
DATA_DIR=/home/gwj_sdc/zyh/GFT/DFT/math_evaluation/data

echo "=========================================="
echo "Step 0: Prepare Data"
echo "=========================================="

conda run -p $CONDA_ENV --no-capture-output \
    python $PROJECT_DIR/prepare_data.py \
    --data_dir $DATA_DIR \
    --output_dir $PROJECT_DIR/data \
    --datasets gsm8k math

echo "[DONE] Step 0 complete."
