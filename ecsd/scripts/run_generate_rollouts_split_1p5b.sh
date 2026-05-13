#!/bin/bash
# Small-scale test: generate 8 rollouts and split by correctness
# Outputs are stored under ECSD/.

set -e

MODEL_PATH="/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B"
DATASET="/home/gwj_sdc/zyh/GFT/DFT/data/train_data/processed/train.parquet"
OUT_DIR="/home/gwj_sdc/zyh/ECSD/intermediate/rollouts_qwen25math_1p5b_k8"

# Small-scale range for quick validation (adjust st/en as needed)
ST=0
EN=256

python /home/gwj_sdc/zyh/ECSD/generate_rollouts_and_split.py \
  --model_path "$MODEL_PATH" \
  --dataset "$DATASET" \
  --out_dir "$OUT_DIR" \
  --gpus 1 \
  --sample_num 8 \
  --prompt_type qwen25-math-cot \
  --temperature 0.7 \
  --top_p 0.95 \
  --max_tokens 4096 \
  --batch_size 64 \
  --st $ST \
  --en $EN \
  --save_jsonl \
  --write_back_to_extra_info
