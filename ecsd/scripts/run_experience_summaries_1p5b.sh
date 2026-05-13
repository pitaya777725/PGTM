#!/bin/bash
# Generate experience summaries for (all_wrong + partial) splits.
# Outputs are stored under ECSD/.

set -e

MODEL_PATH="/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B"
BASE_DIR="/home/gwj_sdc/zyh/ECSD/intermediate/rollouts_qwen25math_1p5b_k8"

ALL_WRONG_IN="$BASE_DIR/all_wrong.parquet"
PARTIAL_IN="$BASE_DIR/partial.parquet"

ALL_WRONG_OUT="$BASE_DIR/experience_all_wrong"
PARTIAL_OUT="$BASE_DIR/experience_partial"

python /home/gwj_sdc/zyh/ECSD/generate_experience_summaries.py \
  --model_path "$MODEL_PATH" \
  --input_parquet "$ALL_WRONG_IN" \
  --out_dir "$ALL_WRONG_OUT" \
  --gpus 1 \
  --batch_size 32 \
  --temperature 0.7 \
  --top_p 0.95 \
  --max_tokens 1024 \
  --max_error_trajectories 2 \
  --max_error_trajectory_tokens 512 \
  --min_summary_tokens 30 \
  --max_bleu4_overlap 0.5

python /home/gwj_sdc/zyh/ECSD/generate_experience_summaries.py \
  --model_path "$MODEL_PATH" \
  --input_parquet "$PARTIAL_IN" \
  --out_dir "$PARTIAL_OUT" \
  --gpus 1 \
  --batch_size 32 \
  --temperature 0.7 \
  --top_p 0.95 \
  --max_tokens 1024 \
  --max_error_trajectories 2 \
  --max_error_trajectory_tokens 512 \
  --min_summary_tokens 30 \
  --max_bleu4_overlap 0.5
