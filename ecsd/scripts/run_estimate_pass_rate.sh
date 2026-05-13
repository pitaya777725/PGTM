#!/bin/bash
# =============================================================================
# Step 0: Estimate pass rates for the training dataset
# Run this BEFORE TrSFT warm-up or ECSD training
# =============================================================================

set -e

MODEL_PATH="/path/to/your/model"  # e.g., /data0/shared/Qwen3-4B
OUTPUT_FILE="./ecsd_output/pass_rates.json"

python estimate_pass_rate.py \
    --model_name_or_path $MODEL_PATH \
    --output_file $OUTPUT_FILE \
    --k 8 \
    --max_completion_length 16000 \
    --temperature 1.0 \
    --top_p 0.95 \
    --tensor_parallel_size 4 \
    --gpu_memory_utilization 0.85 \
    --batch_size 256
