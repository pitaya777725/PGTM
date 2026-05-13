#!/bin/bash
# =============================================================================
# Phase 1: Full ECSD Training
# Prerequisites:
#   1. run_estimate_pass_rate.sh (pass rates)
#   2. run_trsft_warmup.sh (optional, but recommended)
# =============================================================================

set -e

# Use TrSFT checkpoint as starting model if available, otherwise base model
MODEL_PATH="/path/to/your/model"  # e.g., ./ecsd_output/trsft or /data0/shared/Qwen3-4B
PASS_RATE_FILE="./ecsd_output/pass_rates.json"
OUTPUT_DIR="./ecsd_output/ecsd_full"

python train_ecsd.py \
    --model_name_or_path $MODEL_PATH \
    --pass_rate_file $PASS_RATE_FILE \
    --output_dir $OUTPUT_DIR \
    --run_config "ecsd_qwen4b" \
    --learning_rate 5e-6 \
    --max_grad_norm 0.1 \
    --num_train_epochs 30 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --gradient_checkpointing \
    --max_completion_length 1024 \
    --max_length 20000 \
    --temperature 1.1 \
    --top_p 0.95 \
    --top_k 20 \
    --beta 0.5 \
    --jsd_token_clip 0.05 \
    --fixed_teacher \
    --use_peft \
    --lora_r 64 \
    --lora_alpha 128 \
    --rollout_k 8 \
    --pass_rate_update_freq 50 \
    --save_steps 25 \
    --logging_steps 2 \
    --use_vllm \
    --vllm_gpu_memory_utilization 0.6 \
    --vllm_tensor_parallel_size 1 \
    --wandb_project ECSD
