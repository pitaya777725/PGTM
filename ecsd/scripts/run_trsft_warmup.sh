#!/bin/bash
# =============================================================================
# Phase 0: TrSFT Warm-up
# Prerequisites: run_estimate_pass_rate.sh must have been run first
# =============================================================================

set -e

MODEL_PATH="/path/to/your/model"  # e.g., /data0/shared/Qwen3-4B
PASS_RATE_FILE="./ecsd_output/pass_rates.json"
OUTPUT_DIR="./ecsd_output/trsft"

accelerate launch \
    --config_file configs/accelerate.yaml \
    --num_processes 4 \
    --gradient_accumulation_steps 2 \
    --main_process_port 12950 \
    train_trsft.py \
    --model_name_or_path $MODEL_PATH \
    --pass_rate_file $PASS_RATE_FILE \
    --alpha 0.2 \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --gradient_checkpointing \
    --output_dir $OUTPUT_DIR \
    --num_train_epochs 1 \
    --max_steps 200 \
    --max_length 16000 \
    --logging_steps 5 \
    --save_steps 50 \
    --attn_implementation flash_attention_2 \
    --torch_dtype bfloat16 \
    --use_peft \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
