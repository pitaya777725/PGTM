#!/bin/bash
# Step 5: Evaluate model on math benchmarks using math_evaluation framework
# Activate env first: conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
set -ex
PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
EVAL_DIR=/home/gwj_sdc/zyh/GFT/DFT/math_evaluation

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# ========================================
# Arguments
# ========================================
MODEL_PATH=${1:-"$PROJECT_DIR/checkpoints/z_guided_sft_learnable"}
MODEL_PATH=$(realpath "$MODEL_PATH")
OUTPUT_NAME=${2:-"z_guided_sft"}
PROMPT_TYPE=${3:-"qwen-boxed"}
N_SAMPLING=${4:-1}
TEMPERATURE=${5:-0}

# Find the latest checkpoint if directory
if [ -d "$MODEL_PATH" ] && [ ! -f "$MODEL_PATH/config.json" ]; then
    LATEST=$(find "$MODEL_PATH" -maxdepth 2 -type d -name "global_step_*" -print | awk -F'global_step_' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2-)
    if [ -n "$LATEST" ]; then
        MODEL_PATH="$LATEST"
    fi
fi

if [ -d "$MODEL_PATH" ] && [ ! -f "$MODEL_PATH/config.json" ] && [ -f "$MODEL_PATH/actor/huggingface/config.json" ]; then
    MODEL_PATH="$MODEL_PATH/actor/huggingface"
fi

if [ -f "$MODEL_PATH/config.json" ] && [ -d "$(dirname "$MODEL_PATH")/dist_ckpt" ]; then
    if ! compgen -G "$MODEL_PATH/*.safetensors" > /dev/null && ! compgen -G "$MODEL_PATH/pytorch_model*.bin" > /dev/null; then
        ACTOR_DIR="$(dirname "$MODEL_PATH")"
        echo "[INFO] No HuggingFace weight file found under $MODEL_PATH, exporting from Megatron dist_ckpt..."
        python3 -m verl.model_merger merge \
            --backend megatron \
            --tie-word-embedding \
            --local_dir "$ACTOR_DIR" \
            --target_dir "$MODEL_PATH"
    fi
fi

OUTPUT_DIR=$PROJECT_DIR/eval_results/${OUTPUT_NAME}

echo "=========================================="
echo "Step 5: Evaluation"
echo "Model: $MODEL_PATH"
echo "Output: $OUTPUT_DIR"
echo "=========================================="

cd $EVAL_DIR

# In-domain benchmarks
DATA_NAME="gsm8k,math"
TOKENIZERS_PARALLELISM=false \
python3 -u math_eval.py \
    --model_name_or_path ${MODEL_PATH} \
    --data_name ${DATA_NAME} \
    --output_dir ${OUTPUT_DIR} \
    --split test \
    --prompt_type ${PROMPT_TYPE} \
    --num_test_sample -1 \
    --seed 0 \
    --temperature ${TEMPERATURE} \
    --n_sampling ${N_SAMPLING} \
    --top_p 1 \
    --start 0 \
    --end -1 \
    --use_vllm

# OOD generalization benchmarks
DATA_NAME="minerva_math,gaokao2023en,college_math,olympiadbench"
TOKENIZERS_PARALLELISM=false \
python3 -u math_eval.py \
    --model_name_or_path ${MODEL_PATH} \
    --data_name ${DATA_NAME} \
    --output_dir ${OUTPUT_DIR} \
    --split test \
    --prompt_type ${PROMPT_TYPE} \
    --num_test_sample -1 \
    --seed 0 \
    --temperature ${TEMPERATURE} \
    --n_sampling ${N_SAMPLING} \
    --top_p 1 \
    --start 0 \
    --end -1 \
    --use_vllm

echo ""
echo "[DONE] Evaluation complete. Results at $OUTPUT_DIR/"
