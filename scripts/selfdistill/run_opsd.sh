#!/bin/bash
# On-Policy Self-Distillation (OPSD) on NuminaMath
#
# Key difference from all previous offline SD experiments (R1-R5, Method A, Two-stage):
#   Offline SD: generate solutions → filter → SFT (NLL loss)
#               ↳ train/test prompt mismatch → hint dependency, empty responses
#               ↳ NLL optimizes P(token|context) → lazy-correct step compression
#
#   OPSD (this script): at every training step —
#     1. Student generates from clean [question] prompt (same as eval)
#     2. Teacher forward on [question + expert_cot + completion] → soft targets
#     3. JSD loss on completion tokens (distribution matching, not NLL)
#     ↳ No mismatch, no lazy-correct: distribution matching forces reasoning quality
#
# Comparison targets (from SELFDISTILL.md):
#   Expert SFT (R5):      avg 55.4%  (5035 questions, offline SFT)
#   Two-stage SD:         avg 54.9%  (711 questions, offline SFT)
#   Method A SD (1.5B):   avg 52.7%  (830 questions, offline SFT)
#
# Usage:
#   nohup bash scripts/selfdistill/run_opsd.sh > logs/opsd.log 2>&1 &
#   tail -f logs/opsd.log

set -e

cd /home/gwj_sdc/zyh
source /home/gwj_sdc/zyh/ENTER/etc/profile.d/conda.sh
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B
DATA_DIR=$PROJECT_DIR/data/numina_hint
OUTPUT_DIR=$PROJECT_DIR/checkpoints/numina_opsd

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true

mkdir -p $PROJECT_DIR/logs

echo "============================================================"
echo "[$(date)] OPSD Training — NuminaMath (on-policy)"
echo "  Model:  $MODEL_PATH"
echo "  Data:   $DATA_DIR"
echo "  Output: $OUTPUT_DIR"
echo "  GPU:    $CUDA_VISIBLE_DEVICES"
echo "============================================================"

python -u $PROJECT_DIR/train_opsd.py \
    --model_path $MODEL_PATH \
    --data_dir $DATA_DIR \
    --output_dir $OUTPUT_DIR \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --learning_rate 5e-6 \
    --warmup_ratio 0.05 \
    --max_grad_norm 0.1 \
    --max_completion_length 1024 \
    --max_prompt_length 1024 \
    --temperature 1.0 \
    --top_p 0.95 \
    --top_k 20 \
    --beta 0.5 \
    --jsd_token_clip 0.05 \
    --save_steps 50 \
    --logging_steps 1 \
    --eval_steps 50 \
    --seed 42 \
    --wandb_project z_guided_opsd \
    --run_name "numina_opsd_1.5b-$(date +%Y%m%d-%H%M%S)"

echo ""
echo "[$(date)] OPSD training DONE."
echo ""
echo "Evaluate with:"
echo "  CUDA_VISIBLE_DEVICES=3 bash $PROJECT_DIR/scripts/step5_eval.sh \\"
echo "    $OUTPUT_DIR/best numina_opsd"
