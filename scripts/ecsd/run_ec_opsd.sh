#!/bin/bash
# EC-OPSD training on NuminaMath.
# Prerequisites: run_gen_rollouts.sh must have completed.

set -e
PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B
DATA_DIR=$PROJECT_DIR/data/numina_hint
ROLLOUT_DIR=$PROJECT_DIR/intermediate/numina_rollouts
OUTPUT_DIR=$PROJECT_DIR/checkpoints/numina_ec_opsd

source /home/gwj_sdc/zyh/ENTER/etc/profile.d/conda.sh
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
mkdir -p /data/tmp && export TMPDIR=/data/tmp

mkdir -p $PROJECT_DIR/logs

echo "============================================================"
echo "[$(date)] EC-OPSD Training — NuminaMath (error-conditioned)"
echo "  Model:    $MODEL_PATH"
echo "  Rollouts: $ROLLOUT_DIR"
echo "  Output:   $OUTPUT_DIR"
echo "  GPU:      $CUDA_VISIBLE_DEVICES"
echo "============================================================"

python -u $PROJECT_DIR/train_ec_opsd.py \
    --model_path  $MODEL_PATH \
    --data_dir    $DATA_DIR \
    --rollout_dir $ROLLOUT_DIR \
    --output_dir  $OUTPUT_DIR \
    --num_train_epochs          1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --learning_rate             5e-6 \
    --warmup_ratio              0.05 \
    --max_grad_norm             0.1 \
    --max_completion_length     1024 \
    --max_prompt_length         1024 \
    --max_error_tokens          300 \
    --temperature               1.0 \
    --top_p                     0.95 \
    --top_k                     20 \
    --beta                      0.5 \
    --jsd_token_clip            0.05 \
    --save_steps                50 \
    --logging_steps             1 \
    --eval_steps                50 \
    --seed                      42 \
    --no_wandb \
    --run_name "numina_ec_opsd_1.5b-$(date +%Y%m%d-%H%M%S)"

echo ""
echo "[$(date)] EC-OPSD training DONE."
echo ""
echo "Evaluate with:"
echo "  CUDA_VISIBLE_DEVICES=3 bash $PROJECT_DIR/scripts/step5_eval.sh \\"
echo "    $OUTPUT_DIR/best numina_ec_opsd"
