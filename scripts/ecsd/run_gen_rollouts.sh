#!/bin/bash
# Generate k=2 rollouts for all NuminaMath training questions.
# Output: intermediate/numina_rollouts/
# Runtime: ~30-60 min on A6000 with batch_size=8

set -e
PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B
DATA_PATH=$PROJECT_DIR/data/numina_hint/selfdistill_hint_prompts_train.jsonl
OUT_DIR=$PROJECT_DIR/intermediate/numina_rollouts

source /home/gwj_sdc/zyh/ENTER/etc/profile.d/conda.sh
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
export TOKENIZERS_PARALLELISM=false
mkdir -p /data/tmp && export TMPDIR=/data/tmp

mkdir -p $OUT_DIR
mkdir -p $PROJECT_DIR/logs

echo "============================================================"
echo "[$(date)] Generating rollouts for NuminaMath"
echo "  Model:  $MODEL_PATH"
echo "  Data:   $DATA_PATH"
echo "  Output: $OUT_DIR"
echo "============================================================"

python -u $PROJECT_DIR/gen_numina_rollouts.py \
    --model_path $MODEL_PATH \
    --data_path  $DATA_PATH \
    --out_dir    $OUT_DIR \
    --k          4 \
    --max_prompt_length 512 \
    --max_new_tokens    512 \
    --temperature 1.0 \
    --top_p       0.95

echo ""
echo "[$(date)] Rollout generation DONE → $OUT_DIR"
