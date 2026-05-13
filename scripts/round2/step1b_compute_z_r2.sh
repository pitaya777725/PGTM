#!/bin/bash
# Step 1b (Round 2): Recompute Z scores using the Round-1 GRPO checkpoint.
# Outputs: data/round2/z_scores_r2.parquet
set -e

CONDA_ENV=/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
PROJECT_DIR=/home/gwj_sdc/zyh/z_guided

# Round-1 GRPO checkpoint, already merged to HF format by step5_eval.sh
MODEL_PATH=${MODEL_PATH:-"$PROJECT_DIR/checkpoints/z_guided_grpo_hard_hf/global_step_90"}

OUT_DIR=$PROJECT_DIR/data/round2
mkdir -p $OUT_DIR

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

echo "=========================================="
echo "Step 1b (Round 2): Recompute Z Scores"
echo "Scorer model: $MODEL_PATH"
echo "Output:       $OUT_DIR/z_scores_r2.parquet"
echo "=========================================="

if [ ! -f "$MODEL_PATH/config.json" ]; then
    echo "[ERROR] Round-1 HF checkpoint not found at $MODEL_PATH"
    echo "        Run scripts/step5_eval.sh against the Megatron ckpt first to trigger HF merge,"
    echo "        or run: python3 -m verl.model_merger merge --backend megatron --tie-word-embedding \\"
    echo "                 --local_dir <actor_dir> --target_dir <actor_dir>/huggingface"
    exit 1
fi

conda run -p $CONDA_ENV --no-capture-output \
    python $PROJECT_DIR/compute_z_scores.py \
    --model_path $MODEL_PATH \
    --data_path $PROJECT_DIR/data/train_all.parquet \
    --output_path $OUT_DIR/z_scores_r2.parquet \
    --batch_size 8 \
    --max_length 2048 \
    --tau_low 0.3 \
    --tau_high 0.9 \
    --num_passes 3 \
    --device cuda:0

echo "[DONE] Step 1b complete."
