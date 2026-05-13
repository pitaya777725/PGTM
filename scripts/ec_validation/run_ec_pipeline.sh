#!/bin/bash
# EC Validation Pipeline
#
# Stages:
#   step1   - Extract hard questions + build experience summary prompts
#   step2   - Generate experience summaries via vLLM
#   step3   - Generate EC teacher solutions (conditioned on summary)
#   step4   - Build SFT parquet (EC + Expert-matched)
#   ec_sft  - SFT on EC data
#   expert_sft - SFT on Expert-Hard data (control)
#   ec_eval    - Evaluate EC-SFT checkpoint
#   expert_eval - Evaluate Expert-Hard-SFT checkpoint
#
# ---- Option B: partial questions (0 < pass@k < 1) ----
#   nohup bash scripts/ec_validation/run_ec_pipeline.sh step1b > logs/ec_step1b.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh step2b > logs/ec_step2b.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh step3b > logs/ec_step3b.log 2>&1 &
#   nohup bash scripts/ec_validation/run_ec_pipeline.sh step4b > logs/ec_step4b.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh ec_partial_sft > logs/ec_partial_sft.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh sd_partial_sft > logs/sd_partial_sft.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh expert_partial_sft > logs/expert_partial_sft.log 2>&1 &

# Usage:
#   nohup bash scripts/ec_validation/run_ec_pipeline.sh step1 > logs/ec_step1.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh step2 > logs/ec_step2.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh step3 > logs/ec_step3.log 2>&1 &
#   nohup bash scripts/ec_validation/run_ec_pipeline.sh step4 > logs/ec_step4.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh ec_sft > logs/ec_sft.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh expert_sft > logs/ec_expert_sft.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh ec_eval > logs/ec_eval.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/ec_validation/run_ec_pipeline.sh expert_eval > logs/ec_expert_eval.log 2>&1 &

set -e

STAGE=${1:?"Usage: $0 <step1|step2|step3|step4|ec_sft|expert_sft|ec_eval|expert_eval>"}
shift

cd /home/gwj_sdc/zyh
source /home/gwj_sdc/zyh/ENTER/etc/profile.d/conda.sh
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
SCRIPTS=$PROJECT_DIR/scripts/ec_validation
DATA_DIR=$PROJECT_DIR/data/ec_validation
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B
mkdir -p $PROJECT_DIR/logs $DATA_DIR

echo "============================================================"
echo "[$(date)] Running EC validation stage: $STAGE"
echo "============================================================"

case $STAGE in
  step1)
    echo ">>> Step 1: Extract hard questions + build EC prompts"
    python3 $SCRIPTS/step1_build_ec_prompts.py \
        --data_dir $PROJECT_DIR/data/numina_hint \
        --output_dir $DATA_DIR \
        --max_trajectories 2 \
        --max_chars 2000
    echo "[$(date)] Step 1 DONE."
    echo "Check $DATA_DIR/hard_questions_{train,val}.jsonl"
    ;;

  step2)
    echo ">>> Step 2: Generate experience summaries via vLLM"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    python3 $SCRIPTS/step2_generate_summaries.py \
        --model_path $MODEL_PATH \
        --data_dir $DATA_DIR \
        --splits train val \
        --temperature 0.3 \
        --max_tokens 512 \
        --max_model_len 4096 \
        --gpu_memory_utilization 0.85 \
        --batch_size 64
    echo "[$(date)] Step 2 DONE."
    ;;

  step3)
    echo ">>> Step 3: Generate EC teacher solutions (n=8, temp=0.6)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    python3 $SCRIPTS/step3_generate_ec_solutions.py \
        --model_path $MODEL_PATH \
        --data_dir $DATA_DIR \
        --splits train val \
        --temperature 0.6 \
        --n_samples 8 \
        --max_tokens 2048 \
        --max_model_len 4096 \
        --gpu_memory_utilization 0.85 \
        --batch_size 32
    echo "[$(date)] Step 3 DONE."
    ;;

  step4)
    echo ">>> Step 4: Build SFT parquet (EC + Expert-matched)"
    python3 $SCRIPTS/step4_build_sft_data.py \
        --data_dir $DATA_DIR
    echo "[$(date)] Step 4 DONE."
    echo "Check $DATA_DIR/ec_stats.json for dataset statistics."
    ;;

  ec_sft)
    echo ">>> EC-SFT training (verl FSDP, Qwen2.5-Math-1.5B full params)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    bash $SCRIPTS/run_ec_sft.sh ec $DATA_DIR
    echo "[$(date)] EC-SFT DONE."
    ;;

  expert_sft)
    echo ">>> Expert-Hard SFT training (same config, expert CoT target)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    bash $SCRIPTS/run_ec_sft.sh expert_hard $DATA_DIR
    echo "[$(date)] Expert-Hard SFT DONE."
    ;;

  ec_eval)
    echo ">>> Evaluating EC-SFT checkpoint"
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $PROJECT_DIR/checkpoints/ec_sft \
        ec_sft
    echo "[$(date)] EC eval DONE."
    ;;

  expert_eval)
    echo ">>> Evaluating Expert-Hard-SFT checkpoint"
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $PROJECT_DIR/checkpoints/expert_hard_sft \
        expert_hard_sft
    echo "[$(date)] Expert-Hard eval DONE."
    ;;

  # ---- Option B: partial questions ----

  step1b)
    echo ">>> Step 1b: Extract partial questions (0<pass@5<1) + build EC prompts"
    python3 $SCRIPTS/step1b_build_partial_ec_prompts.py \
        --data_dir $PROJECT_DIR/data/numina_hint \
        --output_dir $DATA_DIR \
        --max_trajectories 2 \
        --max_chars 2000
    echo "[$(date)] Step 1b DONE."
    ;;

  step2b)
    echo ">>> Step 2b: Generate experience summaries for partial questions"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    python3 $SCRIPTS/step2_generate_summaries.py \
        --model_path $MODEL_PATH \
        --data_dir $DATA_DIR \
        --splits train val \
        --temperature 0.3 \
        --max_tokens 512 \
        --max_model_len 4096 \
        --gpu_memory_utilization 0.85 \
        --batch_size 64 \
        --input_prefix partial_questions \
        --output_prefix experience_summaries_partial
    echo "[$(date)] Step 2b DONE."
    ;;

  step3b)
    echo ">>> Step 3b: Generate EC teacher solutions for partial questions (n=8)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    python3 $SCRIPTS/step3_generate_ec_solutions.py \
        --model_path $MODEL_PATH \
        --data_dir $DATA_DIR \
        --splits train val \
        --temperature 0.6 \
        --n_samples 8 \
        --max_tokens 2048 \
        --max_model_len 4096 \
        --gpu_memory_utilization 0.85 \
        --batch_size 32 \
        --input_prefix experience_summaries_partial \
        --output_suffix _partial
    echo "[$(date)] Step 3b DONE."
    ;;

  step4b)
    echo ">>> Step 4b: Build three-way SFT parquet (EC / SD / Expert)"
    python3 $SCRIPTS/step4b_build_sft_data_partial.py \
        --data_dir $DATA_DIR
    echo "[$(date)] Step 4b DONE."
    ;;

  ec_partial_sft)
    echo ">>> EC-Partial SFT training"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    bash $SCRIPTS/run_ec_sft.sh ec_partial $DATA_DIR
    echo "[$(date)] EC-Partial SFT DONE."
    ;;

  sd_partial_sft)
    echo ">>> SD-Partial SFT training (standard self-distillation target)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    bash $SCRIPTS/run_ec_sft.sh sd_partial $DATA_DIR
    echo "[$(date)] SD-Partial SFT DONE."
    ;;

  expert_partial_sft)
    echo ">>> Expert-Partial SFT training"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    bash $SCRIPTS/run_ec_sft.sh expert_partial $DATA_DIR
    echo "[$(date)] Expert-Partial SFT DONE."
    ;;

  *)
    echo "Unknown stage: $STAGE"
    exit 1
    ;;
esac
