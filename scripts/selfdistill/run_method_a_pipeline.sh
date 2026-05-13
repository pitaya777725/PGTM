#!/bin/bash
# Method A Pipeline: Hint-decoupled self-distillation.
#
# Design (from SELFDISTILL.md §6 Method A):
#   Stage A (already done in R5): vLLM generates solutions WITH expert CoT hint
#   Stage B (new):                vLLM generates solutions WITHOUT hint (standard eval prompt)
#   Filter:                       keep question only if Stage B also has ≥1 correct answer
#   SFT target:                   Stage A's high-quality answer (hint-guided)
#   SFT prompt:                   standard question (no hint) → matches eval exactly
#
# This removes hint-dependency which caused ~137 empty responses in R5.
#
# Stages:
#   step2b         - Build standard (no-hint) prompt files from R5 hint prompts
#   stage_b_infer  - Run Stage B vLLM inference without hint (n=5, temp=0.4)
#   step3a         - Two-stage filter → method_a_sd_sft_*.parquet
#   sd_sft         - SFT on Method A SD data
#   expert_sft     - SFT on matched expert CoT (control group)
#   sd_eval        - Evaluate Method A SD checkpoint
#   expert_eval    - Evaluate Method A Expert checkpoint
#
# Usage (run stages in order, each in its own nohup):
#   nohup bash scripts/selfdistill/run_method_a_pipeline.sh step2b      > logs/method_a_step2b.log 2>&1 &
#   nohup bash scripts/selfdistill/run_method_a_pipeline.sh stage_b_infer > logs/method_a_stageb.log 2>&1 &
#   nohup bash scripts/selfdistill/run_method_a_pipeline.sh step3a      > logs/method_a_step3a.log 2>&1 &
#   nohup bash scripts/selfdistill/run_method_a_pipeline.sh sd_sft      > logs/method_a_sd_sft.log 2>&1 &
#   nohup bash scripts/selfdistill/run_method_a_pipeline.sh expert_sft  > logs/method_a_expert_sft.log 2>&1 &
#   nohup bash scripts/selfdistill/run_method_a_pipeline.sh sd_eval     > logs/method_a_sd_eval.log 2>&1 &
#   nohup bash scripts/selfdistill/run_method_a_pipeline.sh expert_eval > logs/method_a_expert_eval.log 2>&1 &

set -e

STAGE=${1:?"Usage: $0 <step2b|stage_b_infer|step3a|sd_sft|expert_sft|sd_eval|expert_eval>"}
shift

cd /home/gwj_sdc/zyh
source /home/gwj_sdc/zyh/ENTER/etc/profile.d/conda.sh
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
SCRIPTS=$PROJECT_DIR/scripts/selfdistill
DATA_DIR=$PROJECT_DIR/data/numina_hint
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B
mkdir -p $PROJECT_DIR/logs

echo "============================================================"
echo "[$(date)] Running Method A stage: $STAGE"
echo "============================================================"

case $STAGE in
  step2b)
    echo ">>> Step 2b: Build standard (no-hint) prompts from R5 hint prompts"
    python3 $SCRIPTS/step2b_build_nohint_prompts.py \
        --input_dir $DATA_DIR \
        --output_dir $DATA_DIR \
        "$@"
    echo "[$(date)] Step 2b DONE."
    echo "Output: $DATA_DIR/selfdistill_nohint_prompts_{train,val}.jsonl"
    echo "Next: run stage_b_infer"
    ;;

  stage_b_infer)
    echo ">>> Stage B inference: generate solutions WITHOUT hint (n=5, temp=0.4)"
    echo "    These mirror exact eval conditions. Used to verify hint-independence."
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    python3 $SCRIPTS/step2_run_inference.py \
        --input_dir $DATA_DIR \
        --output_dir $DATA_DIR \
        --input_prefix selfdistill_nohint_prompts \
        --tensor_parallel_size 1 \
        --gpu_memory_utilization 0.85 \
        --temperature 0.4 \
        --max_tokens 2048 \
        --max_model_len 4096 \
        --n_samples 5 \
        --batch_size 64 \
        "$@"
    echo "[$(date)] Stage B inference DONE."
    echo "Output: $DATA_DIR/selfdistill_nohint_responses_rs_{train,val}.jsonl"
    ;;

  step3a)
    echo ">>> Step 3a: Two-stage filter → Method A SFT data"
    echo "    Keep: questions where Stage B (no-hint) also has ≥1 correct answer"
    echo "    Target: Stage A (hint-guided) high-quality answer"
    python3 $SCRIPTS/step3_build_sft_data_methodA.py \
        --data_dir $DATA_DIR \
        "$@"
    echo "[$(date)] Step 3a DONE."
    echo "Check $DATA_DIR/method_a_stats.json for dataset sizes before starting SFT."
    ;;

  sd_sft)
    echo ">>> Method A SD SFT"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    bash $SCRIPTS/run_method_a_sd_sft.sh
    echo "[$(date)] SD SFT DONE."
    ;;

  expert_sft)
    echo ">>> Method A Expert SFT (matched control)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    bash $SCRIPTS/run_method_a_expert_sft.sh
    echo "[$(date)] Expert SFT DONE."
    ;;

  sd_eval)
    echo ">>> Evaluating Method A SD SFT checkpoint"
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $PROJECT_DIR/checkpoints/numina_method_a_sd_sft \
        numina_method_a_sd_sft
    echo "[$(date)] SD eval DONE."
    ;;

  expert_eval)
    echo ">>> Evaluating Method A Expert SFT checkpoint"
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $PROJECT_DIR/checkpoints/numina_method_a_expert_sft \
        numina_method_a_expert_sft
    echo "[$(date)] Expert eval DONE."
    ;;

  *)
    echo "Unknown stage: $STAGE"
    echo "Valid stages: step2b | stage_b_infer | step3a | sd_sft | expert_sft | sd_eval | expert_eval"
    exit 1
    ;;
esac
