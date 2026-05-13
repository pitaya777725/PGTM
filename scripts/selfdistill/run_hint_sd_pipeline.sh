#!/bin/bash
# Hint-based self-distillation pipeline controller
#
# Hypothesis: SFT on the model's own solution (generated while seeing expert CoT)
# is easier to fit than SFT on expert CoT directly, because it is on-policy.
#
# Usage (run each stage in sequence, logging to logs/):
#   nohup bash scripts/selfdistill/run_hint_sd_pipeline.sh step1 \
#       > logs/hint_sd_step1.log 2>&1 &
#   nohup bash scripts/selfdistill/run_hint_sd_pipeline.sh step2 \
#       > logs/hint_sd_step2.log 2>&1 &
#   nohup bash scripts/selfdistill/run_hint_sd_pipeline.sh step3 \
#       > logs/hint_sd_step3.log 2>&1 &
#   nohup bash scripts/selfdistill/run_hint_sd_pipeline.sh expert_sft \
#       > logs/hint_sd_expert_sft.log 2>&1 &
#   nohup bash scripts/selfdistill/run_hint_sd_pipeline.sh sd_sft \
#       > logs/hint_sd_sd_sft.log 2>&1 &
#   nohup bash scripts/selfdistill/run_hint_sd_pipeline.sh expert_eval \
#       > logs/hint_sd_expert_eval.log 2>&1 &
#   nohup bash scripts/selfdistill/run_hint_sd_pipeline.sh sd_eval \
#       > logs/hint_sd_sd_eval.log 2>&1 &
#
# Data flow:
#   step1 -> data/numina_hint/selfdistill_hint_prompts_{train,val}.jsonl
#         -> data/numina_hint/expert_hint_sft_{train,val}.parquet
#   step2 -> data/numina_hint/selfdistill_hint_responses_rs_{train,val}.jsonl
#   step3 -> data/numina_hint/selfdistill_hint_rs_sft_{train,val}.parquet   (SD training)
#         -> data/numina_hint/expert_hint_matched_sft_{train,val}.parquet   (matched expert)
#   expert_sft / sd_sft -> checkpoints/numina_hint_{expert,sd}_sft/
set -e

STAGE=${1:?"Usage: $0 <step1|step2|step3|expert_sft|sd_sft|expert_eval|sd_eval>"}
shift

cd /home/gwj_sdc/zyh
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
SCRIPTS=$PROJECT_DIR/scripts/selfdistill
DATA_DIR=$PROJECT_DIR/data/numina_hint
mkdir -p $PROJECT_DIR/logs

echo "============================================================"
echo "[$(date)] Running hint-SD stage: $STAGE"
echo "============================================================"

case $STAGE in
  step1)
    echo ">>> Step 1: Sample data and prepare hint prompts"
    python3 $SCRIPTS/step1_prepare_data_hint.py \
        --output_dir $DATA_DIR \
        "$@"
    echo "[$(date)] Step 1 DONE."
    ;;

  step2)
    echo ">>> Step 2: vLLM offline inference (model generates with expert hint)"
    echo "    n_samples=12, temp=0.6 to compensate for lower correct rate on hard problems"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    python3 $SCRIPTS/step2_run_inference.py \
        --input_dir $DATA_DIR \
        --output_dir $DATA_DIR \
        --input_prefix selfdistill_hint_prompts \
        --tensor_parallel_size 1 \
        --gpu_memory_utilization 0.85 \
        --temperature 0.6 \
        --max_tokens 2048 \
        --max_model_len 4096 \
        --n_samples 12 \
        "$@"
    echo "[$(date)] Step 2 DONE."
    ;;

  step3)
    echo ">>> Step 3: Filter responses, align with matched expert, build SFT parquets"
    python3 $SCRIPTS/step3_build_sft_data.py \
        --input_dir $DATA_DIR \
        --output_dir $DATA_DIR \
        --input_prefix selfdistill_hint_responses \
        --output_prefix hint_ \
        --rs \
        "$@"
    echo "[$(date)] Step 3 DONE."
    echo "Check data/numina_hint/ for dataset sizes before starting SFT."
    ;;

  expert_sft)
    echo ">>> Expert SFT training (hint-matched questions)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    bash $SCRIPTS/run_hint_expert_sft.sh
    echo "[$(date)] Expert SFT DONE."
    ;;

  sd_sft)
    echo ">>> Self-distill SFT training (hint-guided model restatements)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    bash $SCRIPTS/run_hint_sd_sft.sh
    echo "[$(date)] Self-distill SFT DONE."
    ;;

  expert_eval)
    echo ">>> Evaluating Hint-Expert SFT checkpoint"
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $PROJECT_DIR/checkpoints/numina_hint_expert_sft \
        numina_hint_expert_sft
    echo "[$(date)] Expert eval DONE."
    ;;

  sd_eval)
    echo ">>> Evaluating Hint Self-distill SFT checkpoint"
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $PROJECT_DIR/checkpoints/numina_hint_sd_sft \
        numina_hint_sd_sft
    echo "[$(date)] Self-distill eval DONE."
    ;;

  *)
    echo "Unknown stage: $STAGE"
    echo "Valid: step1 step2 step3 expert_sft sd_sft expert_eval sd_eval"
    exit 1
    ;;
esac
