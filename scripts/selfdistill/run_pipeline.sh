#!/bin/bash
# Self-distillation pipeline controller
# Usage:
#   nohup bash run_pipeline.sh step1 > logs/selfdistill_step1.log 2>&1 &
#   nohup bash run_pipeline.sh step2 > logs/selfdistill_step2.log 2>&1 &
#   nohup bash run_pipeline.sh step3 > logs/selfdistill_step3.log 2>&1 &
#   nohup bash run_pipeline.sh expert_sft  > logs/selfdistill_expert_sft.log  2>&1 &
#   nohup bash run_pipeline.sh sd_sft      > logs/selfdistill_sd_sft.log      2>&1 &
#   nohup bash run_pipeline.sh expert_eval > logs/selfdistill_expert_eval.log 2>&1 &
#   nohup bash run_pipeline.sh sd_eval     > logs/selfdistill_sd_eval.log     2>&1 &
set -e

STAGE=${1:?"Usage: $0 <step1|step2|step3|expert_sft|sd_sft|expert_eval|sd_eval>"}
shift

source /home/gwj_sdc/zyh/ENTER/bin/activate
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
SCRIPTS=$PROJECT_DIR/scripts/selfdistill
mkdir -p $PROJECT_DIR/logs

echo "============================================================"
echo "[$(date)] Running selfdistill stage: $STAGE"
echo "============================================================"

case $STAGE in
  step1)
    echo ">>> Step 1: Sample data and prepare prompts"
    python3 $SCRIPTS/step1_prepare_data.py "$@"
    echo "[$(date)] Step 1 DONE."
    ;;

  step2)
    echo ">>> Step 2: vLLM offline inference (self-distillation)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    python3 $SCRIPTS/step2_run_inference.py \
        --tensor_parallel_size 1 \
        --gpu_memory_utilization 0.8 \
        --temperature 0.7 \
        --max_tokens 2048 \
        "$@"
    echo "[$(date)] Step 2 DONE."
    ;;

  step3)
    echo ">>> Step 3: Filter responses and build SFT parquets"
    python3 $SCRIPTS/step3_build_sft_data.py "$@"
    echo "[$(date)] Step 3 DONE."
    ;;

  expert_sft)
    echo ">>> Expert SFT training"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    bash $SCRIPTS/run_expert_sft.sh
    echo "[$(date)] Expert SFT DONE."
    ;;

  sd_sft)
    echo ">>> Self-distill SFT training"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    bash $SCRIPTS/run_selfdistill_sft.sh
    echo "[$(date)] Self-distill SFT DONE."
    ;;

  expert_eval)
    echo ">>> Evaluating Expert SFT checkpoint"
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $PROJECT_DIR/checkpoints/numina_expert_sft \
        numina_expert_sft
    echo "[$(date)] Expert eval DONE."
    ;;

  sd_eval)
    echo ">>> Evaluating Self-distill SFT checkpoint"
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $PROJECT_DIR/checkpoints/numina_selfdistill_sft \
        numina_selfdistill_sft
    echo "[$(date)] Self-distill eval DONE."
    ;;

  *)
    echo "Unknown stage: $STAGE"
    echo "Valid: step1 step2 step3 expert_sft sd_sft expert_eval sd_eval"
    exit 1
    ;;
esac
