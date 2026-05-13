#!/bin/bash
# Method A 7B Pipeline: Same design as Method A but using Qwen2.5-Math-7B.
#
# Hypothesis: 1.5B may be too weak to internalize expert solutions.
# 7B has more capacity → SD solutions should better capture mathematical reasoning.
#
# Stages:
#   stage_a_infer  - Stage A: 7B generates solutions WITH expert hint (n=12, temp=0.6)
#   stage_b_infer  - Stage B: 7B generates WITHOUT hint (n=5, temp=0.4) for reproducibility gate
#   step3a         - Two-stage filter → method_a_7b_sd_sft_*.parquet
#   sd_sft         - SFT on Method A 7B SD data (LoRA rank=32)
#   expert_sft     - SFT on matched expert CoT (LoRA rank=32, control)
#   sd_eval        - Evaluate Method A 7B SD checkpoint
#   expert_eval    - Evaluate Method A 7B Expert checkpoint
#
# Usage (run stages in order):
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/selfdistill/run_method_a_pipeline_7b.sh stage_a_infer > logs/method_a_7b_stagea.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/selfdistill/run_method_a_pipeline_7b.sh stage_b_infer > logs/method_a_7b_stageb.log 2>&1 &
#   nohup bash scripts/selfdistill/run_method_a_pipeline_7b.sh step3a      > logs/method_a_7b_step3a.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/selfdistill/run_method_a_pipeline_7b.sh sd_sft      > logs/method_a_7b_sd_sft.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/selfdistill/run_method_a_pipeline_7b.sh expert_sft  > logs/method_a_7b_expert_sft.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/selfdistill/run_method_a_pipeline_7b.sh sd_eval     > logs/method_a_7b_sd_eval.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/selfdistill/run_method_a_pipeline_7b.sh expert_eval > logs/method_a_7b_expert_eval.log 2>&1 &

set -e

STAGE=${1:?"Usage: $0 <stage_a_infer|stage_b_infer|step3a|sd_sft|expert_sft|sd_eval|expert_eval>"}
shift

cd /home/gwj_sdc/zyh
source /home/gwj_sdc/zyh/ENTER/etc/profile.d/conda.sh
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
SCRIPTS=$PROJECT_DIR/scripts/selfdistill
DATA_DIR=$PROJECT_DIR/data/numina_hint
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-7B
mkdir -p $PROJECT_DIR/logs

echo "============================================================"
echo "[$(date)] Running Method A 7B stage: $STAGE"
echo "============================================================"

case $STAGE in
  stage_a_infer)
    echo ">>> Stage A inference: 7B generates solutions WITH expert hint (n=12, temp=0.6)"
    echo "    Reuses same hint prompts as R5; output saved with '7b' suffix."
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    python3 $SCRIPTS/step2_run_inference.py \
        --model_path $MODEL_PATH \
        --input_dir $DATA_DIR \
        --output_dir $DATA_DIR \
        --input_prefix selfdistill_hint_prompts \
        --output_prefix selfdistill_hint_7b_responses \
        --tensor_parallel_size 1 \
        --gpu_memory_utilization 0.85 \
        --temperature 0.6 \
        --max_tokens 2048 \
        --max_model_len 4096 \
        --n_samples 12 \
        --batch_size 32 \
        "$@"
    echo "[$(date)] Stage A 7B inference DONE."
    echo "Output: $DATA_DIR/selfdistill_hint_7b_responses_rs_{train,val}.jsonl"
    echo "Next: run stage_b_infer"
    ;;

  stage_b_infer)
    echo ">>> Stage B inference: 7B generates WITHOUT hint (n=5, temp=0.4)"
    echo "    Standard eval conditions; verifies hint-independence."
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    python3 $SCRIPTS/step2_run_inference.py \
        --model_path $MODEL_PATH \
        --input_dir $DATA_DIR \
        --output_dir $DATA_DIR \
        --input_prefix selfdistill_nohint_prompts \
        --output_prefix selfdistill_nohint_7b_responses \
        --tensor_parallel_size 1 \
        --gpu_memory_utilization 0.85 \
        --temperature 0.4 \
        --max_tokens 2048 \
        --max_model_len 4096 \
        --n_samples 5 \
        --batch_size 64 \
        "$@"
    echo "[$(date)] Stage B 7B inference DONE."
    echo "Output: $DATA_DIR/selfdistill_nohint_7b_responses_rs_{train,val}.jsonl"
    echo "Next: run step3a"
    ;;

  step3a)
    echo ">>> Step 3a: Two-stage filter → Method A 7B SFT data"
    python3 $SCRIPTS/step3_build_sft_data_methodA.py \
        --data_dir $DATA_DIR \
        --model_suffix 7b \
        "$@"
    echo "[$(date)] Step 3a DONE."
    echo "Check $DATA_DIR/method_a_7b_stats.json for dataset sizes."
    ;;

  sd_sft)
    echo ">>> Method A 7B SD SFT (LoRA rank=32)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    bash $SCRIPTS/run_method_a_sd_sft_7b.sh
    echo "[$(date)] 7B SD SFT DONE."
    ;;

  expert_sft)
    echo ">>> Method A 7B Expert SFT (LoRA rank=32, matched control)"
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
    bash $SCRIPTS/run_method_a_expert_sft_7b.sh
    echo "[$(date)] 7B Expert SFT DONE."
    ;;

  sd_eval)
    echo ">>> Evaluating Method A 7B SD checkpoint"
    SD_ADAPTER=$PROJECT_DIR/checkpoints/numina_method_a_7b_sd_sft/global_step_24
    SD_MERGED=$PROJECT_DIR/checkpoints/numina_method_a_7b_sd_sft/merged_hf
    if [ ! -f "$SD_MERGED/config.json" ]; then
        echo "[INFO] Merging LoRA adapter into base model..."
        python3 $SCRIPTS/merge_lora_for_eval.py \
            --adapter_path $SD_ADAPTER \
            --output_path $SD_MERGED
    fi
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $SD_MERGED \
        numina_method_a_7b_sd_sft
    echo "[$(date)] 7B SD eval DONE."
    ;;

  expert_eval)
    echo ">>> Evaluating Method A 7B Expert checkpoint"
    EX_ADAPTER=$PROJECT_DIR/checkpoints/numina_method_a_7b_expert_sft/global_step_24
    EX_MERGED=$PROJECT_DIR/checkpoints/numina_method_a_7b_expert_sft/merged_hf
    if [ ! -f "$EX_MERGED/config.json" ]; then
        echo "[INFO] Merging LoRA adapter into base model..."
        python3 $SCRIPTS/merge_lora_for_eval.py \
            --adapter_path $EX_ADAPTER \
            --output_path $EX_MERGED
    fi
    bash $PROJECT_DIR/scripts/step5_eval.sh \
        $EX_MERGED \
        numina_method_a_7b_expert_sft
    echo "[$(date)] 7B Expert eval DONE."
    ;;

  *)
    echo "Unknown stage: $STAGE"
    echo "Valid stages: stage_a_infer | stage_b_infer | step3a | sd_sft | expert_sft | sd_eval | expert_eval"
    exit 1
    ;;
esac
