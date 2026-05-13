#!/bin/bash
# Run a single baseline stage. Usage:
#   nohup bash run_baselines_nohup.sh b1_train  > baselines_b1_train.log 2>&1 &
#   nohup bash run_baselines_nohup.sh b1_eval   > baselines_b1_eval.log  2>&1 &
#   nohup bash run_baselines_nohup.sh b2_train  > baselines_b2_train.log 2>&1 &
#   nohup bash run_baselines_nohup.sh b2_eval   > baselines_b2_eval.log  2>&1 &
#   nohup bash run_baselines_nohup.sh b3_train  > baselines_b3_train.log 2>&1 &
#   nohup bash run_baselines_nohup.sh b3_eval   > baselines_b3_eval.log  2>&1 &
#   nohup bash run_baselines_nohup.sh b4_train  > baselines_b4_train.log 2>&1 &
#   nohup bash run_baselines_nohup.sh b4_eval   > baselines_b4_eval.log  2>&1 &
#   nohup bash run_baselines_nohup.sh eval_all  > baselines_eval_all.log 2>&1 &
set -e

# Save args BEFORE sourcing conda (activate consumes $1)
STAGE=${1:?"Usage: $0 <stage> (b1_train|b1_eval|b2_train|b2_eval|b3_train|b3_eval|b4_train|b4_eval|eval_all)"}
shift

source /home/gwj_sdc/zyh/ENTER/bin/activate
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
SCRIPTS=$PROJECT_DIR/scripts

echo "============================================================"
echo "[$(date)] Running stage: $STAGE"
echo "============================================================"

case $STAGE in
  b1_train)
    echo ">>> B1: Full SFT (all data)"
    bash $SCRIPTS/baselines/run_full_sft.sh
    echo "[$(date)] B1 train DONE."
    ;;

  b1_eval)
    echo ">>> B1: Evaluate Full SFT"
    bash $SCRIPTS/step5_eval.sh \
        $PROJECT_DIR/checkpoints/baseline_full_sft \
        baseline_full_sft
    echo "[$(date)] B1 eval DONE."
    ;;

  b2_train)
    echo ">>> B2: SFT→GRPO (all data)"
    bash $SCRIPTS/baselines/run_sft_then_grpo.sh
    echo "[$(date)] B2 train DONE."
    ;;

  b2_eval)
    echo ">>> B2: Evaluate SFT→GRPO"
    bash $SCRIPTS/step5_eval.sh \
        $PROJECT_DIR/checkpoints/baseline_sft_then_grpo \
        baseline_sft_then_grpo
    echo "[$(date)] B2 eval DONE."
    ;;

  b3_train)
    echo ">>> B3: Only GRPO (from base model)"
    bash $SCRIPTS/baselines/run_only_grpo.sh
    echo "[$(date)] B3 train DONE."
    ;;

  b3_eval)
    echo ">>> B3: Evaluate Only GRPO"
    bash $SCRIPTS/step5_eval.sh \
        $PROJECT_DIR/checkpoints/baseline_only_grpo \
        baseline_only_grpo
    echo "[$(date)] B3 eval DONE."
    ;;

  b4_train)
    echo ">>> B4: Random Split SFT+RL"
    bash $SCRIPTS/baselines/run_random_split_sft_rl.sh
    echo "[$(date)] B4 train DONE."
    ;;

  b4_eval)
    echo ">>> B4: Evaluate Random Split"
    bash $SCRIPTS/step5_eval.sh \
        /data/z_guided_checkpoints/baseline_random_grpo \
        baseline_random_split
    echo "[$(date)] B4 eval DONE."
    ;;

  eval_all)
    echo ">>> Evaluating all baselines sequentially"
    for b in b1_eval b2_eval b3_eval b4_eval; do
      echo "[$(date)] --- $b ---"
      bash $0 $b || echo "[WARN] $b failed"
    done
    echo "[$(date)] All evaluations DONE."
    ;;

  *)
    echo "Unknown stage: $STAGE"
    echo "Valid: b1_train b1_eval b2_train b2_eval b3_train b3_eval b4_train b4_eval eval_all"
    exit 1
    ;;
esac
