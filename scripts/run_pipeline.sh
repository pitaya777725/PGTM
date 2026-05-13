#!/bin/bash
# Master pipeline: Z-guided SFT + RL
# Runs all steps sequentially.
# You can also run each step individually.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "============================================================"
echo " Z-Guided SFT+RL Pipeline"
echo " Script directory: $SCRIPT_DIR"
echo "============================================================"

# Step 0: Prepare data (jsonl -> parquet)
echo ""
echo ">>> Step 0: Prepare Data"
bash $SCRIPT_DIR/step0_prepare_data.sh

# Step 1: Compute Z scores
echo ""
echo ">>> Step 1: Compute Z Scores"
bash $SCRIPT_DIR/step1_compute_z.sh

# Step 2: Split into buckets
echo ""
echo ">>> Step 2: Split Buckets"
bash $SCRIPT_DIR/step2_split_buckets.sh

# Step 3: SFT on Learnable bucket
echo ""
echo ">>> Step 3: SFT on Learnable"
bash $SCRIPT_DIR/step3_sft_learnable.sh

# Step 4: GRPO on Hard bucket
echo ""
echo ">>> Step 4: GRPO on Hard"
bash $SCRIPT_DIR/step4_grpo_hard.sh

# Step 5: Evaluate
echo ""
echo ">>> Step 5: Evaluate"
# Evaluate SFT checkpoint
bash $SCRIPT_DIR/step5_eval.sh \
    "/home/gwj_sdc/zyh/z_guided/checkpoints/z_guided_sft_learnable" \
    "z_guided_sft"

# Evaluate GRPO checkpoint
bash $SCRIPT_DIR/step5_eval.sh \
    "/home/gwj_sdc/zyh/z_guided/checkpoints/z_guided_grpo_hard" \
    "z_guided_grpo"

echo ""
echo "============================================================"
echo " Pipeline Complete!"
echo "============================================================"
