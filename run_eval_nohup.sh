#!/bin/bash
# Run all evaluations in background
source /home/gwj_sdc/zyh/ENTER/bin/activate
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

echo "[$(date)] Starting evaluations..."

# 1. Evaluate SFT checkpoint (Phase 1)
echo "[$(date)] Evaluating SFT checkpoint..."
bash /home/gwj_sdc/zyh/z_guided/scripts/step5_eval.sh \
    /home/gwj_sdc/zyh/z_guided/checkpoints/z_guided_sft_learnable/global_step_66 \
    z_guided_sft
echo "[$(date)] SFT evaluation done."

# 2. Evaluate GRPO final checkpoint (Phase 2, step 90)
echo "[$(date)] Evaluating GRPO step_90 checkpoint..."
bash /home/gwj_sdc/zyh/z_guided/scripts/step5_eval.sh \
    /home/gwj_sdc/zyh/z_guided/checkpoints/z_guided_grpo_hard_hf/global_step_90 \
    z_guided_grpo_step90
echo "[$(date)] GRPO step_90 evaluation done."

# 3. Evaluate base model for reference
echo "[$(date)] Evaluating base model..."
bash /home/gwj_sdc/zyh/z_guided/scripts/step5_eval.sh \
    /home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B \
    base_qwen25_math_1.5b
echo "[$(date)] Base model evaluation done."

echo "[$(date)] All evaluations complete!"
