#!/bin/bash
# Evaluate all models in parallel on 4 GPUs
set -euo pipefail
PROJECT_DIR="/home/gwj_sdc/zyh/z_guided"
EVAL_SCRIPT="${PROJECT_DIR}/scripts/eval_model.sh"

echo "[$(date)] Starting Phase 1 evaluation on 4 GPUs"
echo ""

# GPU 0 (A800): PGTM v2 Phase 1 best
echo "Launching PGTM v2 Phase 1 on GPU 0..."
screen -dmS eval_pgtm bash "${EVAL_SCRIPT}" 0 \
  "${PROJECT_DIR}/checkpoints/pgtm_v2_phase1/best" \
  "pgtm_v2_phase1"

# GPU 1 (A800): Baseline JSD Phase 1 best
echo "Launching Baseline JSD Phase 1 on GPU 1..."
screen -dmS eval_baseline_jsd bash "${EVAL_SCRIPT}" 1 \
  "${PROJECT_DIR}/checkpoints/baseline_jsd_phase1/best" \
  "baseline_jsd_phase1"

# GPU 2 (A6000): numina_opsd_baseline_gt_max1030 (key baseline)
echo "Launching Baseline GT max1030 on GPU 2..."
screen -dmS eval_baseline_gt bash "${EVAL_SCRIPT}" 2 \
  "${PROJECT_DIR}/checkpoints/numina_opsd_baseline_gt_max1030/best" \
  "numina_opsd_baseline_gt_max1030"

# GPU 3 (A6000): numina_opsd (original OPSD baseline)
echo "Launching Original OPSD on GPU 3..."
screen -dmS eval_opsd bash "${EVAL_SCRIPT}" 3 \
  "${PROJECT_DIR}/checkpoints/numina_opsd/best" \
  "numina_opsd"

echo ""
echo "[$(date)] All 4 evals launched!"
echo "  Monitor with: tail -f ${PROJECT_DIR}/logs/eval_{pgtm_v2_phase1,baseline_jsd_phase1,numina_opsd_baseline_gt_max1030,numina_opsd}.log"