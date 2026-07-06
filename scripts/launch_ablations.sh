#!/bin/bash
PROJECT_DIR="/home/gwj_sdc/zyh/z_guided"
SCRIPT="${PROJECT_DIR}/scripts/run_ablation.sh"

echo "[$(date)] Launching 4 PGTM ablation experiments..."
echo ""

screen -dmS ab_pgtm_com bash "${SCRIPT}" 0 ablation_pgtm_combined \
  "--pgtm_v2 --pgtm_loss_type combined --pgtm_weight_jsd 0.5"
echo "  GPU 0: ablation_pgtm_combined (PGTM + JSD mixed)"

screen -dmS ab_pgtm_pure bash "${SCRIPT}" 1 ablation_pgtm_weighted \
  "--pgtm_v2 --pgtm_loss_type pgtm"
echo "  GPU 1: ablation_pgtm_weighted (pure weighted JSD)"

screen -dmS ab_antisigned bash "${SCRIPT}" 2 ablation_antisigned \
  "--use_antisigned"
echo "  GPU 2: ablation_antisigned (AntiSD)"

screen -dmS ab_baseline bash "${SCRIPT}" 3 ablation_baseline_jsd
echo "  GPU 3: ablation_baseline_jsd (control)"

echo ""
echo "Monitor:"
echo "  tail -f ${PROJECT_DIR}/logs/ablation_{pgtm_combined,pgtm_weighted,antisigned,baseline_jsd}.log"