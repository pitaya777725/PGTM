#!/bin/bash
screen -dmS pgtm_phase0
screen -S pgtm_phase0 -X stuff "cd /home/gwj_sdc/zyh/z_guided && export CUDA_VISIBLE_DEVICES=3 && bash run_pgtm_v2_phase0.sh
"
echo "Launched"
