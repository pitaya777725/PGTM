PYTHON_BIN="/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python"
PROJECT_DIR="/home/gwj_sdc/zyh/z_guided"
export CUDA_VISIBLE_DEVICES=3

RUN_NAME="pgtm_v2_600steps"
OUTPUT_DIR="${PROJECT_DIR}/checkpoints/${RUN_NAME}"
LOG_FILE="${PROJECT_DIR}/logs/${RUN_NAME}.log"

echo "[$(date)] Starting PGTM v2 @600 steps (len=512, bs=1, ga=8) on GPU 3" | tee "${LOG_FILE}"

"${PYTHON_BIN}" -u "${PROJECT_DIR}/train_opsd.py" \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  --max_steps 600 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --max_completion_length 512 \
  --max_prompt_length 1024 \
  --logging_steps 10 \
  --eval_steps 600 \
  --save_steps 600 \
  --pgtm_v2 \
  --pgtm_gap_metric abs_kl \
  --pgtm_weight_mode exp_saturate \
  --pgtm_tau 1.0 \
  --pgtm_loss_type pgtm \
  --seed 42 \
  --no_wandb \
  >> "${LOG_FILE}" 2>&1

echo "[$(date)] PGTM v2 @600 steps DONE" | tee -a "${LOG_FILE}"
