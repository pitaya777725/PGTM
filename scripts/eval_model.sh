#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${1:?Need GPU index}
MODEL_PATH=${2:?Need model path}
OUTPUT_NAME=${3:?Need output name}
PROJECT_DIR="/home/gwj_sdc/zyh/z_guided"
EVAL_DIR="/home/gwj_sdc/zyh/GFT/DFT/math_evaluation"
LOG_FILE="${PROJECT_DIR}/logs/eval_${OUTPUT_NAME}.log"
conda_path="/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT"
source /home/gwj_sdc/zyh/ENTER/etc/profile.d/conda.sh
conda activate "${conda_path}"

echo "[$(date)] Starting eval: ${OUTPUT_NAME} on GPU ${CUDA_VISIBLE_DEVICES}" | tee "${LOG_FILE}"
echo "  Model: ${MODEL_PATH}" | tee -a "${LOG_FILE}"

cd "${EVAL_DIR}"

# GSM8K + MATH
DATA_NAME="gsm8k,math"
TOKENIZERS_PARALLELISM=false \
python3 -u math_eval.py \
    --model_name_or_path "${MODEL_PATH}" \
    --data_name "${DATA_NAME}" \
    --output_dir "${PROJECT_DIR}/eval_results/${OUTPUT_NAME}" \
    --split test \
    --prompt_type qwen-boxed \
    --num_test_sample -1 \
    --seed 0 \
    --temperature 0 \
    --n_sampling 1 \
    --top_p 1 \
    --start 0 \
    --end -1 \
    --use_vllm \
    >> "${LOG_FILE}" 2>&1

# OOD benchmarks
DATA_NAME="minerva_math,gaokao2023en,college_math,olympiadbench"
TOKENIZERS_PARALLELISM=false \
python3 -u math_eval.py \
    --model_name_or_path "${MODEL_PATH}" \
    --data_name "${DATA_NAME}" \
    --output_dir "${PROJECT_DIR}/eval_results/${OUTPUT_NAME}" \
    --split test \
    --prompt_type qwen-boxed \
    --num_test_sample -1 \
    --seed 0 \
    --temperature 0 \
    --n_sampling 1 \
    --top_p 1 \
    --start 0 \
    --end -1 \
    --use_vllm \
    >> "${LOG_FILE}" 2>&1

echo "[$(date)] DONE: ${OUTPUT_NAME}" | tee -a "${LOG_FILE}"