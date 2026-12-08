#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${1:?Need GPU index}
MODEL_PATH=${2:?Need model path}
OUTPUT_NAME=${3:?Need output name}
PROJECT_DIR="${PROJECT_DIR:-/home/gwj_sdc/zyh/z_guided}"
if [[ "${MODEL_PATH}" != /* ]]; then
    MODEL_PATH="${PROJECT_DIR}/${MODEL_PATH}"
fi
MODEL_PATH="$(readlink -f "${MODEL_PATH}")"
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
    echo "Model checkpoint is missing config.json: ${MODEL_PATH}" >&2
    exit 2
fi
EVAL_DIR="${EVAL_DIR:-/home/gwj_sdc/zyh/GFT/DFT/math_evaluation}"
LOG_FILE="${PROJECT_DIR}/logs/eval_${OUTPUT_NAME}.log"
CACHE_BASE="${PGTM_CACHE_BASE:-/data/oldhome/gwj_sdc/zyh/tmp/pgtm_runtime_cache}"
mkdir -p "${CACHE_BASE}"/{tmp,xdg,hf,hf_datasets,transformers,torch,vllm,torchinductor,triton}
export TMPDIR="${TMPDIR:-${CACHE_BASE}/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_BASE}/xdg}"
export HF_HOME="${HF_HOME:-${CACHE_BASE}/hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${CACHE_BASE}/hf_datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${CACHE_BASE}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${CACHE_BASE}/torch}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${CACHE_BASE}/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${CACHE_BASE}/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_BASE}/triton}"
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
