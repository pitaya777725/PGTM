#!/bin/bash
# Run H1 purified-gap diagnostics.
#
# Override paths as needed:
#   MODEL_PATH=/path/to/checkpoint DATA_PATH=/path/to/jsonl bash scripts/diagnostics/run_h1_gap_diagnostic.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-${PROJECT_DIR}/checkpoints/numina_opsd_baseline_gt_max1030/global_step_1030}"
DATA_PATH="${DATA_PATH:-${PROJECT_DIR}/data/numina_hint/selfdistill_hint_prompts_train.jsonl}"
NUM_SAMPLES="${NUM_SAMPLES:-64}"
DEVICE="${DEVICE:-}"
COMPLETION_SOURCE="${COMPLETION_SOURCE:-generate}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-256}"
PURIFICATION_LAMBDA="${PURIFICATION_LAMBDA:-1.0}"

OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/data/diagnostics}"
REPORT_DIR="${REPORT_DIR:-${PROJECT_DIR}/to_human}"
OUTPUT_JSONL="${OUTPUT_JSONL:-${OUT_DIR}/pgtm_gap_h1_${NUM_SAMPLES}.jsonl}"
REPORT_MD="${REPORT_MD:-${REPORT_DIR}/pgtm_gap_h1_report.md}"
DECISION_MD="${DECISION_MD:-${REPORT_DIR}/pgtm_gap_h1_decision.md}"
H2_MD="${H2_MD:-${REPORT_DIR}/pgtm_gap_h2_signed_unsigned.md}"
EXAMPLES_MD="${EXAMPLES_MD:-${REPORT_DIR}/pgtm_gap_h1_examples.md}"

mkdir -p "${OUT_DIR}" "${REPORT_DIR}"

echo "[H1] project: ${PROJECT_DIR}"
echo "[H1] model: ${MODEL_PATH}"
echo "[H1] data: ${DATA_PATH}"
echo "[H1] samples: ${NUM_SAMPLES}"
echo "[H1] output: ${OUTPUT_JSONL}"
echo "[H1] report: ${REPORT_MD}"
echo "[H1] decision: ${DECISION_MD}"
echo "[H2] signed/unsigned: ${H2_MD}"
echo "[H1] examples: ${EXAMPLES_MD}"

if [ ! -e "${MODEL_PATH}" ]; then
  echo "[H1][ERROR] MODEL_PATH does not exist: ${MODEL_PATH}" >&2
  echo "Set MODEL_PATH=/path/to/model_or_checkpoint and rerun." >&2
  exit 2
fi

if [ ! -f "${DATA_PATH}" ]; then
  echo "[H1][ERROR] DATA_PATH does not exist: ${DATA_PATH}" >&2
  echo "Set DATA_PATH=/path/to/selfdistill_hint_prompts_train.jsonl and rerun." >&2
  exit 2
fi

EXTRA_DEVICE_ARGS=()
if [ -n "${DEVICE}" ]; then
  EXTRA_DEVICE_ARGS=(--device "${DEVICE}")
fi

"${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/analyze_pgtm_gap.py" \
  --model_path "${MODEL_PATH}" \
  --data_path "${DATA_PATH}" \
  --num_samples "${NUM_SAMPLES}" \
  --completion_source "${COMPLETION_SOURCE}" \
  --max_new_tokens "${MAX_NEW_TOKENS}" \
  --max_completion_tokens "${MAX_COMPLETION_TOKENS}" \
  --purification_lambda "${PURIFICATION_LAMBDA}" \
  --output_jsonl "${OUTPUT_JSONL}" \
  --report_md "${REPORT_MD}" \
  "${EXTRA_DEVICE_ARGS[@]}"

"${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_h1_gap.py" \
  --input_jsonl "${OUTPUT_JSONL}" \
  --output_md "${DECISION_MD}"

"${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_h2_signed_gap.py" \
  --input_jsonl "${OUTPUT_JSONL}" \
  --output_md "${H2_MD}"

"${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/render_h1_examples.py" \
  --input_jsonl "${OUTPUT_JSONL}" \
  --output_md "${EXAMPLES_MD}"

echo "[H1] done"
