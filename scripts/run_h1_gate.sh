#!/bin/bash
# Run the full H1/H2 diagnostic gate on the training machine.
#
# Required on the training machine:
#   MODEL_PATH=/path/to/model_or_checkpoint
#   DATA_PATH=/path/to/selfdistill_hint_prompts_train.jsonl
#
# Typical use:
#   MODEL_PATH=/path/to/ckpt DATA_PATH=/path/to/jsonl bash scripts/run_h1_gate.sh
#
# Set RUN_FULL=0 to stop after the smoke test.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SMOKE_SAMPLES="${SMOKE_SAMPLES:-4}"
FULL_SAMPLES="${FULL_SAMPLES:-64}"
RUN_FULL="${RUN_FULL:-1}"

H1_SCRIPT="${PROJECT_DIR}/scripts/diagnostics/run_h1_gap_diagnostic.sh"
READINESS_SCRIPT="${PROJECT_DIR}/scripts/diagnostics/check_research_readiness.py"
GATE_DECIDER="${PROJECT_DIR}/scripts/diagnostics/decide_h1_to_phaseb.py"
REPORT_DIR="${REPORT_DIR:-${PROJECT_DIR}/to_human}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/data/diagnostics}"

if [ ! -f "${H1_SCRIPT}" ]; then
  echo "[H1Gate][ERROR] H1 launcher not found: ${H1_SCRIPT}" >&2
  exit 2
fi

if [ ! -f "${READINESS_SCRIPT}" ]; then
  echo "[H1Gate][ERROR] readiness checker not found: ${READINESS_SCRIPT}" >&2
  exit 2
fi

if [ ! -f "${GATE_DECIDER}" ]; then
  echo "[H1Gate][ERROR] H1-to-PhaseB gate decider not found: ${GATE_DECIDER}" >&2
  exit 2
fi

echo "[H1Gate] project: ${PROJECT_DIR}"
echo "[H1Gate] python: ${PYTHON_BIN}"
echo "[H1Gate] model: ${MODEL_PATH:-<unset>}"
echo "[H1Gate] data: ${DATA_PATH:-<unset>}"
echo "[H1Gate] smoke samples: ${SMOKE_SAMPLES}"
echo "[H1Gate] full samples: ${FULL_SAMPLES}"
echo "[H1Gate] run full: ${RUN_FULL}"
echo ""

echo "[H1Gate] Step 1/3: readiness check"
"${PYTHON_BIN}" "${READINESS_SCRIPT}" \
  --project_dir "${PROJECT_DIR}" \
  --output_md "${REPORT_DIR}/research_readiness.md" \
  --strict

echo ""
echo "[H1Gate] Step 2/3: smoke diagnostic"
NUM_SAMPLES="${SMOKE_SAMPLES}" \
OUT_DIR="${OUT_DIR}" \
REPORT_DIR="${REPORT_DIR}" \
OUTPUT_JSONL="${OUT_DIR}/pgtm_gap_h1_smoke_${SMOKE_SAMPLES}.jsonl" \
REPORT_MD="${REPORT_DIR}/pgtm_gap_h1_smoke_report.md" \
DECISION_MD="${REPORT_DIR}/pgtm_gap_h1_smoke_decision.md" \
H2_MD="${REPORT_DIR}/pgtm_gap_h2_smoke_signed_unsigned.md" \
EXAMPLES_MD="${REPORT_DIR}/pgtm_gap_h1_smoke_examples.md" \
bash "${H1_SCRIPT}"

echo ""
if [ "${RUN_FULL}" != "1" ]; then
  echo "[H1Gate] RUN_FULL=${RUN_FULL}; stopping after smoke test."
  echo "[H1Gate] Smoke outputs:"
  echo "  ${REPORT_DIR}/pgtm_gap_h1_smoke_report.md"
  echo "  ${REPORT_DIR}/pgtm_gap_h1_smoke_decision.md"
  echo "  ${REPORT_DIR}/pgtm_gap_h2_smoke_signed_unsigned.md"
  echo "  ${REPORT_DIR}/pgtm_gap_h1_smoke_examples.md"
  exit 0
fi

echo "[H1Gate] Step 3/3: full diagnostic"
NUM_SAMPLES="${FULL_SAMPLES}" \
OUT_DIR="${OUT_DIR}" \
REPORT_DIR="${REPORT_DIR}" \
bash "${H1_SCRIPT}"

REQUIRED_OUTPUTS=(
  "${OUT_DIR}/pgtm_gap_h1_${FULL_SAMPLES}.jsonl"
  "${REPORT_DIR}/pgtm_gap_h1_report.md"
  "${REPORT_DIR}/pgtm_gap_h1_decision.md"
  "${REPORT_DIR}/pgtm_gap_h2_signed_unsigned.md"
  "${REPORT_DIR}/pgtm_gap_h1_examples.md"
)

echo ""
echo "[H1Gate] Checking full diagnostic outputs"
for path in "${REQUIRED_OUTPUTS[@]}"; do
  if [ ! -s "${path}" ]; then
    echo "[H1Gate][ERROR] Missing or empty output: ${path}" >&2
    exit 3
  fi
  echo "  OK ${path}"
done

echo ""
echo "[H1Gate] Combining H1/H2 reports into Phase B gate decision"
"${PYTHON_BIN}" "${GATE_DECIDER}" \
  --h1_decision_md "${REPORT_DIR}/pgtm_gap_h1_decision.md" \
  --h2_report_md "${REPORT_DIR}/pgtm_gap_h2_signed_unsigned.md" \
  --examples_md "${REPORT_DIR}/pgtm_gap_h1_examples.md" \
  --output_md "${REPORT_DIR}/h1_to_phaseb_gate.md"

echo ""
echo "[H1Gate] done. Inspect these before Phase B:"
echo "  ${REPORT_DIR}/pgtm_gap_h1_decision.md"
echo "  ${REPORT_DIR}/pgtm_gap_h2_signed_unsigned.md"
echo "  ${REPORT_DIR}/pgtm_gap_h1_examples.md"
echo "  ${REPORT_DIR}/h1_to_phaseb_gate.md"
echo ""
echo "[H1Gate] If H1/H2 pass, dry-run Phase B:"
echo "  bash ${PROJECT_DIR}/scripts/launch_phaseb_core_ablations.sh"
