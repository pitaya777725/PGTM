#!/bin/bash
# Summarize Phase B core ablation eval results.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_MD="${OUTPUT_MD:-${PROJECT_DIR}/to_human/phaseb_core_ablation_summary.md}"

"${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_phaseb_results.py" \
  --project_dir "${PROJECT_DIR}" \
  --output_md "${OUTPUT_MD}"

echo "[PhaseB] summary: ${OUTPUT_MD}"
