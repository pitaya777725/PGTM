#!/bin/bash
# Summarize generation artifacts across eval outputs.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_MD="${OUTPUT_MD:-${PROJECT_DIR}/to_human/generation_artifact_summary.md}"
RUNS="${RUNS:-ablation_baseline_jsd,ablation_pgtm_weighted,ablation_pgtm_combined,ablation_antisigned}"

"${PYTHON_BIN}" "${PROJECT_DIR}/scripts/diagnostics/summarize_generation_artifacts.py" \
  --project_dir "${PROJECT_DIR}" \
  --runs "${RUNS}" \
  --output_md "${OUTPUT_MD}"

echo "[Artifacts] summary: ${OUTPUT_MD}"
