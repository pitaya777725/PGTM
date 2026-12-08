# H6: 200-step PGTM Short-Signal Bootstrap

Status: completed  
Type: aggregate bootstrap diagnostic  
Created: 2026-07-27

## Question

Does the 200-step PGTM weighted improvement over Baseline JSD look robust under low-cost resampling of the existing aggregate benchmark results?

## Inputs

- `data/diagnostics/pgtm_200step_core_metrics.csv`
- Six benchmark aggregate accuracies and total empty-response counts from `to_human/详细实验数据.md`

## Outputs

- `to_human/pgtm_200step_bootstrap_report.md`
- `data/diagnostics/pgtm_200step_bootstrap_summary.json`
- `data/diagnostics/pgtm_200step_bootstrap_samples.csv`
- `to_human/figures/pgtm_200step_bootstrap.pdf`
- `to_human/figures/pgtm_200step_bootstrap.svg`
- `to_human/figures/pgtm_200step_bootstrap.png`

## Limitation

This is not a substitute for true multi-seed training because local per-sample eval records and additional seed checkpoints are not available.
