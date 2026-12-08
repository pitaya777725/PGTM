# H1 Protocol: Purified Gap Diagnostics

Status: ready_to_run  
Type: confirmatory diagnostic  
Priority: P0  
Created: 2026-07-06

## Hypothesis

Original PGTM gap can over-weight reference-only artifacts. A reference-only or question-conditioned purification should reduce weights on answer templates, EOS, and copied-reference patterns while preserving weights on meaningful reasoning decision tokens.

## Prediction

Compared with original gap, purified gap will:

- reduce top-k concentration on `\boxed{}`, final-answer boilerplate, and EOS;
- retain high weights on numeric transformations, algebraic steps, variable assignments, and key connective reasoning;
- produce more interpretable heatmaps on at least 20 manually inspected examples.

## Minimal Experiment

Run an offline scorer on 64 NuminaMath samples, then 256 if the smoke test is clean.

Implemented script:

```text
scripts/diagnostics/analyze_pgtm_gap.py
```

Inputs:

- `data/numina_hint/selfdistill_hint_prompts_train.jsonl`
- OPSD baseline or PGTM checkpoint

Outputs:

- `data/diagnostics/pgtm_gap_h1_64.jsonl`
- `to_human/pgtm_gap_h1_report.md`

Example command:

```bash
python scripts/diagnostics/analyze_pgtm_gap.py \
  --model_path checkpoints/numina_opsd_baseline_gt_max1030/global_step_1030 \
  --data_path data/numina_hint/selfdistill_hint_prompts_train.jsonl \
  --num_samples 64 \
  --output_jsonl data/diagnostics/pgtm_gap_h1_64.jsonl \
  --report_md to_human/pgtm_gap_h1_report.md
```

Metrics:

- top-10 token type distribution for original gap;
- top-10 token type distribution for purified gap;
- EOS/template token share;
- signed gap polarity share;
- qualitative heatmaps.

## Decision Rule

Promote purified PGTM to training only if it removes obvious reference/template artifacts without collapsing all weights or deleting genuine reasoning tokens.
