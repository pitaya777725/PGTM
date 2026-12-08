# H5 Protocol: Drift and Artifact Guardrails

Status: ready_after_eval  
Type: evaluation guardrail  
Priority: P2  
Created: 2026-07-06

## Hypothesis

Sparse or saturated PGTM weighting should reduce dense-distillation drift and artifacts compared with uniform JSD/OPSD.

## Metrics

Track for every training run:

- empty response count;
- average response length;
- too-short response count;
- missing boxed answer rate;
- code block frequency;
- repeated-token artifact count;
- EOS weight/rank under PGTM;
- OOD benchmark average.

Implemented artifact summarizer:

```text
scripts/diagnostics/summarize_generation_artifacts.py
scripts/summarize_generation_artifacts.sh
```

Default output:

```text
to_human/generation_artifact_summary.md
```

## Decision Rule

Do not promote a method that improves in-domain pass@1 but worsens artifact metrics or OOD average.
