# H4 Protocol: Error-Conditioned Gap

Status: planned  
Type: diagnostic, possible training extension  
Priority: P1  
Created: 2026-07-06

## Hypothesis

ECSD error summaries create more targeted privileged gaps than reference-answer contexts because the teacher sees where the student failed, not just the correct solution.

## Diagnostic Gap

```text
g_error = |log q(y_t | x, error_context, y_<t) - log q(y_t | x, y_<t)|
```

## Minimal Experiment

Use existing rollout data from `intermediate/numina_rollouts/` and ECSD prompt builders. Score a small set of all-wrong and partial samples.

Metrics:

- high-gap overlap with wrong-step regions;
- comparison against reference-conditioned PGTM gap;
- top-k token type distribution;
- qualitative examples.

## Decision Rule

Move ECSD+PGTM into training only if the error-conditioned gap is visibly more localized to error correction than reference-conditioned gap.
