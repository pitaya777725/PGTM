# PGTM Loss-Scale Control Protocol

## Purpose

The raw PGTM objective changes both token-relative weighting and the aggregate loss/gradient scale. This note records the distinction used in the paper and separates completed evidence from pending control experiments.

## Raw objective

The current implementation computes:

```text
L_PGTM = sum_t m_t * w_t * JSD_t / sum_t m_t
```

It does not divide by `sum_t m_t * w_t`. Because the mapped weights are usually below one, raw PGTM has a lower aggregate scale than dense JSD. Training logging for the floor10 branch reports a valid-token weight mean of approximately `0.119`.

## Control variants

| Variant | Normalization unit | What it preserves | Status |
|---|---|---|---|
| `none` | none | raw relative weights and raw aggregate scale | completed, main short-run result |
| `valid_mean` | each sample's valid completion tokens | within-sample token ratios, but changes sample-level contribution | completed |
| `batch_mean` | all valid tokens in a batch | token-relative weighting across the batch, while matching mean weight to 1 | implementation available; full training evaluation pending |

The intended clean control is `batch_mean`, not `valid_mean`: per-sample normalization can alter the relative contribution of short and long completions and therefore introduces a second confound.

## Completed 200-step results

| Setting | Mean Acc | Metric-empty/unparseable | Rate |
|---|---:|---:|---:|
| Dense JSD | 26.00 | 4308 | 41.15% |
| PGTM weighted, raw | 27.65 | 3844 | 36.72% |
| PGTM weighted, `valid_mean` | 21.22 | 5064 | 48.37% |
| PGTM combined, raw | 26.78 | 3958 | 37.81% |
| PGTM combined, `valid_mean` | 22.92 | 4847 | 46.30% |

`valid_mean` does not improve either PGTM weighted or PGTM combined. This weakens the explanation that the raw PGTM gain is only caused by a smaller overall scale, but it does not fully isolate token selection because `batch_mean` has not yet been evaluated.

## Paper wording boundary

The paper may state that the raw objective combines selective token weighting with a lower aggregate scale, and that the completed per-sample normalization control is negative. It should not claim that token selectivity has been conclusively isolated from loss scale until the batch-level `batch_mean` control is trained and evaluated.
