# H6 Comparison Summary

Observed `PGTM weighted @200` vs `Baseline JSD @200`:

| Metric | Baseline JSD | PGTM weighted | Delta |
|---|---:|---:|---:|
| Mean accuracy | 26.00 | 27.65 | +1.65 pp |
| Empty responses | 4308 | 3844 | -464 |

Bootstrap summary:

| Resample | Mean | 95% CI | Probability favoring PGTM |
|---|---:|---:|---:|
| benchmark macro accuracy delta | 1.653 | [0.217, 3.067] | 98.8% |
| aggregate-binomial accuracy delta | 1.653 | [-0.043, 3.371] | 97.2% |
| empty-response delta | -463.785 | [-602, -325] | 100.0% lower empty |

Verdict: the 200-step accuracy signal is directionally positive and benchmark-composition robust, but not strong enough to replace true multi-seed training. The empty-response reduction is much more stable.
