# PGTM Schedule Follow-up Summary

- eval_root: `D:\PGTM\data\remote_eval_results`
- missing complete runs: 0

## Phase A: 600-step Four-seed Aggregate

The canonical paper aggregate now includes seeds 42--45. Seed 42 was produced by the original matched600 run; seeds 43--45 were completed in the follow-up queue. They share the benchmark evaluation protocol, but should not be described as same-launch training repeats.

| Method | Seeds | Mean Acc | Acc Std | Mean Metric-empty | Metric-empty Std | Metric-empty Rate |
|---|---:|---:|---:|---:|---:|---:|
| Dense JSD matched600 | 4 | 23.80 | 5.27 | 5015.5 | 1142.5 | 47.91% |
| Floor10 -> JSD decay matched600 | 4 | 26.30 | 3.64 | 4447.0 | 772.1 | 42.48% |

| Contrast | Delta Mean Acc | Delta Metric-empty |
|---|---:|---:|
| Decay - Dense | +2.50 | -568.5 |

### Phase A Per Seed

| Seed | Dense Mean | Dense Metric-empty | Decay Mean | Decay Metric-empty | Delta Mean | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 18.13 | 6141 | 20.87 | 5600 | +2.74 | -541 |
| 43 | 26.10 | 4514 | 27.73 | 4163 | 1.63 | -351 |
| 44 | 21.02 | 5753 | 28.08 | 4033 | 7.07 | -1720 |
| 45 | 29.97 | 3654 | 28.53 | 3992 | -1.43 | 338 |

## Phase B: 300-step Schedule/Floor Grid

| Rank | Floor | Schedule | Mean Acc | Metric-empty | Metric-empty Rate | Timeout |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 0.15 | `linear_decay` | 29.53 | 3458 | 33.03% | 13 |
| 2 | 0.10 | `cosine_decay` | 28.83 | 3857 | 36.84% | 15 |
| 3 | 0.05 | `linear_decay` | 28.62 | 3879 | 37.05% | 14 |
| 4 | 0.10 | `early_then_off` | 28.33 | 4033 | 38.52% | 11 |
| 5 | 0.10 | `linear_decay` | 27.03 | 4235 | 40.45% | 20 |
| 6 | 0.05 | `cosine_decay` | 26.95 | 3983 | 38.05% | 17 |
| 7 | 0.05 | `early_then_off` | 24.03 | 4742 | 45.30% | 11 |
| 8 | 0.15 | `early_then_off` | 23.35 | 5098 | 48.70% | 12 |
| 9 | 0.15 | `cosine_decay` | 19.98 | 5672 | 54.18% | 7 |

## Missing Runs

- None.
