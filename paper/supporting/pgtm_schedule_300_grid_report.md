# PGTM 300-step Schedule/Floor Grid Completion

- updated: 2026-08-29 06:40:53
- design: seed42, 300 steps, 3 dense-JSD floors x 3 PGTM schedules, six-benchmark eval
- figure: `to_human/figures/pgtm_schedule_300_grid.pdf`
- status: all 9/9 grid cells have complete 6/6 benchmark metrics

## Raw Benchmark Metrics

| Rank | Floor | Schedule | GSM8K | MATH | Minerva | Gaokao | College | Olympiad | Macro | Empty | Empty Rate | Timeout |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.15 | `linear_decay` | 26.3 | 48.4 | 12.1 | 33.8 | 39.1 | 17.5 | 29.53 | 3458 | 33.03% | 13 |
| 2 | 0.10 | `cosine_decay` | 31.1 | 44.5 | 12.1 | 30.6 | 37.5 | 17.2 | 28.83 | 3857 | 36.84% | 15 |
| 3 | 0.05 | `linear_decay` | 29.9 | 43.7 | 11.8 | 32.7 | 37.0 | 16.6 | 28.62 | 3879 | 37.05% | 14 |
| 4 | 0.10 | `early_then_off` | 30.3 | 42.2 | 13.6 | 30.4 | 36.3 | 17.2 | 28.33 | 4033 | 38.52% | 11 |
| 5 | 0.10 | `linear_decay` | 27.6 | 41.1 | 10.3 | 30.6 | 36.7 | 15.9 | 27.03 | 4235 | 40.45% | 20 |
| 6 | 0.05 | `cosine_decay` | 25.9 | 43.4 | 11.0 | 27.5 | 36.9 | 17.0 | 26.95 | 3983 | 38.05% | 17 |
| 7 | 0.05 | `early_then_off` | 20.4 | 37.8 | 10.3 | 24.7 | 35.7 | 15.3 | 24.03 | 4742 | 45.30% | 11 |
| 8 | 0.15 | `early_then_off` | 20.4 | 34.5 | 9.6 | 26.5 | 33.5 | 15.6 | 23.35 | 5098 | 48.70% | 12 |
| 9 | 0.15 | `cosine_decay` | 16.5 | 30.2 | 7.4 | 21.0 | 31.8 | 13.0 | 19.98 | 5672 | 54.18% | 7 |

## Schedule-Level Aggregate Across Floors

| Schedule | Mean Macro Acc | Acc Std Across Floors | Mean Empty Rate |
|---|---:|---:|---:|
| `linear_decay` | 28.39 | 1.26 | 36.85% |
| `cosine_decay` | 25.26 | 4.66 | 43.02% |
| `early_then_off` | 25.24 | 2.70 | 44.17% |

## Within-Floor Contrasts vs Linear Decay

| Floor | Schedule | Delta Macro Acc vs Linear | Delta Empty vs Linear | Delta Empty Rate vs Linear |
|---:|---|---:|---:|---:|
| 0.05 | `cosine_decay` | -1.67 | +104 | +0.99 pp |
| 0.05 | `early_then_off` | -4.58 | +863 | +8.24 pp |
| 0.10 | `cosine_decay` | +1.80 | -378 | -3.61 pp |
| 0.10 | `early_then_off` | +1.30 | -202 | -1.93 pp |
| 0.15 | `cosine_decay` | -9.55 | +2214 | +21.15 pp |
| 0.15 | `early_then_off` | -6.18 | +1640 | +15.67 pp |

## Interpretation Boundary

- Best single 300-step cell is `pgtm_schedgrid_floor15_linear_decay_seed42_step300`: macro accuracy 29.53, empty rate 33.03%.
- Across the three floor values, `linear_decay` has the best average macro accuracy (28.39) and the lowest average empty rate (36.84%), so it remains the most robust default schedule in this small grid.
- This is not strict pointwise dominance: at floor=0.10, `cosine_decay` (28.83) and `early_then_off` (28.33) both exceed `linear_decay` (27.03). The thesis should therefore say linear decay is the more robust cross-floor choice, not that it is universally superior.
- The grid strengthens the schedule-design argument but remains single-seed and 300-step; it should support hyperparameter rationale rather than final method superiority.
