# PGTM 200-step Short-Signal Bootstrap

本文档用于低成本检查 `PGTM weighted @200` 相对 `Baseline JSD @200` 的短程正信号是否可能只是偶然。

重要限制：当前本地没有 per-sample eval 明细，也没有多 seed checkpoint；因此这里使用六个 benchmark 聚合 accuracy 和 empty 总数做 bootstrap。它能作为稳定性诊断，但不能替代真正多 seed 训练。

- method: `PGTM weighted`
- baseline: `Baseline JSD`
- bootstrap iterations: 50000
- random seed: 42
- figure: `to_human\figures\pgtm_200step_bootstrap.pdf` / `to_human\figures\pgtm_200step_bootstrap.svg` / `to_human\figures\pgtm_200step_bootstrap.png`

## Observed Benchmark Deltas

| Benchmark | Baseline JSD | PGTM weighted | Delta |
|---|---:|---:|---:|
| College Math | 31.6 | 31.1 | -0.5 |
| GSM8K | 32.8 | 35.3 | +2.5 |
| Gaokao2023EN | 25.7 | 28.8 | +3.1 |
| MATH | 38.3 | 42.4 | +4.1 |
| Minerva Math | 9.2 | 10.7 | +1.5 |
| OlympiadBench | 18.4 | 17.6 | -0.8 |
| **Mean** | **26.00** | **27.65** | **+1.65** |

Observed empty delta: `-464` responses (`PGTM weighted` minus `Baseline JSD`).

## Bootstrap Summary

| Resample | Mean | Median | 95% CI | Probability favoring PGTM |
|---|---:|---:|---:|---:|
| `benchmark_macro_delta` | 1.653 | 1.650 | [0.217, 3.067] | 98.8% accuracy delta > 0 |
| `aggregate_binomial_delta` | 1.653 | 1.652 | [-0.043, 3.371] | 97.2% accuracy delta > 0 |
| `empty_delta` | -463.785 | -464.000 | [-602.000, -325.000] | 100.0% empty lower than baseline |

## Verdict

Bootstrap verdict: **inconclusive under aggregate accuracy noise**.

Interpretation:

- Benchmark-level resampling tests whether the +1.65pp mean gain depends on the particular mix of six benchmarks.
- Aggregate-binomial resampling treats each benchmark accuracy as a rounded binomial rate and tests sampling noise at the published sample counts.
- True multi-seed training is still required before claiming the 200-step improvement is training-stable.