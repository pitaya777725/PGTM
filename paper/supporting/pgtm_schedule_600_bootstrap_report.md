## 2026-08-27 schedule @600 bootstrap 统计边界

本文档保留原有的三 seed bootstrap 结果，同时补充论文采用的四 seed aggregate。两者回答不同问题：四 seed aggregate 是主结果汇总；下面的 bootstrap 仍只对 seed43--45 做 seed x benchmark 重采样，不能被误读为四 seed bootstrap。

- updated: 2026-08-27 18:53:55
- eval root: `data\remote_eval_results`
- comparison: `floor10->JSD linear_decay matched600` vs same-seed `dense JSD matched600`
- unit: paired seed x benchmark aggregate metrics; no reliable per-sample correctness labels were available in `final_results`, so this is a conservative benchmark/seed bootstrap rather than paired per-sample bootstrap.
- bootstrap iterations: 50000
- figure: `to_human/figures/pgtm_schedule_600_bootstrap.pdf`

### Four-seed Aggregate Used In The Paper

| Method | Seeds | Mean Acc | Acc Std | Mean Metric-empty | Metric-empty Std | Metric-empty Rate |
|---|---:|---:|---:|---:|---:|---:|
| Dense JSD matched600 | 4 | 23.80 | 5.27 | 5015.5 | 1142.5 | 47.91% |
| Floor10 -> JSD decay matched600 | 4 | 26.30 | 3.64 | 4447.0 | 772.1 | 42.48% |

The schedule improves mean accuracy by 2.50 pp and reduces the aggregate metric-empty/unparseable rate by 5.43 pp. It is better on 3 of 4 seeds; seed45 is the counterexample.

### Three-seed Bootstrap Raw Numbers

| Seed | Dense mean | Schedule mean | Acc delta | Dense metric-empty | Schedule metric-empty | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| 43 | 26.10 | 27.73 | +1.63 | 4514 | 4163 | -351 |
| 44 | 21.02 | 28.08 | +7.07 | 5753 | 4033 | -1720 |
| 45 | 29.97 | 28.53 | -1.43 | 3654 | 3992 | +338 |
| **Mean** | **25.69** | **28.12** | **+2.42** | **4640.3** | **4062.7** | **-577.7** |

### Bootstrap summary

| Metric | Observed | 95% bootstrap interval | Direction probability |
|---|---:|---:|---:|
| Macro accuracy delta | +2.42 pp | [-1.35, +7.19] pp | P(delta>0)=86.2% |
| Metric-empty rate delta | -5.52 pp | [-15.17, +2.78] pp | P(delta<0)=85.2% |

### 写作结论

- 四 seed aggregate 的观察值是 schedule @600 相对 dense JSD 的 +2.50 pp mean accuracy、-5.43 pp metric-empty/unparseable rate。
- 但 conservative seed/benchmark bootstrap 的 accuracy 区间为 [-1.35, +7.19] pp，跨过 0；不能写成统计显著优势。
- metric-empty rate 改善方向的三-seed bootstrap 区间为 [-15.17, +2.78] pp；seed45 反向，因此仍应写成中程稳定化正信号而非定论。
- 允许论文表述：schedule 在四 seed 中 3 个 seed 给出更高 accuracy，并伴随 aggregate metric-empty/unparseable rate 下降；禁止表述：schedule 已显著优于 dense JSD 或已经解决长程训练。
