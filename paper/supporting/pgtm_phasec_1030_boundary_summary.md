## 2026-08-27 补充：floor10 -> JSD decay 1030-step 长程边界验证

- updated: 2026-08-27 15:35:46
- run: `phasec_floor10_to_jsd_decay_seed42`
- checkpoint: `/data/oldhome/gwj_sdc/zyh/pgtm_phasec_schedule_checkpoints/phasec_floor10_to_jsd_decay_seed42/global_step_1030`
- eval results: `data/remote_eval_results/phasec_floor10_to_jsd_decay_seed42/`
- artifact summary: `to_human/generation_artifact_summary_phasec_floor10_decay_1030.md`

### Raw Metrics

| Benchmark | Acc | Empty | Empty Rate | Timeout | Samples |
|---|---:|---:|---:|---:|---:|
| GSM8K | 21.60 | 949 | 71.95% | 1 | 1319 |
| MATH | 41.50 | 2158 | 43.16% | 0 | 5000 |
| Minerva | 19.90 | 119 | 43.75% | 4 | 272 |
| Gaokao2023EN | 32.50 | 178 | 46.23% | 0 | 385 |
| College Math | 38.40 | 576 | 20.44% | 10 | 2818 |
| OlympiadBench | 17.00 | 311 | 46.07% | 0 | 675 |
| **Macro/Total** | **28.48** | **4291** | **40.99%** | **15** | **10469** |

### 对比读数

| 对比对象 | Mean Acc | Empty | Empty Rate | Delta Mean | Delta Empty | 结论边界 |
|---|---:|---:|---:|---:|---:|---|
| Dense JSD @1030 | 34.07 | 3057 | 29.20% | -5.58 | +1234 | 同源结果口径需在正文中保守表述 |
| PGTM weighted @1030 | 30.15 | 3677 | 35.12% | -1.67 | +614 | 同源结果口径需在正文中保守表述 |
| Decay @600 seed42 | 20.87 | 5600 | 53.49% | +7.62 | -1309 | 同源结果口径需在正文中保守表述 |

### Artifact 读数

| Run | Avg Words | Missing Boxed | Missing Marker | Code Block | Too Short | Repeated Token | Repeated Ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| `phasec_floor10_to_jsd_decay_seed42` | 1247.5 | 35.0% | 34.9% | 13.3% | 0.7% | 0.4% | 0.5% |

### 写作结论

- 这条长程 run 不支持把 600-step schedule 的 +2.42pp 中程收益直接外推到 1030-step。:codex-annotation{index="1"}
- 与既有 dense JSD @1030 baseline 相比，当前 1030-step schedule mean 低 5.59pp，empty rate 高 11.79pp；正文应写成“中程正信号 + 长程负边界”，而不是“长程优势”。
- code-block leakage 约 13.3%，比旧 PGTM weighted @1030 的约 18.6% 低，但 empty/missing marker 仍偏高；下一项 code-block-specific guardrail 仍有必要，不过它应被定位为格式风险控制实验，不是 accuracy 主实验。
