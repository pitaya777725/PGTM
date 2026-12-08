# Generation Artifact Summary

- project_dir: `.`
- eval_root: `data\remote_eval_results`
- runs: baseline_fire_opd_seed43_matched200
- min_words for too_short: 8

## Overall

| run | samples | mean acc | metric empty | timeouts | texts | avg words | text empty | missing boxed | missing marker | code block | too short | repeated token | repeated ngram | files |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_fire_opd_seed43_matched200 | 10469 | 22.2 | 5197 (49.6%) | 11 | 10469 | 1340.8 | 0.0% | 36.4% | 36.3% | 6.9% | 3.2% | 1.8% | 2.1% | 12 |

## By Benchmark

### baseline_fire_opd_seed43_matched200

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 29.2 | 1021 (36.2%) | 9 | 1040.5 | 25.6% | 1.5% |
| gaokao2023en | 385 | 24.2 | 206 (53.5%) | 0 | 1553.7 | 37.9% | 3.1% |
| gsm8k | 1319 | 24.6 | 885 (67.1%) | 0 | 1670.2 | 56.0% | 2.8% |
| math | 5000 | 31.8 | 2564 (51.3%) | 0 | 1376.4 | 36.9% | 2.4% |
| minerva_math | 272 | 7.4 | 195 (71.7%) | 2 | 1926.5 | 54.4% | 0.7% |
| olympiadbench | 675 | 15.9 | 326 (48.3%) | 0 | 1329.5 | 29.5% | 1.0% |


## Notes

- `missing boxed` is expected to be low for math evaluation outputs that preserve full completions.
- `missing marker` means neither `\boxed` nor `####` appears in the parsed generation.
- `metric empty` comes from `*_metrics.json`; `text empty` comes from parsed final-result generations.
- `repeated ngram` flags repeated 8-token spans and catches prompt-copy loops better than identical-token repetition.
- High `code block` frequency is a red flag for math-only evaluation.
- High `too short` or `empty` can explain misleading validation-loss improvements.

## Files Parsed

### baseline_fire_opd_seed43_matched200

- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\college_math_final_results.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\college_math_metrics.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\gaokao2023en_final_results.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\gaokao2023en_metrics.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\gsm8k_final_results.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\gsm8k_metrics.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\math_final_results.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\math_metrics.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\minerva_math_final_results.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\minerva_math_metrics.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\olympiadbench_final_results.json`
- `data\remote_eval_results\baseline_fire_opd_seed43_matched200\olympiadbench_metrics.json`
