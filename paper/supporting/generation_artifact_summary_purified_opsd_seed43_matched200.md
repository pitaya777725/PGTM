# Generation Artifact Summary

- project_dir: `.`
- eval_root: `data\remote_eval_results`
- runs: purified_opsd_seed43_matched200
- min_words for too_short: 8

## Overall

| run | samples | mean acc | metric empty | timeouts | texts | avg words | text empty | missing boxed | missing marker | code block | too short | repeated token | repeated ngram | files |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| purified_opsd_seed43_matched200 | 10469 | 23.7 | 4983 (47.6%) | 6 | 10469 | 1340.0 | 0.0% | 36.4% | 36.2% | 5.4% | 1.5% | 2.3% | 2.5% | 12 |

## By Benchmark

### purified_opsd_seed43_matched200

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 29.8 | 954 (33.9%) | 4 | 1020.8 | 24.3% | 1.2% |
| gaokao2023en | 385 | 26.0 | 192 (49.9%) | 0 | 1497.1 | 43.6% | 6.8% |
| gsm8k | 1319 | 27.1 | 852 (64.6%) | 0 | 1728.7 | 54.5% | 3.8% |
| math | 5000 | 33.0 | 2496 (49.9%) | 0 | 1383.0 | 37.3% | 2.8% |
| minerva_math | 272 | 8.5 | 190 (69.9%) | 2 | 1883.3 | 51.1% | 2.9% |
| olympiadbench | 675 | 17.6 | 299 (44.3%) | 0 | 1285.5 | 31.7% | 1.2% |


## Notes

- `missing boxed` is expected to be low for math evaluation outputs that preserve full completions.
- `missing marker` means neither `\boxed` nor `####` appears in the parsed generation.
- `metric empty` comes from `*_metrics.json`; `text empty` comes from parsed final-result generations.
- `repeated ngram` flags repeated 8-token spans and catches prompt-copy loops better than identical-token repetition.
- High `code block` frequency is a red flag for math-only evaluation.
- High `too short` or `empty` can explain misleading validation-loss improvements.

## Files Parsed

### purified_opsd_seed43_matched200

- `data\remote_eval_results\purified_opsd_seed43_matched200\college_math_final_results.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\college_math_metrics.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\gaokao2023en_final_results.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\gaokao2023en_metrics.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\gsm8k_final_results.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\gsm8k_metrics.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\math_final_results.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\math_metrics.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\minerva_math_final_results.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\minerva_math_metrics.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\olympiadbench_final_results.json`
- `data\remote_eval_results\purified_opsd_seed43_matched200\olympiadbench_metrics.json`
