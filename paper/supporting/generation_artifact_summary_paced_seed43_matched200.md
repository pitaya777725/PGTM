# Generation Artifact Summary

- project_dir: `.`
- eval_root: `data\remote_eval_results`
- runs: paced_seed43_matched200
- min_words for too_short: 8

## Overall

| run | samples | mean acc | metric empty | timeouts | texts | avg words | text empty | missing boxed | missing marker | code block | too short | repeated token | repeated ngram | files |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paced_seed43_matched200 | 10469 | 22.6 | 4841 (46.2%) | 6 | 10469 | 1368.3 | 0.0% | 41.6% | 41.4% | 11.6% | 1.6% | 1.3% | 1.7% | 12 |

## By Benchmark

### paced_seed43_matched200

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 28.0 | 989 (35.1%) | 5 | 1105.8 | 30.1% | 1.6% |
| gaokao2023en | 385 | 23.9 | 195 (50.6%) | 0 | 1603.8 | 50.9% | 2.3% |
| gsm8k | 1319 | 24.0 | 871 (66.0%) | 0 | 1853.3 | 66.0% | 1.5% |
| math | 5000 | 33.4 | 2338 (46.8%) | 0 | 1354.7 | 40.3% | 1.8% |
| minerva_math | 272 | 9.9 | 180 (66.2%) | 1 | 1863.3 | 58.5% | 1.5% |
| olympiadbench | 675 | 16.6 | 268 (39.7%) | 0 | 1282.5 | 37.0% | 1.8% |


## Notes

- `missing boxed` is expected to be low for math evaluation outputs that preserve full completions.
- `missing marker` means neither `\boxed` nor `####` appears in the parsed generation.
- `metric empty` comes from `*_metrics.json`; `text empty` comes from parsed final-result generations.
- `repeated ngram` flags repeated 8-token spans and catches prompt-copy loops better than identical-token repetition.
- High `code block` frequency is a red flag for math-only evaluation.
- High `too short` or `empty` can explain misleading validation-loss improvements.

## Files Parsed

### paced_seed43_matched200

- `data\remote_eval_results\paced_seed43_matched200\college_math_final_results.json`
- `data\remote_eval_results\paced_seed43_matched200\college_math_metrics.json`
- `data\remote_eval_results\paced_seed43_matched200\gaokao2023en_final_results.json`
- `data\remote_eval_results\paced_seed43_matched200\gaokao2023en_metrics.json`
- `data\remote_eval_results\paced_seed43_matched200\gsm8k_final_results.json`
- `data\remote_eval_results\paced_seed43_matched200\gsm8k_metrics.json`
- `data\remote_eval_results\paced_seed43_matched200\math_final_results.json`
- `data\remote_eval_results\paced_seed43_matched200\math_metrics.json`
- `data\remote_eval_results\paced_seed43_matched200\minerva_math_final_results.json`
- `data\remote_eval_results\paced_seed43_matched200\minerva_math_metrics.json`
- `data\remote_eval_results\paced_seed43_matched200\olympiadbench_final_results.json`
- `data\remote_eval_results\paced_seed43_matched200\olympiadbench_metrics.json`
