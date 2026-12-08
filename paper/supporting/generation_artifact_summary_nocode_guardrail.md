# Generation Artifact Summary

- project_dir: `D:\PGTM`
- eval_root: `D:\PGTM\data\remote_eval_results`
- runs: phasec_floor10_to_jsd_decay_seed42_nocode_stop
- min_words for too_short: 8

## Overall

| run | samples | mean acc | metric empty | timeouts | texts | avg words | text empty | missing boxed | missing marker | code block | too short | repeated token | repeated ngram | files |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| phasec_floor10_to_jsd_decay_seed42_nocode_stop | 10469 | 25.2 | 4458 (42.6%) | 13 | 10469 | 1233.8 | 0.0% | 45.2% | 45.1% | 0.0% | 0.7% | 0.4% | 0.5% | 12 |

## By Benchmark

### phasec_floor10_to_jsd_decay_seed42_nocode_stop

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 37.7 | 602 (21.4%) | 11 | 763.7 | 20.2% | 0.5% |
| gaokao2023en | 385 | 29.4 | 183 (47.5%) | 0 | 1434.3 | 50.6% | 0.8% |
| gsm8k | 1319 | 17.8 | 962 (72.9%) | 0 | 1947.0 | 77.3% | 0.6% |
| math | 5000 | 36.1 | 2264 (45.3%) | 0 | 1268.6 | 48.7% | 0.5% |
| minerva_math | 272 | 15.8 | 122 (44.9%) | 2 | 1333.3 | 55.9% | 0.0% |
| olympiadbench | 675 | 14.1 | 325 (48.1%) | 0 | 1390.8 | 51.7% | 0.9% |


## Notes

- `missing boxed` is expected to be low for math evaluation outputs that preserve full completions.
- `missing marker` means neither `\boxed` nor `####` appears in the parsed generation.
- `metric empty` comes from `*_metrics.json`; `text empty` comes from parsed final-result generations.
- `repeated ngram` flags repeated 8-token spans and catches prompt-copy loops better than identical-token repetition.
- High `code block` frequency is a red flag for math-only evaluation.
- High `too short` or `empty` can explain misleading validation-loss improvements.

## Files Parsed

### phasec_floor10_to_jsd_decay_seed42_nocode_stop

- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\college_math_final_results.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\college_math_metrics.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\gaokao2023en_final_results.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\gaokao2023en_metrics.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\gsm8k_final_results.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\gsm8k_metrics.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\math_final_results.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\math_metrics.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\minerva_math_final_results.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\minerva_math_metrics.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\olympiadbench_final_results.json`
- `D:\PGTM\data\remote_eval_results\phasec_floor10_to_jsd_decay_seed42_nocode_stop\olympiadbench_metrics.json`
