# Generation Artifact Summary

- project_dir: `/home/gwj_sdc/zyh/z_guided`
- eval_root: `/home/gwj_sdc/zyh/z_guided/eval_results`
- runs: baseline_jsd_seed42_matched600, baseline_jsd_seed43_matched600, baseline_jsd_seed44_matched600, baseline_jsd_seed45_matched600, pgtm_floor10_to_jsd_decay_seed42_matched600, pgtm_floor10_to_jsd_decay_seed43_matched600, pgtm_floor10_to_jsd_decay_seed44_matched600, pgtm_floor10_to_jsd_decay_seed45_matched600, baseline_jsd_phase1, numina_opsd
- min_words for too_short: 8

## Overall

| run | samples | mean acc | metric empty | timeouts | texts | avg words | text empty | missing boxed | missing marker | code block | too short | repeated token | repeated ngram | files |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_jsd_seed42_matched600 | 10469 | 18.1 | 6141 (58.7%) | 20 | 10469 | 1589.8 | 0.0% | 45.4% | 45.3% | 7.0% | 1.8% | 2.1% | 2.2% | 12 |
| baseline_jsd_seed43_matched600 | 10469 | 26.1 | 4514 (43.1%) | 10 | 10469 | 1222.2 | 0.0% | 34.2% | 34.1% | 11.6% | 2.5% | 0.3% | 0.4% | 12 |
| baseline_jsd_seed44_matched600 | 10469 | 21.0 | 5753 (55.0%) | 7 | 10469 | 1445.7 | 0.0% | 49.1% | 49.1% | 8.5% | 7.0% | 0.4% | 0.5% | 12 |
| baseline_jsd_seed45_matched600 | 10469 | 30.0 | 3654 (34.9%) | 12 | 10469 | 1024.1 | 0.0% | 28.8% | 28.7% | 16.5% | 3.1% | 0.2% | 0.3% | 12 |
| pgtm_floor10_to_jsd_decay_seed42_matched600 | 10469 | 20.9 | 5600 (53.5%) | 13 | 10469 | 1488.9 | 0.0% | 47.3% | 47.3% | 9.2% | 3.1% | 0.3% | 0.4% | 12 |
| pgtm_floor10_to_jsd_decay_seed43_matched600 | 10469 | 27.7 | 4163 (39.8%) | 10 | 10469 | 1152.3 | 0.0% | 32.7% | 32.5% | 10.7% | 2.6% | 0.2% | 0.3% | 12 |
| pgtm_floor10_to_jsd_decay_seed44_matched600 | 10469 | 28.1 | 4033 (38.5%) | 12 | 10469 | 1128.7 | 0.0% | 33.6% | 33.5% | 14.2% | 2.5% | 0.1% | 0.2% | 12 |
| pgtm_floor10_to_jsd_decay_seed45_matched600 | 10469 | 28.5 | 3992 (38.1%) | 17 | 10469 | 1104.4 | 0.0% | 30.2% | 30.1% | 14.1% | 3.0% | 0.3% | 0.5% | 12 |
| baseline_jsd_phase1 | 10469 | 34.1 | 3057 (29.2%) | 24 | 10469 | 959.0 | 0.0% | 24.3% | 24.1% | 14.3% | 0.8% | 0.2% | 0.3% | 12 |
| numina_opsd | 10469 | 30.2 | 3677 (35.1%) | 23 | 10469 | 1057.4 | 0.0% | 33.2% | 33.1% | 18.6% | 3.7% | 0.1% | 0.2% | 12 |

## By Benchmark

### baseline_jsd_seed42_matched600

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 34.7 | 883 (31.3%) | 18 | 977.3 | 22.6% | 1.8% |
| gaokao2023en | 385 | 18.2 | 257 (66.8%) | 0 | 1954.3 | 57.1% | 3.4% |
| gsm8k | 1319 | 11.1 | 1138 (86.3%) | 0 | 2119.6 | 76.8% | 1.4% |
| math | 5000 | 25.8 | 3227 (64.5%) | 0 | 1731.7 | 48.7% | 2.4% |
| minerva_math | 272 | 8.5 | 198 (72.8%) | 2 | 1954.2 | 59.9% | 0.7% |
| olympiadbench | 675 | 10.5 | 438 (64.9%) | 0 | 1705.8 | 40.7% | 3.1% |

### baseline_jsd_seed43_matched600

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 38.3 | 577 (20.5%) | 8 | 729.9 | 14.0% | 0.2% |
| gaokao2023en | 385 | 28.8 | 194 (50.4%) | 0 | 1596.8 | 44.9% | 1.0% |
| gsm8k | 1319 | 15.2 | 1048 (79.5%) | 0 | 1848.2 | 73.3% | 0.8% |
| math | 5000 | 40.1 | 2237 (44.7%) | 0 | 1272.2 | 33.6% | 0.3% |
| minerva_math | 272 | 15.4 | 152 (55.9%) | 2 | 1586.4 | 48.9% | 0.4% |
| olympiadbench | 675 | 18.8 | 306 (45.3%) | 0 | 1323.7 | 32.4% | 0.4% |

### baseline_jsd_seed44_matched600

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 34.1 | 872 (30.9%) | 5 | 1015.4 | 26.8% | 0.2% |
| gaokao2023en | 385 | 23.6 | 231 (60.0%) | 0 | 1815.6 | 57.1% | 1.3% |
| gsm8k | 1319 | 10.9 | 1135 (86.1%) | 0 | 1802.4 | 82.6% | 0.7% |
| math | 5000 | 29.8 | 2975 (59.5%) | 0 | 1534.3 | 51.9% | 0.6% |
| minerva_math | 272 | 12.9 | 173 (63.6%) | 2 | 1835.5 | 62.1% | 0.4% |
| olympiadbench | 675 | 14.8 | 367 (54.4%) | 0 | 1520.8 | 45.9% | 0.4% |

### baseline_jsd_seed45_matched600

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 39.3 | 462 (16.4%) | 10 | 644.1 | 11.3% | 0.1% |
| gaokao2023en | 385 | 36.1 | 149 (38.7%) | 0 | 1272.0 | 36.1% | 0.3% |
| gsm8k | 1319 | 21.2 | 956 (72.5%) | 0 | 1665.8 | 68.3% | 0.2% |
| math | 5000 | 47.4 | 1694 (33.9%) | 0 | 1001.0 | 26.4% | 0.4% |
| minerva_math | 272 | 15.1 | 144 (52.9%) | 2 | 1554.4 | 46.3% | 0.4% |
| olympiadbench | 675 | 20.7 | 249 (36.9%) | 0 | 1173.2 | 29.6% | 0.4% |

### pgtm_floor10_to_jsd_decay_seed42_matched600

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 36.0 | 747 (26.5%) | 11 | 910.2 | 23.5% | 0.2% |
| gaokao2023en | 385 | 24.7 | 227 (59.0%) | 0 | 1845.5 | 58.4% | 0.8% |
| gsm8k | 1319 | 8.9 | 1164 (88.2%) | 0 | 2076.8 | 85.0% | 0.3% |
| math | 5000 | 30.8 | 2904 (58.1%) | 1 | 1602.2 | 49.5% | 0.4% |
| minerva_math | 272 | 10.7 | 187 (68.8%) | 1 | 1924.6 | 64.3% | 0.4% |
| olympiadbench | 675 | 14.1 | 371 (55.0%) | 0 | 1537.1 | 43.9% | 0.7% |

### pgtm_floor10_to_jsd_decay_seed43_matched600

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 39.3 | 507 (18.0%) | 9 | 686.9 | 13.1% | 0.2% |
| gaokao2023en | 385 | 34.5 | 170 (44.2%) | 0 | 1403.6 | 37.9% | 0.3% |
| gsm8k | 1319 | 17.5 | 1016 (77.0%) | 0 | 1799.7 | 72.9% | 0.8% |
| math | 5000 | 42.9 | 2027 (40.5%) | 0 | 1177.2 | 31.6% | 0.2% |
| minerva_math | 272 | 14.7 | 158 (58.1%) | 1 | 1695.0 | 52.9% | 0.4% |
| olympiadbench | 675 | 17.5 | 285 (42.2%) | 0 | 1283.8 | 30.4% | 0.4% |

### pgtm_floor10_to_jsd_decay_seed44_matched600

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 38.9 | 505 (17.9%) | 9 | 693.6 | 13.9% | 0.1% |
| gaokao2023en | 385 | 33.0 | 168 (43.6%) | 0 | 1436.2 | 42.6% | 0.3% |
| gsm8k | 1319 | 16.6 | 1025 (77.7%) | 0 | 1846.7 | 74.7% | 0.5% |
| math | 5000 | 44.2 | 1919 (38.4%) | 1 | 1123.4 | 32.0% | 0.2% |
| minerva_math | 272 | 15.8 | 147 (54.0%) | 2 | 1597.0 | 48.9% | 0.0% |
| olympiadbench | 675 | 20.0 | 269 (39.9%) | 0 | 1217.2 | 34.5% | 0.4% |

### pgtm_floor10_to_jsd_decay_seed45_matched600

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 39.7 | 495 (17.6%) | 16 | 662.7 | 12.1% | 0.4% |
| gaokao2023en | 385 | 33.2 | 167 (43.4%) | 0 | 1394.5 | 36.9% | 0.5% |
| gsm8k | 1319 | 18.1 | 1007 (76.3%) | 0 | 1727.3 | 70.4% | 0.5% |
| math | 5000 | 44.7 | 1903 (38.1%) | 0 | 1123.0 | 28.2% | 0.5% |
| minerva_math | 272 | 17.6 | 149 (54.8%) | 1 | 1579.8 | 47.8% | 0.0% |
| olympiadbench | 675 | 17.9 | 271 (40.1%) | 0 | 1235.7 | 29.0% | 0.7% |

### baseline_jsd_phase1

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 40.7 | 389 (13.8%) | 13 | 605.3 | 8.8% | 0.2% |
| gaokao2023en | 385 | 37.7 | 134 (34.8%) | 0 | 1158.2 | 28.8% | 0.0% |
| gsm8k | 1319 | 30.0 | 810 (61.4%) | 0 | 1644.3 | 57.3% | 0.4% |
| math | 5000 | 51.3 | 1434 (28.7%) | 7 | 934.9 | 22.9% | 0.3% |
| minerva_math | 272 | 21.3 | 103 (37.9%) | 3 | 1241.6 | 31.6% | 0.0% |
| olympiadbench | 675 | 23.4 | 187 (27.7%) | 1 | 1047.7 | 26.1% | 0.3% |

### numina_opsd

| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 2818 | 39.4 | 436 (15.5%) | 9 | 661.9 | 14.4% | 0.1% |
| gaokao2023en | 385 | 36.6 | 155 (40.3%) | 0 | 1386.9 | 42.9% | 0.3% |
| gsm8k | 1319 | 19.9 | 979 (74.2%) | 0 | 1697.9 | 73.3% | 0.2% |
| math | 5000 | 46.7 | 1717 (34.3%) | 13 | 1036.6 | 31.2% | 0.3% |
| minerva_math | 272 | 16.2 | 144 (52.9%) | 1 | 1583.3 | 51.1% | 0.0% |
| olympiadbench | 675 | 22.1 | 246 (36.4%) | 0 | 1211.4 | 33.9% | 0.6% |


## Notes

- `missing boxed` is expected to be low for math evaluation outputs that preserve full completions.
- `missing marker` means neither `\boxed` nor `####` appears in the parsed generation.
- `metric empty` comes from `*_metrics.json`; `text empty` comes from parsed final-result generations.
- `repeated ngram` flags repeated 8-token spans and catches prompt-copy loops better than identical-token repetition.
- High `code block` frequency is a red flag for math-only evaluation.
- High `too short` or `empty` can explain misleading validation-loss improvements.

## Files Parsed

### baseline_jsd_seed42_matched600

- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed42_matched600/minerva_math_metrics.json`

### baseline_jsd_seed43_matched600

- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed43_matched600/minerva_math_metrics.json`

### baseline_jsd_seed44_matched600

- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed44_matched600/minerva_math_metrics.json`

### baseline_jsd_seed45_matched600

- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_seed45_matched600/minerva_math_metrics.json`

### pgtm_floor10_to_jsd_decay_seed42_matched600

- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed42_matched600/minerva_math_metrics.json`

### pgtm_floor10_to_jsd_decay_seed43_matched600

- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed43_matched600/minerva_math_metrics.json`

### pgtm_floor10_to_jsd_decay_seed44_matched600

- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed44_matched600/minerva_math_metrics.json`

### pgtm_floor10_to_jsd_decay_seed45_matched600

- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/pgtm_floor10_to_jsd_decay_seed45_matched600/minerva_math_metrics.json`

### baseline_jsd_phase1

- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/baseline_jsd_phase1/minerva_math_metrics.json`

### numina_opsd

- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/college_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/gaokao2023en_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/olympiadbench_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/gsm8k_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/gaokao2023en_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/minerva_math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/college_math_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/math_final_results.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/olympiadbench_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/gsm8k_metrics.json`
- `/home/gwj_sdc/zyh/z_guided/eval_results/numina_opsd/minerva_math_metrics.json`
