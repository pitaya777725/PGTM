# Paired outcome accounting

Recomputed from saved outputs and paired labels. No new training or generation.

Rows: Dense JSD; columns: PGTM. C = correct and parseable; W = parsed but wrong; U = unparseable.

| Dense / PGTM | C | W | U |
|---|---:|---:|---:|
| C | 8652 | 650 | 417 |
| W | 686 | 6662 | 446 |
| U | 2055 | 1859 | 9980 |

Pairs: 31,407; net correct: 1638 + 36 = 1674.
Strict task-macro gain: 4.605272 pp = 4.509389 pp from U/C transitions + 0.095882 pp from W/C transitions.
Original task-macro gain on the same three seeds: 4.644444 pp. Strict labels are a separate audit convention.

## Per-seed, per-benchmark accounting

| Seed | Task | n | Strict gain | U/C net | W/C net | Original gain |
|---|---|---:|---:|---:|---:|---:|
| 43 | gsm8k | 1319 | 6.2168 | 6.8992 | -0.6823 | 6.3000 |
| 43 | math | 5000 | 6.2200 | 6.5200 | -0.3000 | 6.2000 |
| 43 | minerva_math | 272 | 3.3088 | 3.3088 | 0.0000 | 3.3000 |
| 43 | gaokao2023en | 385 | 7.2727 | 5.9740 | 1.2987 | 7.3000 |
| 43 | college_math | 2818 | 1.5614 | 1.3485 | 0.2129 | 1.8000 |
| 43 | olympiadbench | 675 | 2.2222 | 1.4815 | 0.7407 | 2.3000 |
| 44 | gsm8k | 1319 | 10.0076 | 10.5383 | -0.5307 | 10.0000 |
| 44 | math | 5000 | 9.7200 | 8.6200 | 1.1000 | 9.7000 |
| 44 | minerva_math | 272 | 2.2059 | 1.8382 | 0.3676 | 2.3000 |
| 44 | gaokao2023en | 385 | 6.7532 | 6.7532 | 0.0000 | 6.7000 |
| 44 | college_math | 2818 | 3.9035 | 3.1228 | 0.7807 | 4.0000 |
| 44 | olympiadbench | 675 | 2.6667 | 2.9630 | -0.2963 | 2.6000 |
| 45 | gsm8k | 1319 | 5.8378 | 5.5345 | 0.3033 | 5.8000 |
| 45 | math | 5000 | 4.8600 | 5.2800 | -0.4200 | 4.9000 |
| 45 | minerva_math | 272 | 2.2059 | 1.8382 | 0.3676 | 2.2000 |
| 45 | gaokao2023en | 385 | 2.8571 | 3.8961 | -1.0390 | 2.9000 |
| 45 | college_math | 2818 | 1.6678 | 1.8453 | -0.1774 | 1.9000 |
| 45 | olympiadbench | 675 | 3.4074 | 3.4074 | 0.0000 | 3.4000 |

## Existing original PGTM at 600 updates

Seed 42, 512-token rollout cap: PGTM 26.6167, Dense JSD 18.1333. These are separate 600-update training runs.

## Existing scheduled 600-update comparison

| Seed | Dense | Scheduled variant | Delta |
|---|---:|---:|---:|
| 42 | 18.1333 | 20.8667 | 2.7333 |
| 43 | 26.1000 | 27.7333 | 1.6333 |
| 44 | 21.0167 | 28.0833 | 7.0667 |
| 45 | 29.9667 | 28.5333 | -1.4333 |
| Mean | 23.8042 | 26.3042 | 2.5000 |
