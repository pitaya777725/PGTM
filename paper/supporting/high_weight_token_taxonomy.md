# High-Weight Token Taxonomy

本文档汇总已有 PGTM token-level 诊断 JSONL 中每个样本 top-k high-gap token 的类型分布，供论文解释性分析和作图使用。

- top_k per sample: 10
- figure: `to_human\figures\high_weight_token_taxonomy.pdf` / `to_human\figures\high_weight_token_taxonomy.svg` / `to_human\figures\high_weight_token_taxonomy.png`

## Compact Shares

| dataset | metric | reasoning share | artifact share | neutral share | mean metric | top tokens |
|---|---|---:|---:|---:|---:|---:|
| H1 Numina | `original_gap` | 5.8% | 0.9% | 93.3% | 0.4617 | 640 |
| H1 Numina | `purified_subtract_gap` | 5.2% | 1.7% | 93.1% | 0.2353 | 640 |
| H1 Numina | `question_conditioned_gap` | 14.1% | 1.4% | 84.5% | 0.9506 | 640 |
| H1 Numina | `reference_only_gap` | 14.8% | 1.6% | 83.6% | 0.8877 | 640 |
| H4 all-wrong | `error_gap` | 7.5% | 1.6% | 90.9% | 3.6997 | 640 |
| H4 all-wrong | `error_over_reference` | 7.2% | 2.3% | 90.5% | 3.3261 | 640 |
| H4 all-wrong | `reference_gap` | 8.6% | 2.2% | 89.2% | 0.6888 | 640 |
| H4 partial | `error_gap` | 9.1% | 1.1% | 89.8% | 3.4315 | 640 |
| H4 partial | `error_over_reference` | 9.2% | 1.2% | 89.5% | 3.0305 | 640 |
| H4 partial | `reference_gap` | 10.2% | 1.2% | 88.6% | 0.6971 | 640 |

## Token-Type Details

| dataset | metric | token type | count | share |
|---|---|---|---:|---:|
| H1 Numina | `original_gap` | word | 473 | 73.9% |
| H1 Numina | `original_gap` | other | 124 | 19.4% |
| H1 Numina | `original_gap` | numeric | 17 | 2.7% |
| H1 Numina | `original_gap` | math_symbol | 13 | 2.0% |
| H1 Numina | `original_gap` | connector | 7 | 1.1% |
| H1 Numina | `original_gap` | answer_template | 5 | 0.8% |
| H1 Numina | `original_gap` | eos | 1 | 0.2% |
| H1 Numina | `purified_subtract_gap` | word | 458 | 71.6% |
| H1 Numina | `purified_subtract_gap` | other | 138 | 21.6% |
| H1 Numina | `purified_subtract_gap` | numeric | 14 | 2.2% |
| H1 Numina | `purified_subtract_gap` | math_symbol | 16 | 2.5% |
| H1 Numina | `purified_subtract_gap` | connector | 3 | 0.5% |
| H1 Numina | `purified_subtract_gap` | answer_template | 10 | 1.6% |
| H1 Numina | `purified_subtract_gap` | eos | 1 | 0.2% |
| H1 Numina | `question_conditioned_gap` | word | 459 | 71.7% |
| H1 Numina | `question_conditioned_gap` | other | 82 | 12.8% |
| H1 Numina | `question_conditioned_gap` | numeric | 63 | 9.8% |
| H1 Numina | `question_conditioned_gap` | math_symbol | 15 | 2.3% |
| H1 Numina | `question_conditioned_gap` | connector | 12 | 1.9% |
| H1 Numina | `question_conditioned_gap` | answer_template | 7 | 1.1% |
| H1 Numina | `question_conditioned_gap` | eos | 2 | 0.3% |
| H1 Numina | `reference_only_gap` | word | 450 | 70.3% |
| H1 Numina | `reference_only_gap` | other | 85 | 13.3% |
| H1 Numina | `reference_only_gap` | numeric | 64 | 10.0% |
| H1 Numina | `reference_only_gap` | math_symbol | 19 | 3.0% |
| H1 Numina | `reference_only_gap` | connector | 12 | 1.9% |
| H1 Numina | `reference_only_gap` | answer_template | 8 | 1.2% |
| H1 Numina | `reference_only_gap` | eos | 2 | 0.3% |
| H4 all-wrong | `error_gap` | word | 451 | 70.5% |
| H4 all-wrong | `error_gap` | other | 131 | 20.5% |
| H4 all-wrong | `error_gap` | numeric | 12 | 1.9% |
| H4 all-wrong | `error_gap` | math_symbol | 20 | 3.1% |
| H4 all-wrong | `error_gap` | connector | 16 | 2.5% |
| H4 all-wrong | `error_gap` | answer_template | 10 | 1.6% |
| H4 all-wrong | `error_over_reference` | word | 452 | 70.6% |
| H4 all-wrong | `error_over_reference` | other | 127 | 19.8% |
| H4 all-wrong | `error_over_reference` | numeric | 13 | 2.0% |
| H4 all-wrong | `error_over_reference` | math_symbol | 21 | 3.3% |
| H4 all-wrong | `error_over_reference` | connector | 12 | 1.9% |
| H4 all-wrong | `error_over_reference` | answer_template | 15 | 2.3% |
| H4 all-wrong | `reference_gap` | word | 441 | 68.9% |
| H4 all-wrong | `reference_gap` | other | 130 | 20.3% |
| H4 all-wrong | `reference_gap` | numeric | 10 | 1.6% |
| H4 all-wrong | `reference_gap` | math_symbol | 10 | 1.6% |
| H4 all-wrong | `reference_gap` | connector | 35 | 5.5% |
| H4 all-wrong | `reference_gap` | answer_template | 14 | 2.2% |
| H4 partial | `error_gap` | word | 447 | 69.8% |
| H4 partial | `error_gap` | other | 128 | 20.0% |
| H4 partial | `error_gap` | numeric | 20 | 3.1% |
| H4 partial | `error_gap` | math_symbol | 21 | 3.3% |
| H4 partial | `error_gap` | connector | 17 | 2.7% |
| H4 partial | `error_gap` | answer_template | 7 | 1.1% |
| H4 partial | `error_over_reference` | word | 447 | 69.8% |
| H4 partial | `error_over_reference` | other | 126 | 19.7% |
| H4 partial | `error_over_reference` | numeric | 21 | 3.3% |
| H4 partial | `error_over_reference` | math_symbol | 22 | 3.4% |
| H4 partial | `error_over_reference` | connector | 16 | 2.5% |
| H4 partial | `error_over_reference` | answer_template | 8 | 1.2% |
| H4 partial | `reference_gap` | word | 434 | 67.8% |
| H4 partial | `reference_gap` | other | 133 | 20.8% |
| H4 partial | `reference_gap` | numeric | 20 | 3.1% |
| H4 partial | `reference_gap` | math_symbol | 21 | 3.3% |
| H4 partial | `reference_gap` | connector | 24 | 3.8% |
| H4 partial | `reference_gap` | answer_template | 8 | 1.2% |

## Representative Highest-Gap Tokens

以下是按全局 gap 值排序的最高 token 示例。它们用于辅助人工判断 high-weight token 是否真的像推理决策点，而不是普通词或格式模板。

### H1 Numina / `original_gap`

| sample | token | type | value |
|---:|---|---|---:|
| 20 | `ĠMON` | word | 11.6436 |
| 44 | `Ġevery` | word | 5.5715 |
| 45 | `Ġmethod` | word | 5.2334 |
| 44 | `}\` | other | 4.7925 |
| 20 | `Ġwhen` | word | 4.2002 |
| 45 | `Ġ` | word | 3.9390 |
| 20 | `Ġuse` | word | 3.3303 |
| 20 | `Ġthis` | word | 3.3291 |
| 45 | `),Ċ` | other | 3.3022 |
| 45 | `Ġthat` | word | 3.0894 |
| 33 | `\` | answer_template | 2.9922 |
| 44 | `Ġ\(` | other | 2.9779 |

### H1 Numina / `purified_subtract_gap`

| sample | token | type | value |
|---:|---|---|---:|
| 44 | `Ġevery` | word | 4.6184 |
| 20 | `Ġwhen` | word | 3.3994 |
| 44 | `}\` | other | 3.1772 |
| 20 | `Ġuse` | word | 2.9221 |
| 16 | `Ġapproach` | word | 2.4619 |
| 44 | `Ġ\(` | other | 2.4174 |
| 44 | `(\` | other | 2.3758 |
| 20 | `Ġthis` | word | 2.3701 |
| 47 | `Ġ.` | other | 1.9873 |
| 47 | `ĠLet` | word | 1.8389 |
| 20 | `Ġreasoning` | word | 1.7297 |
| 44 | `Ġexpressions` | word | 1.5657 |

### H1 Numina / `question_conditioned_gap`

| sample | token | type | value |
|---:|---|---|---:|
| 45 | `^n` | math_symbol | 8.0341 |
| 20 | `ĠMA` | word | 6.6014 |
| 6 | `Ġthird` | word | 6.5983 |
| 44 | `f` | word | 6.2005 |
| 65 | `Ġradius` | word | 5.6767 |
| 20 | `MN` | word | 5.5554 |
| 45 | `Ġprove` | word | 5.3186 |
| 20 | `Ġall` | word | 5.3145 |
| 15 | `Ġb` | word | 5.1297 |
| 20 | `Ġlines` | word | 4.8909 |
| 44 | `Ġprove` | word | 4.7544 |
| 45 | `Ġk` | word | 4.7321 |

### H1 Numina / `reference_only_gap`

| sample | token | type | value |
|---:|---|---|---:|
| 20 | `ĠMON` | word | 10.8965 |
| 45 | `^n` | math_symbol | 8.0346 |
| 20 | `ĠMA` | word | 7.0415 |
| 6 | `Ġthird` | word | 6.5938 |
| 44 | `f` | word | 6.1967 |
| 65 | `Ġradius` | word | 5.6768 |
| 20 | `MN` | word | 5.5644 |
| 45 | `Ġmethod` | word | 5.4043 |
| 45 | `Ġthat` | word | 5.4016 |
| 20 | `Ġall` | word | 5.3193 |
| 45 | `Ġprove` | word | 5.2002 |
| 15 | `Ġb` | word | 5.1348 |

### H4 all-wrong / `error_gap`

| sample | token | type | value |
|---:|---|---|---:|
| 98 | `ĠThus` | word | 14.0856 |
| 12 | `Ġbed` | word | 13.2752 |
| 43 | `]Ċ` | other | 11.5753 |
| 24 | `.Ċ` | other | 10.6545 |
| 12 | `Ġbefore` | word | 10.4375 |
| 70 | `ĠThere` | word | 10.2944 |
| 103 | `Ġour` | word | 10.1403 |
| 80 | `Ġsystem` | word | 9.9524 |
| 21 | `Ġ($` | other | 9.5742 |
| 98 | `Here` | word | 9.3230 |
| 25 | `John` | word | 9.0654 |
| 27 | `}.` | other | 8.5905 |

### H4 all-wrong / `error_over_reference`

| sample | token | type | value |
|---:|---|---|---:|
| 12 | `Ġbed` | word | 13.2743 |
| 98 | `ĠThus` | word | 12.6637 |
| 43 | `]Ċ` | other | 11.5128 |
| 70 | `ĠThere` | word | 9.7397 |
| 12 | `Ġbefore` | word | 9.6758 |
| 24 | `.Ċ` | other | 9.4514 |
| 21 | `Ġ($` | other | 9.2773 |
| 80 | `Ġsystem` | word | 8.9680 |
| 25 | `John` | word | 8.8164 |
| 103 | `Ġour` | word | 8.6403 |
| 82 | `Ġ+` | math_symbol | 8.5741 |
| 98 | `Here` | word | 7.8152 |

### H4 all-wrong / `reference_gap`

| sample | token | type | value |
|---:|---|---|---:|
| 93 | `Let` | connector | 5.0469 |
| 57 | `So` | connector | 3.8555 |
| 58 | `Ġgives` | word | 3.7695 |
| 88 | `Ġoutput` | word | 3.5430 |
| 88 | `Ġfinal` | word | 3.4468 |
| 75 | `ĠRepresent` | word | 3.2969 |
| 91 | `Ġareas` | word | 2.8496 |
| 5 | `Ġboth` | word | 2.7422 |
| 30 | `1` | numeric | 2.7314 |
| 50 | `Ġwith` | word | 2.6523 |
| 87 | `Ġsystematically` | word | 2.5938 |
| 98 | `).ĊĊ` | other | 2.2461 |

### H4 partial / `error_gap`

| sample | token | type | value |
|---:|---|---|---:|
| 351 | `Ġpercentage` | word | 17.5796 |
| 143 | `Highlight` | word | 15.3004 |
| 118 | `impl` | word | 10.8750 |
| 326 | `ĠPart` | word | 10.7798 |
| 326 | `).` | other | 10.6081 |
| 35 | `:Ċ` | other | 10.4978 |
| 52 | `S` | word | 10.1061 |
| 338 | `).Ċ` | other | 9.7492 |
| 118 | `Ġlaw` | word | 9.0452 |
| 261 | `ĠThus` | word | 9.0155 |
| 261 | `ĠSo` | word | 8.6406 |
| 115 | `ĠAll` | word | 8.5153 |

### H4 partial / `error_over_reference`

| sample | token | type | value |
|---:|---|---|---:|
| 351 | `Ġpercentage` | word | 17.4525 |
| 143 | `Highlight` | word | 14.5582 |
| 118 | `impl` | word | 10.0078 |
| 35 | `:Ċ` | other | 9.9119 |
| 326 | `).` | other | 9.8894 |
| 338 | `).Ċ` | other | 9.3039 |
| 118 | `Ġlaw` | word | 9.0296 |
| 115 | `ĠAll` | word | 8.1950 |
| 261 | `ĠSo` | word | 7.9062 |
| 326 | `ĠPart` | word | 7.6079 |
| 32 | `Ġ` | word | 7.4697 |
| 421 | `Ġtotal` | word | 7.3240 |

### H4 partial / `reference_gap`

| sample | token | type | value |
|---:|---|---|---:|
| 374 | `Ġoutput` | word | 9.6869 |
| 374 | `Ġthink` | word | 6.9082 |
| 52 | `S` | word | 4.1562 |
| 330 | `Ġwrite` | word | 3.6758 |
| 143 | `.Highlight` | other | 3.6250 |
| 357 | `output` | word | 3.4492 |
| 374 | `Ġstep` | word | 3.3922 |
| 208 | `ĠLet` | word | 3.2990 |
| 374 | `Let` | connector | 3.2451 |
| 326 | `ĠPart` | word | 3.1719 |
| 374 | `If` | connector | 3.1641 |
| 374 | `{}.` | other | 2.7687 |

## Paper-Ready Takeaway

- 原始 PGTM high-gap top tokens 主要由 ordinary word / other 构成，reasoning-token share 偏低；这支持“privileged gap 不是天然关键推理 token 定位器”的谨慎表述。
- question-conditioned / reference-only gap 的 reasoning share 更高，但仍没有达到强 promotion 标准，需要 qualitative heatmap 或更强 taxonomy 才能支撑训练主线。
- H4 error-conditioned gap 在 all-wrong/partial 子集上没有明显超过 reference gap，说明 raw error context 暂时不能作为 ECSD+PGTM 的直接证据。