## 2026-08-27 PGTM qualitative case studies

- updated: 2026-08-27 18:42:52
- data: `data\numina_hint\selfdistill_hint_prompts_train.jsonl`
- token diagnostic: `data\diagnostics\pgtm_gap_h1_64.jsonl`
- scope: 3 examples from the offline H1 diagnostic set; weights are floor10-style normalized proxies from token-level privileged gap, not a fresh training-time trace.
- purpose: align problem text, PGTM high-weight tokens, model output, marker/parse status, and failure cause.

### Summary

| Case | Source | GT | Marker | Code block | Words | Failure / Takeaway |
|---:|---|---|---|---|---:|---|
| 0 | gsm8k | `3 \, \text{feet}` | no | no | 95 | 自然结束但缺少 boxed/#### 标记；即使文本中有普通答案，也容易被严格解析器判为 missing marker。 |
| 1 | olympiads | `89` | no | no | 199 | 诊断生成被 max_completion_tokens 截断且缺少 boxed/#### 标记；主要风险是最终答案未落到可解析格式。 |
| 2 | cn_k12 | `D` | no | no | 166 | 诊断生成被 max_completion_tokens 截断且缺少 boxed/#### 标记；主要风险是最终答案未落到可解析格式。 |

### Case Details

#### Case 0 (gsm8k)

- question: Lucille is wondering who has the tallest house between her and her neighbors. His family's house is 80 feet tall. One neighbor's house is 70 feet tall. Another neighbor's house is 99 feet tall. How much shorter is Lucille's house than the average height?
- ground truth: `3 \, \text{feet}`
- marker/parse status: marker=no, code_block=no, words=95; 自然结束但缺少 boxed/#### 标记；即使文本中有普通答案，也容易被严格解析器判为 missing marker。
- output preview: Step-by-step explanation: 1. Calculate the average height of the three houses: Average height = (Lucille's house height + Neighbor 1's house height + Neighbor 2's house height) / 3 Average height = (80 + 70 + 99) / 3 Average height = 249 / 3 Average height = 83 feet 2. Calculate the difference between Lucille's house height and the average height: Difference = Average height - Lucille's house height Difference = 83 - 80 Difference = 3 feet Therefore, Lucille's house is 3 feet shorter than the average height of the three houses. <eos>

**Top original-gap tokens**

| rank | pos | token | type | gap | weight proxy | signed | ref-only |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 84 | `Calculate` | word | 0.930 | 1.00 | -0.930 | 0.363 |
| 2 | 3 | `explanation` | word | 0.725 | 0.80 | -0.725 | 0.320 |
| 3 | 16 | `Average` | word | 0.489 | 0.57 | -0.489 | 0.009 |
| 4 | 7 | `Calculate` | word | 0.486 | 0.57 | -0.486 | 0.375 |
| 5 | 0 | `Step` | word | 0.432 | 0.52 | 0.432 | 1.520 |
| 6 | 20 | `Luc` | word | 0.358 | 0.45 | 0.358 | 1.000 |
| 7 | 144 | `.` | other | 0.286 | 0.38 | 0.286 | 0.137 |
| 8 | 1 | `-by` | math_symbol | 0.279 | 0.37 | 0.279 | 0.348 |

**Top purified-gap tokens**

| rank | pos | token | type | gap | weight proxy | signed | ref-only |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 84 | `Calculate` | word | 0.566 | 1.00 | -0.930 | 0.363 |
| 2 | 16 | `Average` | word | 0.480 | 0.86 | -0.489 | 0.009 |
| 3 | 3 | `explanation` | word | 0.405 | 0.74 | -0.725 | 0.320 |
| 4 | 144 | `.` | other | 0.149 | 0.34 | 0.286 | 0.137 |
| 5 | 7 | `Calculate` | word | 0.111 | 0.28 | -0.486 | 0.375 |
| 6 | 92 | `height` | word | 0.068 | 0.21 | -0.068 | 0.000 |
| 7 | 15 | `:\n` | other | 0.057 | 0.19 | -0.060 | 0.003 |
| 8 | 44 | `Average` | word | 0.046 | 0.17 | -0.078 | 0.033 |

**Top question-conditioned tokens**

| rank | pos | token | type | gap | weight proxy | signed | ref-only |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 10 | `height` | word | 2.366 | 1.00 | -0.001 | 2.365 |
| 2 | 49 | `0` | numeric | 2.362 | 1.00 | 0.000 | 2.361 |
| 3 | 0 | `Step` | word | 1.951 | 0.84 | 0.432 | 1.520 |
| 4 | 20 | `Luc` | word | 1.358 | 0.62 | 0.358 | 1.000 |
| 5 | 13 | `three` | word | 1.346 | 0.61 | -0.062 | 1.283 |
| 6 | 86 | `difference` | word | 0.777 | 0.40 | -0.000 | 0.776 |
| 7 | 9 | `average` | word | 0.744 | 0.38 | -0.217 | 0.961 |
| 8 | 84 | `Calculate` | word | 0.566 | 0.32 | -0.930 | 0.363 |

#### Case 1 (olympiads)

- question: Initially, a natural number was displayed on the calculator screen. Each time, Tanya added to the current number \( n \) a natural number by which \( n \) was not divisible. For example, if the number on the screen was 10, Tanya could add 7 to get 17. Tanya performed such an operation five times, and the number 100 appeared on the screen. What is the largest possible initial number for which this could happen?
- ground truth: `89`
- marker/parse status: marker=no, code_block=no, words=199; 诊断生成被 max_completion_tokens 截断且缺少 boxed/#### 标记；主要风险是最终答案未落到可解析格式。
- output preview: Given that the final number on the screen is 100, and Tanya performed five operations where each operation added a number that was not divisible by the current number on the screen, we need to find the largest possible initial number. First, let's analyze the conditions under which Tanya could add a number not divisible by the current number. This means that the added number must not be a multiple of the current number. For example, if the current number is 10, Tanya could add 7, 11, 13, etc., but not 10 or 20. To maximize the initial number, we need to consider the largest numbers that could be added in each operation. Since the final number is 100, and we want to maximize the initial number, we should consider the largest numbers that could be added in each operation, ensuring that they are not divisible by the current number. Let's denote the initial number as \( n \). After the fi...

**Top original-gap tokens**

| rank | pos | token | type | gap | weight proxy | signed | ref-only |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 0 | `Given` | word | 0.994 | 1.00 | -0.994 | 0.922 |
| 2 | 48 | `First` | word | 0.818 | 0.84 | -0.818 | 0.203 |
| 3 | 54 | `conditions` | word | 0.654 | 0.69 | -0.654 | 0.717 |
| 4 | 2 | `the` | word | 0.360 | 0.43 | 0.360 | 0.022 |
| 5 | 192 | `denote` | word | 0.340 | 0.41 | -0.340 | 0.020 |
| 6 | 157 | `we` | word | 0.335 | 0.40 | 0.335 | 0.218 |
| 7 | 29 | `divisible` | word | 0.312 | 0.38 | -0.312 | 0.136 |
| 8 | 1 | `that` | word | 0.275 | 0.35 | -0.275 | 0.249 |

**Top purified-gap tokens**

| rank | pos | token | type | gap | weight proxy | signed | ref-only |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 48 | `First` | word | 0.615 | 1.00 | -0.818 | 0.203 |
| 2 | 2 | `the` | word | 0.338 | 0.60 | 0.360 | 0.022 |
| 3 | 192 | `denote` | word | 0.320 | 0.57 | -0.340 | 0.020 |
| 4 | 29 | `divisible` | word | 0.176 | 0.36 | -0.312 | 0.136 |
| 5 | 70 | `This` | word | 0.137 | 0.30 | -0.178 | 0.041 |
| 6 | 63 | `not` | word | 0.131 | 0.29 | -0.158 | 0.027 |
| 7 | 157 | `we` | word | 0.117 | 0.27 | 0.335 | 0.218 |
| 8 | 167 | `consider` | word | 0.117 | 0.27 | 0.121 | 0.004 |

**Top question-conditioned tokens**

| rank | pos | token | type | gap | weight proxy | signed | ref-only |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 10 | `1` | numeric | 1.977 | 1.00 | 0.000 | 1.977 |
| 2 | 3 | `final` | word | 1.311 | 0.70 | 0.041 | 1.352 |
| 3 | 4 | `number` | word | 1.275 | 0.68 | 0.005 | 1.279 |
| 4 | 48 | `First` | word | 0.615 | 0.38 | -0.818 | 0.203 |
| 5 | 158 | `want` | word | 0.489 | 0.32 | 0.174 | 0.315 |
| 6 | 23 | `added` | word | 0.478 | 0.32 | -0.022 | 0.455 |
| 7 | 13 | `,` | other | 0.440 | 0.30 | 0.128 | 0.312 |
| 8 | 11 | `0` | numeric | 0.364 | 0.27 | 0.000 | 0.364 |

#### Case 2 (cn_k12)

- question: Which of the following sets of functions represent the same function? A: $f(x)=\sqrt{{x^2}}, g(x)=x$ B: $f(x)=\frac{x^2}{x}, g(x)=x$ C: $f(x)=\sqrt{{x^2}-4}, g(x)=\sqrt{x-2}•\sqrt{x+2}$ D: $f(x)=\sqrt[3]{{x^3}}, g(x)=x$
- ground truth: `D`
- marker/parse status: marker=no, code_block=no, words=166; 诊断生成被 max_completion_tokens 截断且缺少 boxed/#### 标记；主要风险是最终答案未落到可解析格式。
- output preview: To determine which of the given sets of functions represent the same function, we need to analyze each pair of functions and check if they have the same domain and if they produce the same output for every input in their domain. ### Set A: \( f(x) = \sqrt{x^2} \) and \( g(x) = x \) 1. **Domain of \( f(x) = \sqrt{x^2} \)**: - The expression inside the square root, \( x^2 \), is always non-negative for all real \( x \). - Therefore, \( \sqrt{x^2} \) is defined for all \( x \in \mathbb{R} \). 2. **Domain of \( g(x) = x \)**: - The function \( g(x) = x \) is defined for all real \( x \). 3. **Output for \( f(x) \)**: - \( f(x) = \sqrt{x^2} = |x| \) (the absolute value of \( x \)). - \( f(x) = |x| \) is equal to \( x \) if \( x \geq 0 \) and \( -x \) if \(

**Top original-gap tokens**

| rank | pos | token | type | gap | weight proxy | signed | ref-only |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 44 | `###` | other | 0.718 | 1.00 | -0.718 | 0.099 |
| 2 | 0 | `To` | word | 0.308 | 0.49 | -0.308 | 0.005 |
| 3 | 111 | `\(` | other | 0.294 | 0.47 | 0.294 | 0.268 |
| 4 | 226 | `\|` | other | 0.220 | 0.38 | -0.220 | 0.001 |
| 5 | 182 | `Output` | word | 0.183 | 0.33 | -0.183 | 0.095 |
| 6 | 183 | `for` | word | 0.177 | 0.32 | -0.177 | 0.104 |
| 7 | 119 | `\(` | other | 0.170 | 0.31 | 0.170 | 0.026 |
| 8 | 178 | `).\n\n` | other | 0.128 | 0.26 | 0.128 | 0.044 |

**Top purified-gap tokens**

| rank | pos | token | type | gap | weight proxy | signed | ref-only |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 44 | `###` | other | 0.619 | 1.00 | -0.718 | 0.099 |
| 2 | 0 | `To` | word | 0.303 | 0.54 | -0.308 | 0.005 |
| 3 | 226 | `\|` | other | 0.219 | 0.42 | -0.220 | 0.001 |
| 4 | 119 | `\(` | other | 0.145 | 0.31 | 0.170 | 0.026 |
| 5 | 22 | `and` | word | 0.117 | 0.27 | -0.118 | 0.001 |
| 6 | 182 | `Output` | word | 0.087 | 0.23 | -0.183 | 0.095 |
| 7 | 178 | `).\n\n` | other | 0.083 | 0.22 | 0.128 | 0.044 |
| 8 | 31 | `if` | word | 0.079 | 0.22 | 0.085 | 0.006 |

**Top question-conditioned tokens**

| rank | pos | token | type | gap | weight proxy | signed | ref-only |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 44 | `###` | other | 0.619 | 1.00 | -0.718 | 0.099 |
| 2 | 8 | `functions` | word | 0.613 | 0.99 | 0.000 | 0.613 |
| 3 | 2 | `which` | word | 0.458 | 0.77 | 0.069 | 0.527 |
| 4 | 46 | `A` | word | 0.340 | 0.59 | -0.000 | 0.340 |
| 5 | 26 | `have` | word | 0.319 | 0.56 | -0.105 | 0.214 |
| 6 | 0 | `To` | word | 0.303 | 0.54 | -0.308 | 0.005 |
| 7 | 3 | `of` | word | 0.284 | 0.51 | 0.039 | 0.323 |
| 8 | 183 | `for` | word | 0.280 | 0.51 | -0.177 | 0.104 |

### 写作结论

- 个案支持 PGTM 的机制直觉：高 gap token 经常落在计算动作、变量/数值和解题结构转换处，说明 privileged context 的影响确实能定位一部分有学习价值的位置。
- 个案也暴露边界：question-conditioned/reference-only top token 中会出现题面数字、普通名词或 Markdown 标题，说明 high-gap 不等于纯 reasoning token。
- 三个诊断输出均缺少 boxed/#### answer marker；这与主实验中的 missing marker/empty 问题一致，支持论文把 dense anchor、schedule 和 format guardrail 写成 PGTM 的必要稳定化组件。
- 局限：这里只是 3 个 qualitative examples，不能替代统计结论；它的作用是解释机制和失败模式，而不是证明性能显著性。
