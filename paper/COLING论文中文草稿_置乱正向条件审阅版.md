# Privileged-Gap Token Weighting for Selective On-Policy Distillation

中文题名：**基于特权间隙的 Token 级选择性 On-Policy 蒸馏**

> **审阅状态：置乱对照已补齐。** 本稿记录三颗匹配 seed 的 completion 内置乱结果，并作为 `COLING论文中文草稿_v2.md` 的数据与叙事核对稿。本稿不替代投稿版 LaTeX，也不把置乱结果解释为精确 token 定位能力。

## 摘要

本文研究 privileged on-policy self-distillation 中，蒸馏监督应如何在一条学生 completion 内分配。现有 dense 目标对全部有效 token 等权蒸馏，无法利用 privileged context 对不同位置判断敏感性不同这一信息。我们提出 PGTM-weighted：比较 privileged teacher 与 blind teacher 对学生已生成 token 的预测差异，并将该 privileged gap 映射为连续 token 权重，用于调节仍然指向 privileged teacher 的 JSD 蒸馏目标。

在六个数学推理基准上，PGTM-weighted 在固定 200-step 预算、四个 matched seeds 中相对 Dense JSD 平均提升 3.90 pp。为检验该提升是否来自非均匀监督强度，我们在每条 completion 内随机置乱最终权重，同时保持每个样本的权重多重集合、总权重、长度、训练预算和 clipping 规则不变。三 seed 汇总中，置乱条件下的 PGTM weighted 相对 Original 平均提升 1.00 pp，metric-empty/unparseable count 从 3614.3 降至 3219.7。该结果支持 privileged gap 暴露出具有短程训练价值的候选 token-level supervision signal，但不支持把它解释为精确的 token 位置探测器。gap taxonomy 同时表明该信号不是纯 reasoning-token detector；它更适合作为 privileged-sensitive 的带噪声监督强度信号。600-step 和 1030-step 结果进一步显示，短预算选择性收益不能直接外推为长程训练优势。本文因此将 PGTM-weighted 定位为固定短预算下的 token-level selective OPSD 方法，而非 dense distillation 的普适替代方案。

## 1. 引言

On-policy self-distillation（OPSD）让学生先从普通 prompt 采样，再由能访问参考答案或解题信息的 privileged teacher 在同一轨迹上提供逐 token soft supervision。这个范式覆盖学生当前策略附近的行为分布，但通常仍把一条 completion 内所有有效 token 等权处理。

本文关注一个更细粒度的问题：当 privileged context 改变教师对不同 token 的判断程度不同时，蒸馏强度是否应在 completion 内重新分配？Dense privileged distillation 无法区分决策、代数转换、答案定位、普通语言和格式 token 的潜在监督效用；样本级 curriculum 也不能回答同一条轨迹内部应如何分配监督。

PGTM-weighted 以 paired privileged/blind contrast 构造这一分配。对学生实际生成的 token，若 privileged context 显著改变教师赋予该 token 的概率，PGTM-weighted 就赋予该位置更高的 JSD 权重。该定义不要求人工 span 标注，也不把高 gap 等同于“推理 token”；它只把 privileged sensitivity 作为可学习的选择性监督信号。

方法主张的关键并非“任何稀疏化都有用”，而是 privileged gap 给出的**位置分配**有信息。为此，我们构造 within-completion permutation control：仅置乱一条 completion 内最终 token weight 的位置。它保持每个样本的权重集合与总尺度不变，因而直接排除样本级重加权、长度和整体权重质量差异。若原始排序优于置乱排序，结果只能支持一个受限结论：在当前固定预算协议下，privileged-sensitive 位置比同一组随机重排的位置更适合接受强蒸馏。

本文贡献如下：

1. 提出 PGTM-weighted，一种不依赖人工 span 标注的 privileged-gap token weighting 方法；它以同一 on-policy completion 上的 privileged/blind paired contrast 分配 JSD 蒸馏强度，同时保持 privileged teacher 的优化方向。
2. 在固定 200-step 数学 OPSD 协议中报告四 seed、六基准的可重复短预算收益，并使用 completion 内权重置乱对照检验该收益是否依赖 privileged gap 的 token 位置。
3. 划定方法边界：gap 不是纯 reasoning-token detector；600-step 的读数仅具方向性，1030-step 结果不支持把固定选择性权重外推为长程通用准则。

## 3. 方法（核心定义）

对学生生成的 completion $\hat y_{1:T}$，记 privileged 与 blind teacher 在位置 $t$ 对目标 token $\hat y_t$ 的条件分布分别为 $q_t^c$ 与 $q_t^0$。PGTM-weighted 使用目标 token 的绝对 log-probability gap：

$$
g_t = \left|\log q_t^c(\hat y_t)-\log q_t^0(\hat y_t)\right|,
\qquad
w_t = 1-\exp(-g_t/\tau).
$$

令 $d_t=\mathrm{JSD}_{0.5}(p_{\theta,t},q_t^c)$，则主目标为：

$$
\mathcal L_{\mathrm{PGTM}}=
\frac{1}{\sum_t m_t}\sum_t m_t\operatorname{clip}_{0.05}(w_t d_t).
$$

测试时学生不访问 privileged context。这里的高权重含义是“教师判断对特权信息敏感”，而非人类定义的推理 span。

### 3.3 Completion 内置乱对照

为检验权重位置，我们对每个样本 $i$ 的有效 completion 位置集合 $V_i$ 采样一个置换 $\pi_i$，并替换为：

$$
\tilde w_{i,t}=w_{i,\pi_i(t)},\quad t\in V_i.
$$

padding 与 prompt 不参与置乱。因而 $\{\tilde w_{i,t}:t\in V_i\}=\{w_{i,t}:t\in V_i\}$：每个 completion 的权重多重集合、均值、总量、长度与所有训练超参数均保持不变，只有哪一个 token 接收高权重发生变化。该对照检验的是实现中包含 `clip(w_t d_t)` 的完整 PGTM-weighted 配方；它不声称分离 clipping interaction 之外的纯理论 token value。

## 4. 实验设置

主实验使用 Qwen2.5-Math-1.5B 与 NuminaMath 派生的 privileged OPSD 数据。评测覆盖 GSM8K、MATH、Minerva Math、Gaokao 2023 EN、College Math 和 OlympiadBench；主指标为六基准 accuracy 的非加权宏平均，辅助指标为六基准总计的 metric-empty/unparseable count。

所有 200-step PGTM-weighted、Dense JSD 和 completion 内置乱实验使用相同数据、初始化、max completion length=512、seed、有效 batch size=8 与评测脚本。置乱对照严格沿用原始 PGTM-weighted 的 physical batch=2、gradient accumulation=4；因此它不是改变 batch 协议的控制。

## 5. 结果

### 5.1 固定短预算下的主结果

在 200-step、四 seed matched 对比中，原始 PGTM-weighted 的平均 macro accuracy 为 28.39，Dense JSD 为 24.50（+3.90 pp）；平均 metric-empty/unparseable count 从 4550.5 降至 3671.8。这个结果建立了固定短预算下的经验优势，但本身尚不能区分 privileged gap 的位置价值与任意非均匀加权。

| Seed | Dense JSD | PGTM-weighted | Delta Acc | Dense Metric-empty | PGTM Metric-empty |
|---:|---:|---:|---:|---:|---:|
| 42 | 26.00 | 27.65 | +1.65 | 4308 | 3844 |
| 43 | 25.82 | 30.35 | +4.53 | 4223 | 3255 |
| 44 | 22.30 | 28.18 | +5.88 | 4928 | 3653 |
| 45 | 23.87 | 27.38 | +3.52 | 4743 | 3935 |
| Mean | 24.50 | 28.39 | +3.90 | 4550.5 | 3671.8 |

### 5.2 权重位置是否有信息？

**表 2：completion 内置乱消融。** Original 与置乱条件下的 PGTM weighted 在每个样本内使用完全相同的最终权重集合；仅高权重对应的 token 位置不同。

| Seed | Original | PGTM weighted (permuted) | Delta Acc | Original Metric-empty | PGTM Metric-empty (permuted) |
|---:|---:|---:|---:|---:|---:|
| 43 | 30.35 | **31.65** | **+1.30** | 3255 | 2881 |
| 44 | 28.18 | **28.77** | **+0.59** | 3653 | 3338 |
| 45 | 27.38 | **28.50** | **+1.12** | 3935 | 3440 |
| Mean | 28.64 | **29.64** | **+1.00** | 3614.3 | 3219.7 |

三颗匹配随机种子上，置乱条件下的 PGTM weighted 均优于 Original，平均提升 1.00 pp，且 metric-empty/unparseable count 从 3614.3 降至 3219.7。由于两者逐样本保留相同权重多重集合和总尺度，这一差异支持 privileged gap 暴露出具有训练价值的候选 token-level supervision signal，但不支持 privileged gap 已经提供了可解释的 token 位置排序。该结论的范围仅限于当前 200-step、数学 OPSD、`clip(w_td_t)` 的实现配方；它不证明随机置乱在所有任务或训练时长下都成立。

### 5.3 机制诊断与边界

gap taxonomy 与定性案例说明，high-gap token 会覆盖计算动作、数值、变量、结构转换以及部分格式 token。因此 PGTM-weighted 不应被表述为 rationale extractor；其可信解释是 privileged context 对教师预测的局部敏感性提供了无需人工标注的候选 token-level supervision signal。

600-step floor-to-dense schedule 相对 Dense JSD 的平均提升为 2.50 pp，但 seed 方差较大，只作为中程方向性读数。1030-step 中 fixed weighting 与所测 schedule 均落后于 Dense JSD，表明当前选择性策略不是长程通用终点。我们将这一现象解释为：选择性集中监督可能在预算受限的早期优化中有益，但长期训练仍需要更稳健的 coverage、尺度和格式控制。

## 6. 局限性

本文的正向定位仅针对 Qwen2.5-Math-1.5B、数学数据、六个数学评测和固定短预算。PGTM-weighted 使用的 privileged gap 不是纯 reasoning-token detector，不能用于 faithful rationale extraction。completion 内置乱对照即便正向，也只能支撑当前实现配方中 gap 位置的经验价值，不能将其外推为无关任务、任意模型尺度或无限训练步数下的普适规律。

长程实验揭示了更明确的边界：600-step 只提供方向性结果，1030-step 不支持固定选择性权重作为最终训练目标。未来工作需要考察与 dense coverage、训练阶段、loss scale、答案 marker 和 artifact 控制相互作用的自适应选择性策略。

## 7. 结论

PGTM-weighted 将 privileged/blind teacher 对同一 on-policy completion 的差异转化为 token-level 蒸馏权重。在固定短预算数学 OPSD 中，它在四 seed、六基准上取得可重复的经验收益；completion 内置乱对照进一步表明，具有训练价值的候选监督信号不依赖原始权重序列的精确位置对齐，但当前证据不足以支持精确 token 定位。

本文不将高 gap 解释为纯 reasoning token，也不将短预算结果包装成长程普适胜出。更受限、也更可检验的结论是：privileged sensitivity 可以在固定预算下提供有用的 token-level selective supervision signal；其对训练时长、目标尺度和输出形式的依赖仍是开放问题。

## 审稿前替换清单

- [x] 完成 seed 43/44/45 的置乱对照，并将表 2 的数据替换为三 seed 实测数值。
- [x] 将置乱结果解释为非均匀加权信号的支持证据，而不声称其验证了精确 token 位置排序。
- [ ] 不写“已排除 loss-scale / clipping 影响”，除非完成完全匹配的独立控制。
- [ ] 长程负结果保留为局限性，不作为方法失效的因果解释。
