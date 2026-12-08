# 自蒸馏最新方法调研报告

日期：2026-07-06  
范围：重点覆盖 2026 年 OPSD / on-policy self-distillation 及其直接后续，尤其关注与 PGTM、ECSD 相关的 token 权重、PMI/gap、特权信息净化、错误条件化、课程/分流机制。

## 0. 执行摘要

你的 PGTM/ECSD 方向处在一个正在快速收敛的研究热点上。2026-05 到 2026-07 出现的一组论文几乎都在修正同一个问题：标准 OPSD 把 privileged teacher 的全轨迹 token-level 信号直接蒸馏给 student，但这些信号并不总是可靠。最新工作分别从 teacher exposure、token span routing、PMI 反转、reference shortcut purification、trajectory filtering、representation-level distillation、skill/hindsight context 等角度改造 OPSD。

对你的方法最关键的结论：

1. PGTM 的“有/无特权信息的 per-token gap”仍然是一个强定位，但必须正面回应 AntiSD 和 Purified OPSD。AntiSD 已经用 PMI 做 signed reversal；Purified OPSD 在 2026-07-02 进一步提出 reference-only teacher 来剥离 reference-induced shortcut。这两篇会是审稿人最可能拿来挑战 PGTM novelty 的工作。
2. PGTM 的主要差异化不应只说“我也用 PMI/gap”，而应强调：PGTM 使用 teacher-with-PI vs teacher-without-PI 的 unsigned token importance weighting，不改变蒸馏方向；AntiSD 是 signed anti-distillation；Purified OPSD 是净化 teacher target distribution。更好的叙事是：PGTM 是“token-level importance routing / weighting”，而不是“PMI target construction”。
3. 建议把 PGTM 升级为 PGTM-v2：加入 reference-only/control teacher，计算“question-conditioned privileged gap”，避免把 reference 模板或捷径 token 误当成高价值 token。
4. ECSD 与 SGSD/OPID 很相近，但有一个好差异：你不是检索外部 skill，而是从 student error rollout 中生成 error-conditioned experience summary。建议把 ECSD 定位为“error-conditioned privileged context generation”，而不是普通 skill retrieval。
5. 实验上必须加入跨场景验证，尤其是 code generation 或 agentic reasoning。因为 PGTM 相对 AntiSD 的核心卖点是 unsigned weighting 不依赖“高 PMI token 是 shortcut”这个数学领域假设。

## 1. 你的方法定位

### PGTM

当前 PGTM 的核心是：

```
g_t = | log q(y_t | x, c, y_<t) - log q(y_t | x, y_<t) |
w_t = f(g_t)
L = sum_t w_t * distillation_loss_t
```

这里 `c` 是 GT solution、hint、experience summary 等特权信息。PGTM 不直接判断 token 是 shortcut 还是 reasoning token，只把有/无 PI 条件下预测变化大的 token 视为“信息增益大、值得重点蒸馏”。

### ECSD

ECSD 的核心是按 pass@k 分流：

- 全错题：生成 error-conditioned experience summary，再做 OPSD / JSD；
- 部分对题：用 GRPO 强化已有正确路径；
- 全对题：跳过或轻量保持。

它不是简单课程学习，而是“错误状态驱动的训练策略选择”。这和 2026 年新论文中的 frontier weighting、skill-conditioned distillation、hindsight distillation 很接近。

## 2. 最新论文地图

| 论文 | 日期 | 核心机制 | 与 PGTM/ECSD 的关系 | 风险/启发 |
|---|---:|---|---|---|
| Self-Distilled Reasoner / OPSD | 2026-01 / v3 2026-03 | 同一模型分 teacher/student，teacher 看 privileged trace，student 只看 question，在 student rollout 上做 per-token divergence | 基础范式 | 你的方法是 OPSD 后处理/加权，而不是新范式本身 |
| PACED | 2026-03 / v3 2026-04 | 按 pass rate `p(1-p)` 聚焦能力边界，forward-then-reverse KL | 与 ECSD 的 pass@k 分流高度相关 | PGTM 可叠加 sample-level PACED 权重 |
| TRACE | 2026-05-11 | 只在 critical spans 上蒸馏，其余 token 走 GRPO，KL warm-up 后衰减 | 与 PGTM token-level 权重同方向 | 可作为“hard span routing”基线；PGTM 是自动软权重 |
| ATESD | 2026-05-12 / v3 2026-06-09 | 动态控制 teacher 能看到多少 reference reasoning | 与 PGTM 正交 | PGTM 可加 exposure ratio，避免 teacher 过强 |
| AntiSD | 2026-05-12 | 用 PMI 分析 privileged context 带来的 shortcut，反向拉开 student 和 teacher | PGTM 最直接竞品 | 必须做 signed vs unsigned、数学 vs 代码/对话的差异实验 |
| OGLS-SD | 2026-05-12 / v2 2026-05-29 | 用成功/失败轨迹构造 outcome-guided logit steering，校准 teacher logits | 与 ECSD/PGTM 的 outcome gating 相关 | 可借鉴 outcome-discriminative teacher calibration |
| AVSD | 2026-05-20 | 多 privileged views，分离 cross-view consensus 和 view-specific residual | 与 PGTM 的有/无 gap 互补 | 可把 PGTM 扩展到 multi-view gap/consensus |
| SGSD | 2026-05-27 | 检索 skill-mistake pairs，多 teacher，验证 polarity 后 gated distillation | 与 ECSD 非常相关 | ECSD 要强调 error summary 是 on-policy 生成、非外部 skill memory |
| FiRe-OPD | 2026-06-01 / v2 2026-06-04 | 先过滤低质量 trajectory，再对保留轨迹内 token soft reweight | 与 PGTM 强相关 | PGTM 可作为 FiRe 的 token reweight module |
| SDPG | 2026-06-02 | GRPO verifier advantage + exact full-vocab reverse KL + reference KL | 与 PGTM 可叠加 | 可作为强 baseline，测试 PGTM 是否超越 uniform exact KL |
| OPRD | 2026-06-04 / v4 2026-06-20 | 从 output-space KL 转到 hidden-state representation distillation | 正交但强 baseline | PGTM 可考虑 representation gap，减少 vocab KL 方差 |
| OPID | 2026-06-25 | 从完成的 on-policy trajectory 抽取层级 hindsight skills，注入上下文重打分得到 logprob shift | 与 ECSD 高相关 | ECSD 可以借鉴 step-level critical routing |
| Denser != Better | 2026-07-02 | dense self-distillation 可加速域内特化，但会放大 drift、forgetting、格式 artifact | 对所有 OPSD 方法的警告 | PGTM 的稀疏/软权重可作为 antidote，但要实验证明 |
| Purified OPSD | 2026-07-02 | reference-only teacher 剥离不可迁移 reference shortcut，再用 PMI 构造净化 target | PGTM 最危险的新近邻 | 强烈建议纳入 PGTM-v2，并在论文中正面对比 |

## 3. 最值得细读的相邻方法

### 3.1 Purified OPSD：对 PGTM 最重要的新论文

Purified OPSD 指出标准 OPSD 在 long-CoT 模型上会破坏反思式推理能力，根因是 teacher signal 被 reference-induced component 主导。它构造 reference-only teacher，即 teacher 只看 reference、不看 question，用来隔离不可迁移的 reference shortcut；再把剩余信号转成 PMI target distribution。

对 PGTM 的直接影响：

- PGTM 的 `|log q(x,c) - log q(x)|` 可能会把 reference 模板、答案格式、特定 shortcut 也赋高权重。
- 审稿人可能问：你的 high gap token 到底是 question-conditioned correction，还是 reference-induced memorization？
- 这是 PGTM 当前最需要补强的点。

建议的 PGTM-v2：

```
u_t = log q(y_t | x, c, y_<t) - log q(y_t | x, y_<t)
r_t = log q(y_t | c, y_<t) - log q(y_t | empty, y_<t)
g_t_purified = max(0, |u_t| - lambda * |r_t|)
```

或者更干净地定义：

```
question_conditioned_gap =
  | [log q(y_t | x, c, y_<t) - log q(y_t | c, y_<t)]
    - [log q(y_t | x, y_<t) - log q(y_t | empty, y_<t)] |
```

这能把 PGTM 从“任意 privileged gap”升级为“question-conditioned privileged gap”。代价是多一个 reference-only/control forward；但可以先做离线 ablation，不必立刻放进主训练。

### 3.2 AntiSD：同一 PMI 量，方向相反

AntiSD 的发现是：数学 reasoning 中 privileged context 会提高 structural/connective/verifiable claim token 的 teacher confidence，却压低 “Wait/Let/Maybe”等 deliberation token；因此他们反向优化，让 student 远离 teacher 的 shortcut-like token。

PGTM 与 AntiSD 的差异：

- AntiSD 假设 signed PMI 的正负与 shortcut/deliberation 有稳定语义；
- PGTM 不判断符号语义，只把 gap 当作信息量/依赖度；
- AntiSD 更像“反捷径正则”，PGTM 更像“关键 token 的蒸馏资源分配”。

你需要的关键实验：

1. 数学：PGTM vs AntiSD 可能接近，甚至 AntiSD 占优；
2. 代码：高 PMI token 很可能是 API、变量、边界条件，不应被反向惩罚，PGTM 应胜出；
3. 对话/agent：不存在稳定 shortcut/deliberation 二分，PGTM 的 unsigned 假设更稳。

### 3.3 FiRe-OPD / TRACE：token-level selective OPD 已成趋势

FiRe-OPD 和 TRACE 都支持你的核心判断：全 token KL 不是好选择，OPD 需要选择哪些 trajectory 和哪些 token 值得学。

区别在于：

- TRACE 依赖 critical span annotation 或 self-annotation，属于 hard routing；
- FiRe-OPD 先过滤 trajectory，再做 token soft reweight；
- PGTM 可以被定位成一种无需人工 span 标注的 token soft weighting 信号。

建议加入 FiRe-style 两级权重：

```
L = trajectory_quality_weight(x, y_hat) *
    sum_t pgtm_token_weight_t * token_distill_loss_t
```

trajectory 维度可用 verifier correctness、length sanity、format validity、pass@k frontier weight；token 维度继续用 purified PGTM gap。

### 3.4 PACED：ECSD 的 sample-level 理论支撑

PACED 的核心是 pass rate 两端的蒸馏梯度 SNR 都差，最好学 `p` 处于中间区域的样本。ECSD 已经按 pass@k 做策略分流，但可以更精细：

- `pass@k = 0`：EC-OPSD，但不要无限加权；可根据 teacher correction confidence 再筛；
- `0 < pass@k < 1`：GRPO + PGTM，最适合；
- `pass@k = 1`：跳过或 0.1x stability loss。

建议把 sample weight 设为：

```
w_sample = (p + eps)^alpha * (1 - p + eps)^beta
```

再和 PGTM token weight 相乘。这样你能把失败的 sample-level curriculum 转化为“连续、无阶段切换、由 pass-rate SNR 支撑”的 sample weighting。

### 3.5 SGSD / OPID：ECSD 的邻居

SGSD 从 skill-mistake pairs 检索技能，构造多 teacher pool，并用 verifier 验证 teacher polarity。OPID 从完成的 on-policy trajectory 中抽取 episode-level/step-level hindsight skill，再用 skill-augmented context 重打分同一 response，logprob shift 作为 token-level advantage。

ECSD 的机会：

- 不要只叫 error summary；应叫 error-conditioned privileged context。
- 让 summary 对同一 student rollout 重打分，得到 `log q(x, s) - log q(x)`，这与 PGTM 完全兼容。
- 借鉴 OPID 的 critical-first routing：如果能定位错误步骤，就用 step-level summary；否则用 episode/problem-level summary。

## 4. 对 PGTM 的改进建议

### 4.1 PGTM-v2：Purified Privileged-Gap Token Masking

动机：避免高 gap 被 reference-only shortcut 污染。

最小实现：

1. 保持原 PGTM 的 `q(x,c)` 和 `q(x)` forward；
2. 额外加一个 `q(c-only)` 或 `q(reference-only)` control teacher；
3. token weight 用 `|q(x,c)-q(x)|` 减去 reference-only contribution；
4. 和原 PGTM-exp_saturate 做 ablation。

推荐 ablation：

- PGTM-original；
- PGTM-purified-subtract；
- PGTM-purified-ratio；
- Purified OPSD target；
- AntiSD。

### 4.2 加入 polarity / outcome gate，但保持 unsigned 主叙事

PGTM 不应该盲目学习所有 high-gap token。可以从 OGLS-SD/SGSD 借一个轻量 gate：

```
gate_t = 1 if teacher direction is outcome-consistent and entropy is sane else 0
w_t = gate_t * f(g_t)
```

可用简单 proxy：

- teacher entropy 不过低，避免 collapsed shortcut；
- rollout outcome 与 teacher shift 方向一致；
- high gap token 不集中在格式模板、结束符、重复 token。

### 4.3 PGTM + PACED：sample-token 二维权重

把训练权重拆成两层：

```
L = w_sample(pass@k) * sum_t w_token(g_t) * loss_t
```

这能直接回应你之前 sample-level curriculum 失败：不是完全放弃 sample difficulty，而是把它变成连续权重，不做阶段切换、不改变数据分布。

### 4.4 PGTM + ECSD：错误条件化 gap

对于全错题，ECSD 生成 summary `s` 后，不只做 JSD/OPSD；直接计算：

```
g_t_error = | log q(y_t | x, s, y_<t) - log q(y_t | x, y_<t) |
```

这会让 PGTM 从“GT/hint-conditioned gap”扩展到“error-conditioned gap”。这个方向很有辨识度：不是 reference 给答案，而是错误诊断改变哪些 token。

## 5. 建议的实验矩阵

### 主实验

| 方法 | 目的 |
|---|---|
| GRPO / RLVR | 稀疏奖励基线 |
| OPSD / uniform privileged distillation | 标准自蒸馏基线 |
| SDPG | 强 RL+OPSD baseline |
| AntiSD | PMI signed reversal 直接竞品 |
| Purified OPSD | PMI/reference purification 直接竞品 |
| FiRe-OPD 或 TRACE | token-selective OPD 竞品 |
| PGTM-original | 当前方法 |
| PGTM-purified | 推荐主方法 |
| PGTM-purified + PACED | 推荐增强版 |
| ECSD + PGTM-error-gap | 高风险高收益版本 |

### 必做 ablation

1. gap 定义：original / reference-subtracted / question-conditioned / entropy-normalized；
2. weight 函数：linear / rank / exp-saturate / top-k mask；
3. 符号：unsigned PGTM / signed AntiSD / positive-only / negative-only；
4. sample 权重：uniform / PACED `p(1-p)` / ECSD pass@k 分流；
5. teacher exposure：full / ATESD-style partial / random crop；
6. token 类型分析：数字、变量、API、连接词、deliberation marker、答案 token、EOS。

### 跨场景验证

强烈建议不要只做数学。PGTM 的最大卖点需要跨场景才能体现。

| 场景 | 预期 |
|---|---|
| 数学推理 | PGTM 接近或略优 AntiSD；Purified PGTM 应更稳 |
| 代码生成 | PGTM 应明显优于 AntiSD，因为 high-gap API/token 不该被惩罚 |
| Agent/WebShop/ALFWorld | ECSD/OPID-style hindsight gap 可能有效 |
| OOD benchmark | 检查 Denser != Better 提到的 drift/format artifact |

## 6. 论文叙事建议

建议标题方向：

> Distilling What Matters: Question-Conditioned Privileged-Gap Weighting for On-Policy Self-Distillation

核心 claim 不要写得太宽。建议写：

1. 标准 OPSD 的问题不是 teacher 是否有 privileged information，而是 privileged signal 在 token 维度高度异质；
2. 现有 signed PMI 方法依赖领域假设，容易把有用 high-gap token 当成 shortcut；
3. PGTM 用 question-conditioned privileged gap 做 unsigned importance weighting，在不改变 teacher direction 的前提下选择性分配蒸馏强度；
4. 与 sample-level frontier weighting 和 error-conditioned context 正交，可形成 sample-token-context 三维自适应自蒸馏。

最需要防守的 novelty 点：

- AntiSD 已用 PMI：回应是 signed reversal vs unsigned weighting，且 PGTM 不依赖 shortcut/deliberation 二分；
- Purified OPSD 已做 reference-only teacher：回应是 target purification vs weight purification；PGTM 可吸收 reference-only control，但目标仍是 token importance weighting；
- FiRe/TRACE 已做 token selection：回应是 PGTM 的 selection signal 来自模型自身的 privileged dependency gap，不依赖 span annotation 或外部规则。

## 7. 下一步优先级

1. 先实现 PGTM-purified 离线打分，不训练，只画 token heatmap。目标是证明 reference-only subtraction 会去掉格式/答案模板 token，保留关键推理 token。
2. 做 signed/unsigned token-type breakdown，尤其比较数学和代码。这个图会直接支撑 PGTM 相对 AntiSD 的核心论点。
3. 把 `w_sample = p(1-p)` 加到当前 PGTM 训练脚本，优先做低成本 ablation。
4. 对 ECSD 的 summary 做 logprob-shift 分析：`log q(x,s)-log q(x)` 是否集中在错误步骤附近。如果是，ECSD+PGTM 是很有力的新故事。
5. 把 Denser != Better 的 drift 指标纳入诊断：response length、empty rate、format artifact frequency、parameter delta norm、OOD score。

## 8. 参考文献与链接

- Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models. arXiv:2601.18734. https://arxiv.org/abs/2601.18734
- PACED: Distillation and On-Policy Self-Distillation at the Frontier of Student Competence. arXiv:2603.11178. https://arxiv.org/abs/2603.11178
- CRISP: Compressed Reasoning via Iterative Self-Policy Distillation. arXiv:2603.05433. https://arxiv.org/abs/2603.05433
- TRACE: Distilling Where It Matters via Token-Routed Self On-Policy Alignment. arXiv:2605.10194. https://arxiv.org/abs/2605.10194
- Adaptive Teacher Exposure for Self-Distillation in LLM Reasoning. arXiv:2605.11458. https://arxiv.org/abs/2605.11458
- Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information. arXiv:2605.11609. https://arxiv.org/abs/2605.11609
- OGLS-SD: On-Policy Self-Distillation with Outcome-Guided Logit Steering for LLM Reasoning. arXiv:2605.12400. https://arxiv.org/abs/2605.12400
- AVSD: Adaptive-View Self-Distillation by Balancing Consensus and Teacher-Specific Privileged Signals. arXiv:2605.20643. https://arxiv.org/abs/2605.20643
- Skill-Conditioned Gated Self-Distillation for LLM Reasoning. arXiv:2605.28791. https://arxiv.org/abs/2605.28791
- Filter, Then Reweight: Rethinking Optimization Granularity in On-Policy Distillation. arXiv:2606.02684. https://arxiv.org/abs/2606.02684
- Self-Distilled Policy Gradient. arXiv:2606.04036. https://arxiv.org/abs/2606.04036
- OPRD: On-Policy Representation Distillation. arXiv:2606.06021. https://arxiv.org/abs/2606.06021
- OPID: On-Policy Skill Distillation for Agentic Reinforcement Learning. arXiv:2606.26790. https://arxiv.org/abs/2606.26790
- Denser != Better: Limits of On-Policy Self-Distillation for Continual Post-Training. arXiv:2607.01763. https://arxiv.org/abs/2607.01763
- Purified OPSD: On-Policy Self-Distillation Without Losing How to Think. arXiv:2607.02234. https://arxiv.org/abs/2607.02234
