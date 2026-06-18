# Privileged-Gap Token Masking (PGTM) for Self-Distillation

> 起草日期：2026-06-15
> 基于 TCOD-style 课程学习实验的失败分析
> 配套文件：`PGTM_experiment_design.md`、`PGTM_phase0_checklist.md`、`overlap_survey_19papers.md`

---

## 1. 动机：课程学习实验的失败与启示

### 1.1 实验回顾

我们在 OPSD（On-Policy Self-Distillation）框架下实施了 TCOD 风格的样本级课程学习实验，将训练数据按 pass@5 分为 easy / medium / hard 三档（阈值 0.6 / 0.2），以三阶段渐进式采样训练模型：Stage 1 仅 easy 样本，Stage 2 按 7:3:0 混合，Stage 3 按 5:3:2 混合。实验数据来自 NuminaMath，基础模型为 Qwen 系列，训练使用 ground-truth teacher（优先 GT solution，空时回退 expert CoT）。

在计算量对齐的条件下（baseline 与 curriculum 均训练 1030 步，且均使用 max_completion_length=1024），**课程学习在所有 6 个 benchmark 上均落后于无课程 baseline**，平均差距达 -4.9pp。需要特别指出的是，初始 baseline@630 的 max_completion_length 仅为 640，这是一个重要的混杂变量，因此在 compute-aligned baseline@1030 中已统一为 1024 以排除该因素干扰。

| Benchmark | Baseline@1030 | Curriculum@1030 | Delta |
|-----------|:-------------:|:----------------:|:-----:|
| GSM8K | 31.2% | 20.1% | -11.1 |
| MATH | 51.2% | 44.1% | -7.1 |
| Minerva Math | 19.1% | 15.8% | -3.3 |
| Gaokao 2023 EN | 35.6% | 32.5% | -3.1 |
| College Math | 41.4% | 40.3% | -1.1 |
| Olympiad Bench | 23.6% | 19.9% | -3.7 |

Baseline 从 630 步增加到 1030 步后性能大幅提升（GSM8K +14.5pp, MATH +8.3pp），而增加同样步数的课程训练反而带来了负面效果。此外，课程模型的 best val_loss 出现在 step 600（恰为 Stage 1 结束处），此后训练 hard 样本反而导致性能退化。

> **注意**：实验早期曾基于不公正的步数对比（Baseline@630 vs Curriculum@1030）得出"课程学习有小幅提升"的初步结论。Compute 对齐后的结果彻底推翻了这一判断——这一认知演变本身印证了公平实验对照的重要性。

### 1.2 失败原因分析

我们对实验失败进行了系统性诊断，归纳出五个根本原因：

**原因一：维度错配 — 任务难度不等于蒸馏难度。** 样本级课程学习的核心假设是"先学简单题再学难题"有助于模型学习。但在自蒸馏框架中，teacher 和 student 是同一模型，区别仅在于 teacher 能看到特权信息（GT solution）。这意味着对每个 token 而言，蒸馏信号的价值取决于"该 token 的预测对特权信息的依赖程度"，而非题目本身的全局难度。一道"简单"题中可能存在关键推理步骤高度依赖 GT solution 的 token，而一道"困难"题中的格式性 token（如"Therefore"、"="）可能完全不依赖特权信息。用 pass@5 衡量的题目难度与蒸馏信号的信息量之间不存在单调关系。

**原因二：阶段切换引发的稳定性-可塑性困境（Stability-Plasticity Dilemma）。** 三阶段课程人为制造了训练数据的分布偏移。Stage 1 中模型在 easy 子集上过拟合（easy 仅 958 条，占总数据 19%），学到了该子集的特定分布。Stage 2  引入 medium 样本时，模型需要重新调整策略但已丧失足够可塑性。Best val_loss 出现在 Stage 1 结束时（step 600/1030）这一事实，直接证明了后续阶段的训练导致了 catastrophic forgetting，而非知识积累。

**原因三：数据多样性损失。** Baseline 的随机 shuffle 在训练全程保持了数据分布的完整多样性。课程学习在每个阶段仅暴露于数据子集，减少了模型在每步可见的有效训练信号。尤其 Stage 1 仅含 easy 样本，而 easy 样本的信息量最低（模型自身已能较好解决），蒸馏信号的信噪比也最低。这导致 Stage 1 的训练本质上是在低信息量信号上做了大量冗余优化。

**原因四：空响应率恶化形成正反馈。** Curriculum 模型的空响应率显著高于 baseline（GSM8K: 74.0% vs 59.7%；MATH: 38.9% vs 29.0%）。我们推测这是因为 Stage 1 的 easy 样本倾向于产生较短 response，模型在此阶段学到了"提前结束"的倾向。进入 Stage 2/3 后，面对更复杂的 medium/hard 题目，模型倾向于输出空响应而非尝试推理，而空响应不产生有效的蒸馏梯度，形成了恶性循环。

**原因五：课程学习对 OPD 优化过程引入了非必要的 inductive bias。** 如原因一所述，pass@5 衡量的题目难度与蒸馏信号的信息量之间不存在单调关系。课程学习通过改变数据分布引入的 inductive bias——"简单题比难题更重要"——实际上误导了优化过程。在 OPD 中，模型应该在全量数据上均匀地学习 teacher 的行为模式，因为 KL 散度的期望是在数据分布上取的，人为扭曲采样比例等价于在错误的目标分布上做优化。这与监督学习中的课程学习不同：后者通过逐步增加任务复杂度来引导模型建立能力层级，而 OPD 的目标是分布对齐，能力层级的假设并不适用。

### 1.3 核心启示

上述分析指向一个统一结论：**样本级的课程学习（按题目全局难度排序训练）与 on-policy self-distillation 的优化目标不兼容。** 蒸馏信号的价值在 token 级别而非 sample 级别变化——同一道题的推理链中，有些 token 的预测高度依赖特权信息（蒸馏价值高），有些几乎不依赖（蒸馏价值低）。正确的课程维度不是"先做哪道题"，而是"每道题中重点学哪些 token"。

---

## 2. 方法：Privileged-Gap Token Masking (PGTM)

### 2.1 核心思想

PGTM 的核心思想可以一句话概括：**用同一模型在有/无特权信息条件下的 per-token 预测差异作为蒸馏权重的依据 — 差异越大的 token，蒸馏信号越强，应该被重点学习。**

具体地，对于 student 生成的一段推理链 $\hat{y} = (y_1, \ldots, y_T)$，我们分别计算 teacher 在两种条件下的 token 级概率分布：

- **有特权信息**：$q^c_t(\cdot) = \pi_\theta(\cdot \mid x, c, \hat{y}_{<t})$，其中 $c$ 是 GT solution 或 hint
- **无特权信息**：$q^\varnothing_t(\cdot) = \pi_\theta(\cdot \mid x, \hat{y}_{<t})$，与 student 看到的完全相同

然后定义 per-token 特权依赖度（gap）：

$$g_t = \big| \log q^c_t(y_t) - \log q^\varnothing_t(y_t) \big| = \big| \text{pmi}(y_t; c \mid x, \hat{y}_{<t}) \big|$$

$g_t$ 的语义：如果 $g_t$ 大，说明看到特权信息 $c$ 后模型对 token $y_t$ 的预测发生了显著变化，即该 token 严重依赖特权信息——这正是 student 自己无法学会、必须依赖 teacher 蒸馏的"关键推理步骤"。反之，$g_t$ 小的 token（标点、格式词、简单推理步骤）蒸馏价值低。这里 $|\cdot|$ 表示绝对值，$g_t$ 是条件点互信息（pointwise conditional PMI）的绝对值。

### 2.2 加权蒸馏

将 gap 映射为权重后，PGTM 的蒸馏 loss 为：

$$\mathcal{L}_{\text{PGTM}}(\theta) = \mathbb{E}_{x, \hat{y} \sim \pi_\theta} \left[ \frac{1}{|\hat{y}|} \sum_{t=1}^{|\hat{y}|} w_t \cdot \text{adv}_t \cdot \big(-\log \pi_\theta(y_t \mid x, \hat{y}_{<t})\big) \right]$$

其中：

- $\text{adv}_t = \big(\log q^c_t(y_t) - \log \pi_\theta(y_t \mid x, \hat{y}_{<t})\big).\text{detach}()$ 是 teacher-student 的 token 级 advantage
- $w_t = f(g_t)$ 是从 gap 到权重的映射函数

权重函数 $f$ 的默认选择为**指数饱和**：$f(g) = 1 - \exp(-g / \tau)$，其中 $\tau$ 是温度超参数。该函数的性质：平滑单调、对极端 gap 值有界（防止个别 outlier token 主导梯度）、$\tau$ 控制饱和速度。

### 2.3 与 AntiSD 的关键区别

PGTM 与 AntiSD (2605.11609) 使用相同的底层度量（条件 PMI），但策略截然相反：

| 维度 | AntiSD | PGTM |
|------|--------|------|
| **PMI 使用方式** | 取符号并翻转：$-\varphi(u_t)$ | 取绝对值作为权重：$f(|u_t|)$ |
| **优化目标** | 让 student 远离 shortcut token（$u_t > 0$）| 让 student 在所有高 gap token 上靠近 teacher |
| **适用假设** | "u_t > 0 的 token 是 shortcut" — 仅在数学推理中成立 | "高 gap 的 token 信息量大" — 无领域特定假设 |
| **与 GRPO 关系** | 作为 advantage 加到 GRPO | 独立 KL 蒸馏项，与 GRPO 正交 |
| **跨场景泛化** | 在代码/对话场景假设不成立 | 无领域假设，天然跨场景 |

这一区别至关重要：AntiSD 的 signed reversal 策略依赖于"shortcut token 应该被惩罚"这一假设，该假设在数学推理中合理（shortcut token 如"Given"、"succeeds"确实是抄答案的信号），但在代码生成（关键 API 调用也是 high-PMI token，但不应被惩罚）和多轮对话（不存在明确的 shortcut/deliberation 二分）中不成立。PGTM 的 unsigned importance weighting 不做这种假设，只关注信息增益的大小，因此通用性更强。

### 2.4 训练算法

PGTM 每个训练步骤的流程：

1. **Student 生成**：$\hat{y} \sim \pi_\theta(\cdot \mid x)$（vLLM on-policy rollout）
2. **Student forward**：计算 $\log \pi_\theta(y_t \mid x, \hat{y}_{<t})$（带梯度）
3. **Teacher-with-hint forward**：计算 $\log q^c_t(y_t) = \log \pi_\theta(y_t \mid x, c, \hat{y}_{<t})$（stop gradient，使用 fixed teacher）
4. **Teacher-without-hint (blind) forward**：计算 $\log q^\varnothing_t(y_t) = \log \pi_\theta(y_t \mid x, \hat{y}_{<t})$（stop gradient，blind teacher prompt 与 student prompt 完全一致）
5. **Gap 计算**：$g_t = |\log q^c_t(y_t) - \log q^\varnothing_t(y_t)|$
6. **权重映射**：$w_t = 1 - \exp(-g_t / \tau)$
7. **加权蒸馏 loss**：$\mathcal{L} = -\frac{1}{T}\sum_t w_t \cdot \text{adv}_t \cdot \log \pi_\theta(y_t \mid x, \hat{y}_{<t})$

每步总计 3 次 forward pass（1 student + 2 teacher），低于 AVSD 的 4 次（1 student + 3 teacher views）。注意：在 fixed_teacher 模式下，blind teacher 使用 base model 权重（禁用 LoRA adapter），与学生权重不同，因此需要独立的 forward pass；若切换为 dynamic teacher 模式，blind teacher 与 student 共享参数，可直接复用 student forward 的结果（$\log q^\varnothing_t(y_t) = \log \pi_\theta(y_t \mid x, \hat{y}_{<t}).\text{detach}()$），此时仅需 2 次 forward pass。

### 2.5 为什么 PGTM 是正确的课程学习替代

将 PGTM 理解为一种 **implicit token-level curriculum**：

- **不需要预定义难度标签**：gap 信号在训练过程中自适应计算，无需离线 pass@5 估计
- **不改变数据分布**：所有样本以相同概率被采样，避免了阶段切换导致的 catastrophic forgetting
- **细粒度聚焦**：同一道题中，关键推理步骤（高 gap token）获得多倍蒸馏权重，格式性 token（低 gap token）获得均匀权重。这等价于在每个样本内部自动识别"值得重点学习的位置"
- **与 OPD 目标一致**：加权后的优化目标仍然是最小化 student-teacher KL 散度，只是对不同 token 赋予了不同重要性。这与 KL 散度作为 divergence measure 的性质不冲突
- **无空响应恶化风险**：模型不被引导产生更短 response，因为权重仅取决于 token 的特权依赖度而非位置或题型

---

## 3. 实验设计

### 3.1 实验 1：方法有效性验证（主实验）

**目的**：验证 PGTM 是否优于 uniform weighting baseline 和其他竞争方法。

**方法矩阵**：
1. **OPSD baseline**：无特权信息蒸馏（固定 $\alpha=0$）
2. **Uniform privileged distillation**：有特权信息但 $w_t = 1$（即标准 OPSD with GT teacher）
3. **AntiSD**：signed reversal $-\varphi(u_t)$
4. **PGTM-linear**：$w_t = g_t$
5. **PGTM-exp_saturate**（默认）：$w_t = 1 - \exp(-g_t / \tau)$
6. **PGTM-rank**：$w_t = \text{rank}(g_t) / T$

**Setup**：
- 模型：Qwen3-4B-Instruct
- 数据：DAPO-Math-17k
- 训练步数：200
- 评测：AIME 2024/25, MATH 500, GSM8K

### 3.2 实验 2：PGTM vs 样本级课程学习（直接回应失败实验）

**目的**：证明 token-level 课程优于 sample-level 课程。

**对比**：
1. Baseline@1030（无课程，全量 shuffle）
2. 三阶段课程@1030（复现之前的实验）
3. PGTM@200（token 级加权）
4. PGTM@1030（token 级加权，与 baseline 计算量对齐）

**预期**：PGTM@1030 > Baseline@1030 > Curriculum@1030。

### 3.3 实验 3：跨场景验证（PGTM vs AntiSD 的核心差异化）

**目的**：证明 PGTM 在 AntiSD 假设不成立的场景上具有优势。

| 场景 | 数据 | 评测 | 预期 |
|------|------|------|------|
| 数学推理 | DAPO-Math-17k | AIME 24/25, MATH | PGTM ≈ AntiSD |
| 代码生成 | CodeAlpaca-20k | MBPP+, HumanEval | **PGTM > AntiSD** |
| 知识问答 | MMLU-pro (train) | MMLU | PGTM ≥ AntiSD |

**关键可视化**：对每个场景，绘制 $u_t$ 的 token-type 分布图，验证"u_t > 0 = shortcut"假设是否成立。在代码场景中，预期高 $u_t$ 的 token 包含有意义的 API 调用和变量命名（非 shortcut），此时 AntiSD 的 signed reversal 会错误惩罚这些 token。

### 3.4 实验 4：正交叠加

**目的**：验证 PGTM 与现有方法的正交可叠加性。

| 组合 | 描述 | 预期 |
|------|------|------|
| PGTM alone | Token 级加权 | 基线 |
| + SDPG positive-advantage gating | 仅在正 advantage 轨迹上蒸馏 | 叠加提升 |
| + PACED forward→reverse KL 双阶段 | 早期 mode-covering，后期 mode-seeking | 叠加提升 |
| + ATESD global $\alpha$ | 全局 exposure 控制 + token 级加权 | 叠加提升 |

### 3.5 实验 5：可解释性分析

**Privileged Dependency Heatmap**：对典型推理 trace 生成 $g_t$ 热力图。预期观察到：数学场景中，高 $g_t$ 集中在关键推理步骤（"Let $x = \ldots$"、"Therefore"、答案 token）；代码场景中，高 $g_t$ 集中在关键 API 选择和算法决策点。

**Token-type breakdown**：按 token 类别统计平均 $g_t$，验证 gap 信号的可解释性。

---

## 4. 论文叙事

**Title**: *Distilling What Matters: Token-Level Privileged-Gap Weighting for On-Policy Self-Distillation*

**One-sentence pitch**: Standard on-policy self-distillation treats all tokens equally, but we show that weighting the distillation loss by the per-token divergence between a teacher with and without privileged information identifies the tokens that matter most — yielding consistent improvements over uniform distillation and sign-reversed alternatives, particularly in domains where the "shortcut" assumption does not hold.

**Story arc**:
1. 样本级课程学习在 OPD 中失败（实证证据）
2. 分析失败原因：蒸馏信号的价值在 token 级别变化，而非 sample 级别
3. 提出 PGTM：用 teacher-with/without-hint gap 作为 token 级蒸馏权重
4. 证明 PGTM 在数学推理上 ≈ AntiSD，但在代码等场景上 > AntiSD
5. 展示 PGTM 与多种现有方法正交可叠加

**Main claims**:
1. $|PMI(y_t; c \mid x, y_{<t})|$ 是蒸馏 token 重要性的 universal proxy
2. Unsigned importance weighting 比 signed gradient reversal 更通用
3. PGTM 与 GRPO / PACED / SDPG / ATESD 正交可叠加

**Baselines**: OPSD / Uniform Privileged Distillation / AntiSD / ATESD / SDPG
**Ablations**: gap metric / weighting function / signed vs unsigned / scenario breakdown / orthogonal combinations

---

## 5. 与现有工作的定位

### 5.1 独特性分析

基于对 24 篇相关论文的系统调研（5 篇深度分析 + 19 篇速览，详见 `overlap_survey_19papers.md`），**没有任何一篇论文使用 teacher-with-hint vs teacher-without-hint 的 gap 作为 token 级蒸馏权重**。最接近的工作是 AntiSD，使用了概念相近的度量（条件 PMI），但用法完全相反（signed reversal vs unsigned importance）。度量维度 + 使用方式的组合确保了方法的独特性。

### 5.2 与竞争工作的关系

| 竞争论文 | 关系 | 差异化策略 |
|----------|------|------------|
| AntiSD (2605.11609) | 度量相近，用法相反 | unsigned vs signed + 跨场景验证 |
| ATESD (2605.11458) | 操作不同层面（全局 exposure vs token weight） | 正交可叠加 |
| SDPG (2606.04036) | token weighting 为 uniform | PGTM 精细化到 token 级 |
| AVSD (2605.20643) | 多视角 fusion vs 双视角 gap | PGTM 更简单且动机更清晰 |
| FiRe-OPD (2606.02684) | 不同度量维度 | 不冲突 |

---

## 6. 风险评估与缓解

| 风险 | 概率 | 严重度 | 缓解措施 |
|------|------|--------|----------|
| $g_t$ 在长序列上噪声大 | 中 | 中 | 指数饱和函数天然抑制极端值；可选配 AntiSD 的 Schmitt trigger 作稳定器 |
| AntiSD 后续版本扩展到 unsigned weighting | 中 | 高 | 优先发表 + 多场景验证（代码/对话是 AntiSD 未覆盖的） |
| 2x teacher forward 开销过大 | 低 | 中 | 可选 G5 (max-prob shift) 近似或 dynamic teacher 复用 student forward |
| 数学场景 unsigned vs signed 差异不大 | 高 | 中 | 靠代码/对话场景差异化；论文叙事强调通用性而非数学场景优越性 |
| 审稿人质疑"只是 token reweighting" | 中 | 中 | 理论动机（信息增益代理）+ 多场景实证 + 正交组合收益 |

---

## 7. 实验计划

| 阶段 | 时长 | 任务 | 产出 |
|------|------|------|------|
| Phase 0 | 1 周 | 基于 AVSD 代码搭建 PGTM 骨架（详见 `PGTM_phase0_checklist.md`） | 可运行 baseline + smoke test |
| Phase 1 | 1 周 | 实验 1（方法有效性）+ 实验 3（跨场景） | 核心结果 |
| Phase 2 | 1.5 周 | 实验 2（vs 样本级课程）+ 实验 4（正交叠加） | 论文主表 |
| Phase 3 | 1 周 | 实验 5（可解释性）+ 补充消融 | 论文亮点 |
| Phase 4 | 1.5 周 | 论文写作 + 图表制作 | 论文初稿 |

**总计：6 周可完成论文初稿。**

---

## 8. 预期贡献总结

1. **实证贡献**：首次系统性地展示样本级课程学习在 OPD 中的失败，并给出清晰的诊断
2. **方法贡献**：提出 PGTM — 一种基于特权信息依赖度的 token 级蒸馏加权方法，无领域特定假设
3. **分析贡献**：对比 unsigned importance weighting 与 signed gradient reversal 的适用边界
4. **工程贡献**：方法改动量小（基于 AVSD 代码新增一个独立模块 + trainer 分支），可集成到多种 OPD 框架

---

*起草日期: 2026-06-15*
*状态: 草案 v1.0*
*配套代码改造清单: `PGTM_phase0_checklist.md`*
