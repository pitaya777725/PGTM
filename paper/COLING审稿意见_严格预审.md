# COLING 投稿前严格预审意见

**审阅对象：** [main.pdf](D:/PGTM/paper/coling_english/main.pdf)  
**审阅日期：** 2026-09-28  
**当前约束：** 不再补充训练或评测实验；以下建议只通过收窄并强化论证、重组现有证据和压缩篇幅，最大化论文的可录用性。  
**建议定位：** 一篇经实证界定的 short-horizon OPSD 训练方法论文，而非 token semantics 或通用收敛方法论文。

## 一、结论先行

在不能再补实验的前提下，论文仍可被写成一篇有清楚贡献、证据不过度外推的方法论文。关键不是继续为实验限制道歉，而是把贡献单位准确收紧为：

> **一个在 matched short-horizon OPSD 中经过验证的、可执行的 privileged-aware token-allocation rule。**

论文不应声称“高 gap token 更重要”“已经分离了纯 allocation 的因果效应”或“普遍提升数学推理”。它可以坚定地声称：在固定 update protocol 下，privileged-gap weighting 产生的完整训练规则优于 uniform Dense JSD；而 completion-internal permutation 进一步支持，权重的原始 privileged-gap-to-position assignment 本身有价值。

这会使论文的主张与现有证据严格对齐，同时避免看起来像单一短程实验现象。

## 二、应采用的主张层级

| 可以坚定表述 | 不应再表述 |
|---|---|
| PGTM improves matched short-horizon parser-based task performance. | PGTM improves mathematical reasoning itself. |
| PGTM makes within-rollout supervision allocation explicit. | PGTM identifies intrinsically important or reasoning-specific tokens. |
| Permutation evidence supports the value of the original gap-to-position assignment. | The experiments isolate allocation from every scale/clipping effect. |
| The paper identifies an empirical training-regime boundary. | PGTM is a general replacement for Dense JSD. |

这不是弱化贡献，而是把贡献定义为真正可辩护的对象：**完整的 executable PGTM procedure**，而不是一个尚未被单独识别的抽象机制成分。

## 三、论文应主打的贡献

### 1. 两个独立的 OPSD 控制旋钮

论文最值得强调的不是“又一种 token weight”，而是对 OPSD 的重新分解：

> OPSD has two independent design decisions: what target distribution to imitate, and where along a realized rollout to concentrate that correction.

可在 Introduction 早期给出一般形式：

`L = E[sum_t alpha_t D(p_theta,t, q^c_t)]`

其中 `q^c_t` 回答 **what to imitate**，`alpha_t` 回答 **where/how strongly to apply correction**。Dense OPSD 令 `alpha_t = 1`；PGTM 用 privileged context 对实际采样 action 的影响构造 `alpha_t`。

这一写法会让 Related Work 的区分变得有力：trajectory filtering、sample curriculum、teacher-direction modification 与 PGTM 并非仅是不同权重函数，而是作用于不同的 intervention axis。

### 2. direction 与 strength 的角色解耦

本文最清楚的技术叙述应始终保持为：

- student distribution：提供优化路径；
- privileged branch：提供 teacher direction；
- privileged/blind contrast：提供 supervision strength signal。

式 (4) 的准确语义是：

> the magnitude of the context-induced log-likelihood shift for the realized action

不要把它称为 token importance、reasoning value，或概率校准意义上的 confidence。

### 3. 三层现有证据链

不要让论文只看起来像“+3.90 的一张结果表”。应把已有证据组织成三个递进问题：

1. **有效吗？** 四 seeds、六 benchmarks 的 matched 200-step 比较中，macro accuracy 从 24.50 提升至 28.39（+3.90），四个 seed 均为正增益。
2. **是否只是任意加权都有效？** completion-internal permutation 保持每条 completion 的 weight multiset，重排位置后平均下降 1.00 point，支持原始 gap-to-position correspondence 的价值。
3. **在哪个训练阶段有效？** 训练长度诊断显示这是短程训练规则，不是 convergence-stage objective。

这套证据不能证明 token 语义，但足以支持“一个经验上有效、位置敏感且有边界的 train-time weighting intervention”。

## 四、如何处理 scale/clipping 限制而不显得自我否定

不要反复写 “we do not isolate allocation from scale”。这会把审稿人的注意力固定在你无法补的控制上。

正文中只需一次准确、主动地定义被评估对象：

> The primary result evaluates the executable PGTM procedure, in which gap-derived placement and effective update magnitude jointly define the allocation profile under the shared clipping rule.

紧接着写：

> The completion-internal permutation control complements this comparison by testing whether the placement component matters when the within-completion weight multiset is preserved.

这不是回避限制：它明确说明主实验评估完整 training rule，而 permutation 专门给 placement component 额外证据。关于不能完全分离 scale/clipping 的内容，仅在 Limitations 中保留一次即可。

## 五、如何处理 parser validity 而不削弱主结果

不要写：

> not explained by parser validity alone

当前没有 conditional accuracy，无法排除这一解释。也不要在每段 Results 都强调“无法区分 reasoning 与 formatting”，这会无谓削弱端到端结果。

推荐的统一表述是：

> Parser-based macro accuracy is the primary end-to-end metric for these symbolic-answer benchmarks. We additionally report empty and unparseable outputs as an operational output-validity diagnostic. PGTM improves both quantities under the matched protocol, although this experiment does not separately attribute the accuracy gain to reasoning and output validity.

这样，parser-based accuracy 仍是合法的主指标，empty/unparseable 也是方向一致的实用诊断；未做的机制拆分只出现一次、放在适当位置。

## 六、如何把长训练负结果写成边界发现

不要将 1030-step 结果写成“我们的方法失败了”，也不要掩盖它。最好的表述是：

> PGTM is not proposed as a convergence objective. Our length diagnostics identify a regime boundary: privileged-gap weighting is beneficial during the tested short-horizon adaptation regime, whereas dense supervision becomes preferable after extended optimization.

这将结果转化为“何时使用、何时不使用”的实践信息。避免使用 `early-stage curriculum`、`efficient` 或 `warm-up method` 等表述，除非已有 PGTM warm-up 后再接 Dense 的最终收益实验。

## 七、建议的正文重组

### Results 采用三个递进检验

建议将 §5 调整为：

1. **Does PGTM improve short-horizon OPSD?**
2. **Does privileged-gap placement matter?**
3. **How broadly does the effect appear across benchmarks?**
4. **Where does the effect stop holding?**

将 Appendix 中的 permutation table 移到主文 Results，作为第二个核心证据；Appendix 只保留完整 protocol 与补充诊断。这样读者先看到“有效”，紧接着看到“位置对应关系重要”，最后看到“边界在哪里”。

### 删除或压缩 Table 4

`Evidence-to-claim mapping` 容易显得像提前为审稿意见辩护，也占用了宝贵正文版面。建议删除或将其内容融入 Results 的过渡段，把空间用于 permutation table 和更直接的证据叙述。

### 大幅压缩重复 caveat

目前 `not a semantic token labeler`、`not token importance`、`not universal replacement`、`not isolated from scale` 应分别只出现一次：

- Method：gap 是 allocation proxy，不是 semantic label；
- Results：报告完整 objective 的短程效果；
- Length diagnostics：说明经验边界；
- Limitations：集中列出 scale、parser attribution、compute 与 domain generalization。

这既能省出主文篇幅，也会使论文读起来更自信。

## 八、推荐术语

**优先使用：**

- `allocation proxy for context sensitivity`
- `strength proxy`
- `context-induced log-likelihood shift for the realized action`
- `fixed-update-budget intervention`
- `empirically bounded short-horizon optimization rule`
- `position-sensitive weighting intervention`

**避免使用：**

- `token importance`
- `reasoning value`
- `confidence in context sensitivity`
- `fixed-budget`（容易被误解为计算预算或总梯度强度相同）
- `not explained by parser validity alone`
- `universal replacement`

## 九、可直接替换的英文表述

### Abstract/Introduction 的问题定义

> On-policy self-distillation uses privileged context to define a teacher target for a student-generated rollout, but typically applies that correction uniformly across generated tokens. We make within-rollout supervision allocation explicit: given a privileged teacher direction, where should correction be concentrated?

### 方法语义

> PGTM uses the magnitude of the context-induced log-likelihood shift of each realized action between privileged and blind stop-gradient branches as an allocation proxy. The privileged branch defines the teacher direction, whereas the paired contrast controls the strength of that direction.

### 对 raw objective 的主动界定

> The primary result evaluates the executable PGTM procedure, in which gap-derived placement and effective update magnitude jointly define the allocation profile under the shared clipping rule.

### 对 permutation control 的解释

> The completion-internal permutation control complements the main comparison by testing whether preserving the original privileged-gap-to-position correspondence is beneficial when the within-completion weight multiset is preserved.

### 对 parser metric 的表述

> Parser-based macro accuracy is the primary end-to-end metric for these symbolic-answer benchmarks. We additionally report empty and unparseable outputs as an operational output-validity diagnostic. PGTM improves both quantities under the matched protocol, although this experiment does not separately attribute the accuracy gain to reasoning and output validity.

### 对训练长度边界的表述

> PGTM is not proposed as a convergence objective. Our length diagnostics identify a regime boundary: privileged-gap weighting is beneficial during the tested short-horizon adaptation regime, whereas dense supervision becomes preferable after extended optimization.

### 摘要可用版本

> On-policy self-distillation uses privileged context to define a teacher target for a student-generated rollout, but typically applies that correction uniformly across generated tokens. We make within-rollout supervision allocation explicit: given a privileged teacher direction, where should correction be concentrated? Privileged-Gap Token Weighting (PGTM) uses the magnitude of the context-induced log-likelihood shift of each realized token between privileged and blind stop-gradient branches to weight privileged JSD. Across a matched 200-step, four-seed protocol on six mathematical reasoning benchmarks, PGTM improves parser-based macro accuracy over Dense JSD by 3.90 points. A completion-internal permutation control further shows that reassigning the same weight multiset to different positions lowers performance by 1.00 point, supporting the value of the original privileged-gap placement. The result characterizes PGTM as an empirically bounded short-horizon allocation rule rather than a universal replacement for dense distillation.

## 十、贡献点建议改写

1. We formulate within-rollout supervision allocation as a distinct control axis in privileged OPSD, separate from teacher direction and trajectory selection.
2. We introduce PGTM, which converts the privileged context-induced log-likelihood shift of a realized action into a continuous strength signal while preserving the privileged teacher as the sole distillation target.
3. Under a matched four-seed, six-benchmark short-horizon protocol, PGTM improves end-to-end parser-based accuracy; a completion-internal permutation control further supports the importance of preserving the privileged-gap-to-position correspondence.
4. We characterize the method’s empirical operating regime across training lengths, identifying it as a short-horizon rather than convergence-stage intervention.

## 十一、标题建议

在当前没有 warm-up/long-run 正向补充结果的条件下，以下标题最稳妥：

> **Where to Apply Privileged Supervision? Privileged-Gap Weighting for Short-Horizon On-Policy Distillation**

它先提出具有普适价值的问题，再给出方法与明确边界。若不想用问句，可保留当前标题；当前 `Short-Horizon` 是诚实且有帮助的限定，但论文正文必须将其表述成“已识别的适用区间”，而非被动承认的失败。

## 十二、篇幅与格式

当前 PDF 的正文至 Conclusion 占第 1--8 页，Limitations 位于第 9 页。COLING 2027 的官方 CFP 规定长文主文最多 8 页，且 Limitations 必须位于 Conclusion 后、References 前；References 和 Appendix 不限页数。[官方 CFP](https://www.aclweb.org/portal/content/32nd-international-conference-computational-linguistics-0)

在 ARR 没有明确豁免 Limitations 的前提下，建议按 **8 页含 Limitations** 压缩。优先压缩 §4.3 的重复 protocol 描述、§6 的重复 caveat，删除 Table 4，并将次要 diagnostics 保留在 Appendix。`Anonymous ACL submission` 页眉在通过 ARR 匿名送审的场景中通常不是问题。

## 十三、最终修改清单

1. 将论文中心明确改为 **direction 与 within-rollout strength allocation 的分离**。
2. 把 permutation control 提升为主文第二个核心结果。
3. 用“完整 executable objective 的性能”界定主结果；仅在 Limitations 一次说明 scale/clipping 未完全拆分。
4. 把 parser-based accuracy 写为端到端主指标，把 empty/unparseable 写为 operational diagnostic；停止声称 parser validity 已被排除。
5. 将长训练结果写为明确的 regime boundary，而非失败或泛化结论。
6. 删除 Table 4，压缩防御性重复段落，为 Limitations 腾出正文页数。
7. 采用本文提供的摘要、贡献点和术语，避免 importance/confidence/efficiency 等超出证据的语言。

## 十四、最终判断

即使不补实验，论文仍然可以形成一个可信、清楚且有辨识度的贡献：

> Privileged information can determine not only the teacher target, but also the allocation of correction strength along an on-policy rollout.

现有四 seed、六 benchmark、matched comparison 与 position permutation 的组合，足以支撑这条“短程、位置敏感的完整训练规则”主张。把所有表述收束到这一点，反而会让论文显得比“谨慎地罗列很多无法证明的机制解释”更成熟、更有说服力。
