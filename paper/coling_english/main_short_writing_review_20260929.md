# main_short.pdf 写作与叙事审读

审读日期：2026-09-29。对象为用户指定的六页 PDF，包含正文、参考文献和附录；与同目录 main_short.tex 核对定位。下面的行号均为 PDF 印刷行号，不是 TeX 源文件行号。仅为审读建议，未修改论文。涉及实验的判断基于论文报告内容，不代表重新运行或独立验证实验。

**总体判断**

论文有可成立的局部贡献：在参考解辅助的自蒸馏中，用同一模型有/无参考解时对已采样 token 的对数概率差，构造额外的 token 权重；在所测试的 200-update 设置下，优于统一权重，并伴随更高的答案可提取率。

目前最大的问题是叙事重心频繁从“我们观察到什么”转为“我们没有证明什么”。另一方面，少数结论又超出了实验能够辨别的范围。需要同时减少重复自我限定，并校准因果措辞。这两件事并不冲突。

“AI 味”在本报告中特指模板化、抽象名词堆积、否定对举和重复收口造成的阅读感受，不是对文本生成来源的判断。稿子没有严重的宣传形容词堆积；更突出的是像审稿回复或实验审计说明。

**1. 最重要的叙事缺口：为什么已经有 JSD，还需要这个 gap？**

位置：第 1 页 004–007、041–049；第 2 页 104–120。

“Dense OPSD ignores this variation”容易让读者以为 Dense 完全不区分 token 的学习信号。实际上，各位置的 full-vocabulary JSD 和梯度本来就不同；统一的是显式乘在 token loss 前面的系数。若 blind 分支与 student 使用相同参数、输入和确定性前向设置，二者分布在数值上相同，仅梯度路径不同。因此，JSD 本身也在比较有/无参考解的分布。

论文真正需要说明的区别是：JSD 汇总整个词表的分布差异，gap 单独测量已采样 token 的概率变化，并据此再加一层权重。不要把“统一系数”扩大成“统一信号”，也不要把额外 gap 写成 Dense 从未接触过的参考信息。

可替换引言核心段：

> Dense JSD already provides a different loss at each token, but it aggregates disagreement over the full vocabulary. We ask whether the reference-induced change in the probability of the sampled token provides a useful additional weighting signal. PGTM measures this change by scoring the same continuation with and without the reference, then maps its magnitude to a bounded coefficient on the JSD loss.

这是一项可检验的设计假设；目前的实验支持所测试规则的效用，并未证明 sampled-token gap 比所有其他信号都更好。

**2. 应删除或压缩的防御性表述**

| 位置 | 原文 | 问题与处理 |
|---|---|---|
| 第 1 页 047–049 | “without labeled reasoning spans, a separate teacher, or a new target distribution” | 三项否定横跨标注、模型和目标定义；其中无独立 teacher 已是 OPSD 特征。优先保留研究问题，把实现成本放方法。 |
| 第 1 页 055–056 | “This separates the source of the target from its allocation.” | 前句已经说清目标与权重；抽象总结没有增加操作信息，可以删。 |
| 第 1 页 080 至第 2 页 082 | “Our narrower question…” | narrower 主动暗示贡献缩水，但没有明确比较维度。改成 “We study whether reference-induced probability changes can guide token weighting.” |
| 第 2 页 083–086 | “Because … transmit shortcuts … rather than assuming … a reasoning span” | 快捷方式风险并不能推出当前两类诊断足以识别其影响。删去这条勉强的因果衔接；若保留相关文献，直接说明参考条件分布不一定等于可靠推理指导。 |
| 第 2 页 113–120 | “rather than increasing it”; “not weight sum”; “without renormalization, flooring, or scheduling” | 正确的技术事实夹在三个否定结构里。合并成： “We apply the bounded weights before clipping and average over valid completion tokens.” 再说明这会改变权重尺度与 token 梯度。 |
| 第 2 页 127–129 | “Numerical comparisons are made only within matched protocol blocks.” | 方法中尚未出现协议块，读者无法理解。移到实验设置/表 4 的协议定义。 |
| 第 3 页 192–193 | “not a uniform cleanup of surface form” | 引入此前没有提出的 “uniform cleanup” 标准，像在回复质疑。可直接报告 code-block 增加，或把表 3 整体移到附录。 |
| 第 4 页 211–217 | “neither control isolates semantic token importance”; “rather than a claim that one semantic class…” | 核心限制应保留，但无需重复从未提出的语义分类主张。改成一条具体说明： “Both controls also change which token losses are clipped.” |
| 第 4 页 220–221 | “We treat this as a fixed-budget result.” | 主观宣告重复已有设置。改为明确设置，或删去。 |
| 第 4 页 225 | “does not persist automatically” | automatically 没有清楚的科学含义。直接报告另一设置下 Dense 优于 PGTM。 |
| 第 6 页 337–338 | “not a near-duplicate or upstream-source audit” | 边界合理；可以正面写成 “The audit checks exact normalized question matches only.” |

200 updates 在摘要和设置必须明确，结论可以再出现一次；但不用在各段结尾反复提醒。clip 的解释保留在方法，机制局限保留在讨论/Limitations。关于“没有识别语义 token 类别”的重复声明可以大幅压缩。

**3. 需要改准、不能只靠润色的问题**

**3.1 gap 与 weight 混用。** 第 1 页 073–075：“Their gap is a bounded coefficient…”不准确。公式中的 g_t 是绝对 log-probability 差，没有固定上界；w_t 才有界。改为：

> We map the absolute log-probability gap to a weight in [0, 1) and apply it to the full-vocabulary JSD loss.

图注的 “likelihood gap” 也建议统一为 “absolute log-probability gap”。

**3.2 uniform 匹配平均权重，不等于匹配实际优化强度。** 第 2 页 124–125 的 “retaining … mean attenuation”、第 3 页 199–200 的 “weaker average privileged supervision”，以及摘要的 “through attenuation” 都容易过度解释。

根据公式，在当前样本及 stop-gradient 权重下，单 token 的梯度（忽略阈值等号处）为：

`∇ min(w_t d_t, δ) = 1[w_t d_t < δ] w_t ∇d_t`。

当 d_t=0.10、δ=0.05 时，Dense 项被截平而无梯度；若 w_t=0.20，加权项为 0.02，反而有梯度。所以较小权重不能等同于逐 token 更弱的实际梯度。

建议称 uniform 为 “uniform mean-weight control”，并写：

> Uniform weighting improves macro accuracy by 1.57 points over Dense JSD. PGTM improves it by a further 1.02 points, showing that nonuniform weights outperform a uniform coefficient in this setting. Because the weights are applied before clipping, these comparisons also involve changes in clipping activity.

这不会否定控制实验价值，只是明确它们检验的对象。

**3.3 摘要把两个协议块的差值连成了一个分解。** 第 1 页 022–025 把 uniform、额外 1.02 和 permutation 下降 1.00 连在一起。全文表 4 才能看出前者是 batch 8、后者是 batch 1。它们不是同一 3.90-point 增益的加法拆解。

可改为：

> PGTM also outperforms uniform mean-weight and shuffled-weight controls in separately matched comparisons.

如果摘要必须保留数字：

> In separately matched comparisons, PGTM exceeds uniform mean-weighting by 1.02 points and shuffled weighting by 1.00 point.

**3.4 条件准确率不是同一批题的能力比较。** 第 1 页 059–062 的 “rather than making every extracted answer more accurate” 既不自然也不成立。单条答案是正确或错误；“every”远超平均值。更重要的是，两种方法的可解析子集不同。

当前证据支持：各自可解析子集上的条件准确率接近，整体可解析率不同。它不能证明推理能力没有改善，也不能证明总准确率增益完全由格式/解析造成。

可替换：

> PGTM increases the fraction of outputs with extractable final answers, while conditional accuracy on each method’s parseable outputs remains similar.

若希望进一步归因，应补充两种方法都可解析的共同题集上的正确性转移，并完整列出 unparseable/wrong/correct 的配对转移。当前已给出的 3,914、2,055、863 能展示重要变化，但尚不足以完成准确率变化的精确分解。

**3.5 表 2 混合了 pooled 与 macro 口径。** 可解析率由总样本计数得到；conditional accuracy 为任务宏平均。用计数直接算条件准确率大约是 Dense 55.50%、PGTM 55.40%，而表中是 47.38%、47.57%。这不是算错，但不把平均方式明确写入行名会让读者误判。

建议改成 “Pooled parseable rate (%)” 和 “Task-macro accuracy on parseable outputs (%)”。不要将 macro accuracy 写成 pooled parseability 与 macro conditional accuracy 的乘积。对于统一的严格标签口径，乘积分解应在单任务内进行，再对任务求平均。

**3.6 文本指标不支持生成过程时序。** 第 3 页 194–195：“reaching an extractable answer before drifting or repeating”。目前表 3 只有输出级发生率和平均长度；没有答案出现位置、重复开始位置、截断位置等信息。“consistent with”降低了语气，但不能补上证据。

可以直接写：

> The increase in answer extractability is accompanied by shorter outputs and fewer repeated spans.

“drift”如果不定义，建议从结果解释中删除。

**3.7 长程对比同时改变了训练步数和 rollout cap。** 第 4 页 221–228。现在的数据说明：在另一组 1,030-update/1024-token/seed-42 设置中，PGTM 低于 Dense；不能单独把差异归因于时间变长。

可写：

> In an additional run with 1,030 updates and a 1,024-token rollout cap, PGTM scores 30.15 versus 34.07 for Dense JSD. The advantage therefore does not extend to all tested settings; this comparison does not isolate training duration.

保持负结果可见；不要为了故事流畅把它隐藏。scheduled variant 的设计细节与数值可集中放附录，避免在正文突然引入一个未解释方法。

**3.8 结论开出了尚未验证的“解决方案”。** 第 4 页 239–241：“will require a different schedule or objective”。没有排除其他原因，且所试 scheduled variant 更差，不能断言需要且只需要这两类改动。

改为：

> Whether the gains extend to longer training under matched rollout settings remains open.

**3.9 OPSD 定义与后文相关工作有表面冲突。** 第 1 页 033–037 用 “the current model” 定义 OPSD；069–070 又说原文实验 teacher 固定在 initial policy。查阅 Self-Distilled Reasoner 第 4.1 节，固定 initial policy 的说明确实存在。建议第一处写同一模型来源/不同上下文，不把实时共享参数作为所有 OPSD 的定义；到方法再声明本文采用当前参数的 stop-gradient 分支。

**3.10 “isolates the change induced by the reference” 应限定测量对象。** 第 2 页 108–110。相同参数、前缀下的差值可以测量加上 reference context 后的预测变化，但不能由此判定变化是有用语义、正确推理步骤或参考解内容本身的纯因果效应。可写：

> The gap measures how adding the reference context changes the probability of the sampled token at the same prefix.

**4. 用词、命名与图表自洽**

| 原文 | 建议 | 原因 |
|---|---|---|
| Privileged-Gap Token Weighting (PGTM) | 统一名称与缩写；若保留 PGTM，需说明 M 的来源或使用相应完整名称 | 当前全称自然对应 PGTW，M 没有解释。 |
| raw PGTM | 正文主方法统一叫 PGTM；附录再区分 normalized/scheduled variants | “raw”使主方法像未完成的初版；变体无需倒过来定义主方法。 |
| sampled action / realized action / sampled token | 统一为 sampled token | 主文研究 token distillation，没有必要来回切换 RL 行话。 |
| allocating distillation / allocate privileged JSD | weighting token-level distillation losses | 明确究竟改变哪个量。 |
| privileged–blind contrast | 初次写 “the log-probability difference with and without the reference” | 降低术语解码成本，后文再简称 gap。 |
| an otherwise fixed privileged target | “the same reference-conditioned target definition” 或 “leaving the target construction unchanged” | teacher 跟随当前参数更新，fixed 容易被理解为冻结 teacher。 |
| after 200 matched updates | “after 200 updates under matched training settings” 或 “at 200 updates” | 匹配的是实验设置，不是单个 update。 |
| final predictions / parsed prediction / final answers | 模型输出用 output/completion，抽取得到的对象用 final answer/prediction | 稳定命名，避免表面变化增加负担。 |
| Empty | “Unparseable” 或 “No extracted answer” | 正文已解释不是空白生成，表格却仍用 Empty，继续制造歧义。 |
| physical batch | “microbatch size” 并注明 gradient accumulation | 对训练读者更直接；effective batch 保持单独定义。 |
| local … parquet | 正文写数据集与样本数；文件格式及 revision 缺失放数据说明 | 存储格式不帮助理解研究问题。缺失 revision 仍需披露。 |
| using the saved evaluator / saved text / saved metrics | “evaluation pipeline / generated outputs”等具体对象 | “saved”修饰文件或输出记录才自然；反复出现让文章像实验取证记录。 |

表 3 的 No marker、Code block、Repeat-8、WS tokens 在短稿中没有充分定义。较长的 main.tex 中实际有定义，但短稿读者看不到：marker 指 `\boxed` 或 `####`；code block 指 Markdown fence 或 `<code>`；Repeat-8 指一个八个空白分词单元的片段连续出现三次；WS tokens 为按空白分词的长度。应在短稿的表注/附录恢复这些定义，尤其说明 WS tokens 不是模型 tokenizer 的 token。

图 1 很清楚地表达三条分支，但只画出 weighted JSD，没有显示正文反复强调的 `min(w_t d_t, δ)`。如果 clipping 足以改变机制解读，它就值得在图中显示为 “Weight → Clip → Average”，至少在图注说明。blind 分支的 “no context” 也应改为 “no reference”：它仍然看见问题与前缀。

另一个容易令人停顿的设置细节：训练设 512-token cap，但评估输出长度表里均值为一千多 WS tokens。两者来自不同阶段与不同计数方法，不必然矛盾；应明确区分，并如实处理未保存评估生成上限的问题。

**5. 短文结构建议**

当前结果顺序为：平均提升 → 可解析性 → 表面文本 → 权重控制 → 六任务全面提升与长程负结果。六任务结果被放进 Scope of the Finding，正面证据与边界结论混在一段，阅读顺序不理想。

建议顺序：

1. Main results：主表 + 所有六项任务的平均提升，明确四 seed 与三 seed 的统计范围。
2. Weighting controls：uniform 与 permutation，解释额外权重是否有用。
3. Output analysis：配对可解析性和条件准确率；把它写为观察，而不是完整机制归因。
4. Boundary result：简洁报告另一长程设置的负结果和混杂因素；详细 schedule 放附录。

表 3 的表面指标优先移到附录；主文保留一句可验证观察。若空间允许，补一个真实配对输出片段通常比更多抽象解释更能让读者理解 “unparseable” 的具体表现，但只能使用已有真实输出。

引言建议三段：

1. 明确 OPSD 设置，以及本文关注有限更新预算下的学习。
2. 说明 full-vocabulary JSD 与 sampled-token reference sensitivity 的区别，提出额外加权的假设。
3. 方法一句、200-update 主结果一句、控制与输出观察一句。不要在引言末尾展开所有限制。

标题的 “When the Reference Matters” 可保留，但 when 同时可能指训练阶段与 token 位置；加上 Early 后又引出时间维度。更直接的候选是 “Reference-Sensitive Token Weighting for On-Policy Self-Distillation”。若保留 Early，应解释它是所研究训练预算，而不是声称已识别早期到后期的转折机制。本文数据还不足以支撑 learning-curve 或 convergence-speed 主张。

**6. 摘要改写示例**

以下保留现有主要数据，不补造机制，不把两组控制当作同一增益分解；方法缩写暂沿用原稿，最终仍需统一全称。

> On-policy self-distillation trains on student-generated completions using a reference-conditioned teacher. We study whether the reference-induced change in a sampled token’s probability can guide token-level supervision. We propose PGTM, which scores each sampled token with and without the reference using the current model, maps the absolute log-probability difference to a bounded weight, and applies it to the full-vocabulary Jensen–Shannon distillation loss before clipping. After 200 updates with Qwen2.5-Math-1.5B, PGTM improves mean accuracy across six mathematical reasoning benchmarks by 3.90 percentage points over Dense JSD across four seeds. Separately matched comparisons show that it also outperforms uniform mean-weight and shuffled-weight controls. In a three-seed output analysis, answer extractability increases from 55.76% to 65.48%, while task-macro accuracy on each method’s parseable outputs remains similar. These results support reference-sensitive token weighting for self-distillation under a limited update budget.

摘要里的 “limited update budget” 只指所报告设置；不能顺势扩展为同等算力更高效，因为共享模型的额外前向仍可能带来计算开销，论文没有在此展示等计算成本比较。

结论可改为：

> PGTM uses the reference-induced change in sampled-token log probability to weight the self-distillation loss. At 200 updates, it improves six-task macro accuracy over Dense JSD and outperforms uniform mean-weight and shuffled-weight controls in separately matched comparisons. The improvement is accompanied by more extractable final answers. An additional longer-training experiment does not retain the advantage, leaving its dependence on training duration and rollout length unresolved.

**7. 对照论文：具体值得借鉴什么**

这些论文用于对照叙事，不代表所有 COLING 论文都应使用相同文风，也不是对 COLING 2027 投稿政策的核验。

- Song et al., COLING 2025, [Self-Evolution Knowledge Distillation for LLM-based Machine Translation](https://aclanthology.org/2025.coling-main.686/)。其摘要和引言将 token 学习差异接到方法机制，再给任务结果。可借鉴“差异为何需要方法介入”的桥接；不建议照搬文中的人类师生类比或泛泛的宣传措辞。
- Wu et al., COLING 2025, [Rethinking Kullback-Leibler Divergence in Knowledge Distillation for Large Language Models](https://aclanthology.org/2025.coling-main.383/)。把早期训练差异与有限训练预算关联起来，为关注早期提供理由。本文可借鉴问题设置的解释，但不能借用其理论结论为 PGTM 证明。
- Zhang et al., ACL 2026 Short Papers, [Skill-Aware Data Selection and Fine-Tuning for Data-Efficient Reasoning Distillation](https://aclanthology.org/2026.acl-short.49/)。其摘要依次呈现资源问题、方法组件、明确预算下的收益、收益分布分析。对短文而言，诊断应帮助读者理解主发现，而不是用全部实现细节稀释它。
- Zhao et al., [Self-Distilled Reasoner](https://arxiv.org/html/2601.18734v3)。核对了参考条件 teacher 与其第 4.1 节固定 initial policy 的说明；应区分一般框架、原论文实现和本文实现。
- Xu et al., [TIP](https://arxiv.org/html/2604.14084)。其摘要和引言用一个明确的 token-selection 问题组织发现。可借鉴问题具体化，但 PGTM 现有证据不应直接使用该文关于 token 类别或纠错意义的解释。

**8. 修改优先级与证据边界**

第一优先级：修正 gap/weight；重写 Dense-JSD 到额外 gap 的动机；消除 uniform 等于梯度衰减的暗示；修正 conditional accuracy 与长程结果的推断。

第二优先级：拆开摘要中的两个控制协议；把所有任务结果移回主结果；统一方法名称、指标名与 token 术语；恢复表 3 定义并补齐图中 clipping。

第三优先级：压缩 “rather than / not / narrower / fixed-budget” 等反复自我限定；把实验记录、存储文件和变体细节集中到附录。

不能靠润色消除的问题：未记录评估生成上限、数据版本不明、已有训练/测试精确重合项、缺乏同 rollout cap 的长程比较。应保留透明披露，并在后续能恢复或补做时处理。不要把删除限制段当成提升故事的手段。

主张—证据核对：

| 主张 | 当前证据 | 判断 |
|---|---|---|
| 所测 200-update 设置下优于 Dense JSD | 四 seed 主表 | 论文所报结果支持；本次未复现实验。 |
| 优于 uniform 和 permutation | 两个独立匹配协议块 | 支持各自块内比较，不能作统一加法分解。 |
| 更多输出包含可提取答案 | 三 seed 严格标签和配对转移 | 支持。 |
| 推理能力没有改善 / 收益纯由格式改善引起 | 各自可解析子集的条件准确率接近 | 不支持该强结论。 |
| 识别了重要推理 token 或可靠推理步骤 | gap 定义与性能控制 | 尚无直接证据。 |
| 更长训练导致优势消失 | 单 seed 且 rollout cap 同时改变 | 只能支持另一设置中未保持优势。 |
| 延长训练需要特定 schedule/objective | 长程负结果及一个失败 schedule | 无法推导必要解决方案。 |

五维自检：贡献表述需更具体；写作衔接需补 Dense-JSD/gap 的区别；实验结果有重复种子支持但范围有限；机制评估尚不能完成因果分解；方法解释必须包含加权与 clipping 的相互作用。多数文风问题可以直接修，剩余证据缺口应以准确的观察性措辞处理。
