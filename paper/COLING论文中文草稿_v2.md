# Privileged-Gap Token Weighting for Selective On-Policy Distillation

中文题名暂定：**基于特权间隙的 Token 级选择性 On-Policy 蒸馏**

> 说明：本文是中文论文草稿 v2，面向后续翻译成 COLING/ACL 风格英文稿。引用元数据和 BibTeX 仍需在定稿前逐条核验。本文将 50/100-step 早期 checkpoint、200-step 四 seed、三 seed completion 内置乱控制、300-step schedule/floor grid 和 600-step 四 seed matched 结果纳入证据链，并将 1030-step 结果作为长程边界。
>
> Markdown 预览说明：本文公式采用常用 Markdown 数学扩展语法 `$$...$$`（块级）和 `$...$`（行内）。如果当前 Markdown 预览器不支持 MathJax/KaTeX，公式会像普通文本一样显示反斜杠和美元符号；这属于预览器能力限制，不是公式内容被错误转义。投稿版应放入 LaTeX 模板编译，或使用支持数学渲染的 Markdown 预览器。

## 摘要

本文研究 privileged on-policy self-distillation 中监督强度应如何在一条学生 completion 内分配。现有 dense 目标对所有有效 token 等权蒸馏，不区分数学轨迹中决策、代数、答案定位与格式 token 可能不同的训练效用。我们提出 PGTM（Privileged-Gap Token Weighting），比较 privileged teacher 与 blind teacher 对同一已生成 token 的预测差异，将其映射为 token-level JSD 权重，同时保持 privileged teacher 方向。

在六个数学推理基准上，选择性信号在 50/100-step 已出现；在固定的 200-step 预算下，PGTM weighted 在四个 matched seeds 中相对 dense JSD 平均提升 3.90 pp。进一步的三 seed completion 内置乱控制中，PGTM weighted 相对 Original 平均提升 1.00 pp，metric-empty/unparseable count 从 3614.3 降至 3219.7。由于该控制保持每条 completion 的权重多重集合、长度与训练预算不变，这一结果支持 privileged gap 暴露出具有短程训练价值的候选 token-level supervision signal，但不支持把它解释为已经解决的精确 token 位置探测器。taxonomy 与 signed/unsigned 分析也表明 gap 是带噪声的加权信号，而非纯推理 token detector。600-step 的 selective-to-dense 结果给出中程的方向性读数，而 1030-step 进一步表明固定选择性权重不能直接外推到所有训练阶段。因而，本文将 PGTM 定位为一种用于识别和利用短预算候选 token-level supervision signal 的 OPSD 框架，而非 dense distillation 的普适替代方案。

## 1. 引言

On-policy self-distillation（OPSD）让学生先从普通 prompt 采样，再由带参考答案或参考解题信息的 privileged teacher 对同一生成轨迹提供逐 token soft supervision（Hinton et al., 2015; Lin, 1991; Zhao et al., 2026）。该范式直接覆盖学生当前策略附近的行为分布，并提供中间位置的连续优化信号，因而介于固定专家轨迹模仿与仅依赖最终奖励的强化学习之间。

本文的核心问题不是 privileged teacher 是否有用，而是监督强度应如何在一条学生 completion 内分配。Dense privileged distillation 对所有有效 token 使用统一系数，因而不区分一条 completion 内可能具有不同训练效用的决策、代数转换、答案定位与格式 token；样本级 curriculum 也无法在同一条 completion 内部分配不同监督强度。

PGTM 将选择性监督从样本级推进到 token 级：对学生实际生成 token $\hat{y}_t$，它比较 privileged 与 blind teacher 的 log-probability 差异，并把绝对差映射为连续权重，再调节 privileged teacher 与学生之间的 token-level JSD。更准确地说，PGTM 试图识别的是对 privileged context 敏感、因而可能具有训练监督价值的候选 token 位置，而不是具有固定语义价值的 token 或人工定义的 reasoning span。该信号利用 privileged context 对教师判断的敏感性，构造无需人工 span 标注的监督分配。

我们进一步检验这种收益是否依赖某一条 completion 中原始权重与位置的精确对齐。completion 内置乱控制只改变权重落在哪些有效 token 上，同时保留每条样本的权重多重集合、长度、训练预算与其它超参数。按本文表格口径，PGTM weighted 在三个匹配 seed 上分别高于 Original 1.30、0.59 和 1.12 pp，平均高 1.00 pp。这个结果把方法主张限定在“gap 驱动的候选 token-level supervision signal 能够提供短程收益”：它不支持声称 gap 已经识别出可解释的关键 token 位置，反而提示当前的精确位置排序仍需改进。

为探索选择性信号随训练时长变化的边界，我们进一步考察 weight floor、dense anchor 与 smooth decay 组成的 selective-to-dense 路径：早期由 gap 提供集中监督，随后逐步恢复 dense coverage。200-step 四 seed 中 PGTM weighted 相对 dense JSD 平均提升 3.90 pp；600-step 的 selective-to-dense 结果平均高 2.50 pp，但不构成稳定优势；1030-step 则说明当前固定选择性权重和该 schedule 均非普适终点。

本文贡献如下：

1. 提出 PGTM，一种不依赖人工 span 标注的 privileged-gap token weighting 方法：通过 privileged/blind teacher 对同一 on-policy completion 的 paired contrast，构造连续的 token-level supervision allocation，同时保持 privileged teacher 的蒸馏方向。
2. 用 completion 内置乱控制检验候选 token-level supervision signal 是否具有短程价值，并区分它与“原始 gap 位置是否已被准确识别”：三 seed 结果支持前者，但不把后者包装成已验证的定位能力。
3. 刻画选择性信号的训练阶段边界：早期 checkpoint 显示信号很快出现，200-step 四 seed 对比带来 3.90 pp 的平均提升；600-step 的方向性读数与 1030-step 的负边界共同限制其可作出的结论。
4. 分析 floor、dense anchoring、smooth decay 与 artifact gate 等候选稳定化机制，并通过 gap taxonomy、signed/unsigned 分解和 artifact 分析说明其作用假设与适用边界。

## 2. 相关工作

本文按监督粒度组织相关工作：先说明 OPSD 范式，再讨论 token/span/trajectory 级选择性蒸馏，最后说明 privileged shift 的解读与样本级 curriculum。

### 2.1 On-Policy Self-Distillation

Self-Distilled Reasoner 将 OPSD 建立在学生自生成轨迹上：学生从普通 prompt 采样，教师则带参考信息对同一轨迹给出 soft distribution（Zhao et al., 2026）。后续工作从策略梯度或表示空间扩展该范式（Liu et al., 2026; Yang et al., 2026），但没有消除 completion 内部 token 价值不均的问题。本文保留 student-rollout / privileged-teacher 范式，只研究更细的分配粒度。

### 2.2 选择性蒸馏与 Token Reweighting

FiRe-OPD 先过滤低质量 trajectory，再在保留轨迹内 soft reweight（Li et al., 2026）。PGTM 同样承认 completion 内部价值不均，但信号来源不同：它直接比较 privileged 与 blind teacher 对同一已生成 token 的预测差异，因此不需要先丢弃低质量轨迹。

### 2.3 Privileged Information、PMI-like Shift 与 Signed Reversal

Privileged context 可能带来有用信息，也可能引入 reference-only shortcut 或格式偏置。AntiSD 将 privileged shift 建模为 PMI-like 信号并执行 signed reversal；Purified OPSD 用 reference-only teacher 分解 reference-induced 与 question-conditioned 成分（Guobin Shen et al., 2026; Zhanming Shen et al., 2026）。PGTM 更保守：只把 privileged/blind 差异当作 importance signal，仍向 privileged teacher 蒸馏。本文 signed/unsigned 诊断显示，positive shift 并非 artifact-dominated，因此直接 reversal 在当前设置中可能误伤有用 token。

### 2.4 Curriculum Learning in Reasoning Distillation

PACED 以学生 pass rate 的中间区域作为训练 frontier，并结合样本级 weighting（Xu et al., 2026）。样本级方法回答“哪些题更值得训练”，而 PGTM 尝试回答“同一条 completion 内应如何分配蒸馏强度”。本文设置中，easy/medium/hard 分桶与阶段切换没有稳定优于 shuffled baseline，因此未观察到样本级选择能够替代 token-level 分配的证据。

## 3. 方法

### 3.1 问题设置

给定数学问题 $x$，学生模型 $p_\theta$ 在普通 prompt 下生成 on-policy completion：

$$
\hat{y}_{1:T} \sim p_\theta(\cdot \mid x).
$$

教师模型与学生使用同一底座模型，但教师端可以访问额外特权上下文 $c$，例如参考答案或参考解题信息。我们记 privileged teacher 在位置 $t$ 的分布为：

$$
q^c_t(\cdot) = q_\phi(\cdot \mid x, c, \hat{y}_{<t}),
$$

blind teacher 的分布为：

$$
q^0_t(\cdot) = q_\phi(\cdot \mid x, \hat{y}_{<t}).
$$

学生分布为：

$$
p_{\theta,t}(\cdot) = p_\theta(\cdot \mid x, \hat{y}_{<t}).
$$

这里的 $\phi$ 不是一个独立的 frozen/EMA teacher 参数，而是当前 optimizer update 开始时与学生共享的模型参数。每个训练步先在 `no_grad` 下用当前学生生成 on-policy completion；随后对同一 completion 做一次带梯度的 student forward，以及两次不接收梯度的 teacher forward（blind 与 privileged）。损失反向传播只经过 student forward，完成梯度累积后才执行一次 optimizer update；因此 teacher 分支是同步参数的 stop-gradient forward，而不是独立模型或异步 teacher。$q^0_t$ 是同一当前模型在无特权 prompt 下的前向分布，而非教师重新采样轨迹。损失只在 completion tokens 上计算，prompt/padding 被 mask；测试时学生不访问 privileged context。

![Method overview](figures/pgtm_method_framework_v2.png)

**图 1：PGTM 方法总览。** 学生先在普通问题 prompt 下生成 on-policy completion；共享当前参数的 privileged 与 blind 分支在相同的生成前缀与目标 token 上分别给出 no-gradient 预测，二者在该目标 token 上的 log-probability 差异被映射为 token weight，再用于 weighted JSD。这里的 teacher branch 是 stop-gradient forward，而非独立 frozen/EMA teacher；最终图示应将 `frozen` 标注改为 `shared current parameters, no grad`。PGTM 只在 privileged 分支使用额外上下文，学生训练与测试时都不接收该上下文。

### 3.2 Privileged-Gap Token Weighting

PGTM 的核心是计算同一条学生轨迹中实际生成 token 在 privileged teacher 和 blind teacher 下的预测差异。默认 gap 定义为目标 token log-probability 的绝对差：

$$
g_t =
\left|
\log q^c_t(\hat{y}_t) -
\log q^0_t(\hat{y}_t)
\right|.
$$

其中 $\hat{y}_t$ 是学生实际生成的目标 token；这是目标 token 上的绝对 log-probability gap，不是两个词表分布间的 KL。$g_t$ 较大表示 privileged context 改变了教师对该位置的判断，但 PGTM 不据此断言其为人工定义的 reasoning token。gap 随后被映射为：

$$
w_t = f(g_t).
$$

在主要实现中，默认使用 exp-saturate 映射：

$$
w_t = 1 - \exp(-g_t / \tau),
$$

其中 $\tau$ 控制权重增长速度，raw mapping 下 $w_t \in [0,1)$。令

$$
d_t = \mathrm{JSD}_{0.5}(p_{\theta,t}, q^c_t)
$$

表示学生与 privileged teacher 在位置 $t$ 的标准 JSD。主实验启用 per-token clipping：

$$
\operatorname{clip}_{\delta}(z) = \min(z,\delta), \qquad \delta=0.05.
$$

则 PGTM 的实现目标为：

$$
\mathcal{L}_{\text{PGTM}} =
\frac{1}{\sum_t m_t}
\sum_{t=1}^{T}
m_t \cdot
\operatorname{clip}_{\delta}(w_t d_t).
$$

主实验使用带 clipping 的形式（`PGTM weighted`），未 clipping 的 raw 形式只在 loss-scale control 中出现。未 clipping 时上式退化为 $\sum_t m_t w_t d_t / \sum_t m_t$。需要说明，本文主实现不用 $\sum_t m_t w_t$ 重新归一化，因此 raw PGTM 同时改变 token 相对强度与整体 loss scale；后文 5.5 会单独控制这一混淆。无论是否 clipping，目标仍让学生靠近 privileged teacher，改变的是 token 级损失强度而非教师方向。

### 3.3 Reference Objectives and Baselines

#### 3.3.1 Dense OPSD Baseline

Dense OPSD 使用与 PGTM 相同的 student rollout 和 privileged teacher，但对所有有效 completion token 使用统一权重：

$$
\mathcal{L}_{\text{dense}} =
\frac{1}{\sum_t m_t}
\sum_{t=1}^{T}
m_t \cdot
\operatorname{clip}_{\delta}(d_t).
$$

Dense OPSD 等价于将 token weight 固定为 $w_t=1$，检验不做 token-level selectivity 时密集 privileged supervision 是否足够。它不使用 blind teacher；blind teacher 只用于 PGTM 的 gap 计算。

#### 3.3.2 Completion 内置乱控制

为检验短程收益是否依赖一条 completion 内权重与位置的精确对齐，我们对每个样本的有效 completion 位置集合 $V_i$ 采样置换 $\pi_i$，并使用 $\tilde{w}_{i,t}=w_{i,\pi_i(t)}$。prompt、padding、completion 长度、每条样本的权重多重集合、训练预算和其它超参数均保持不变；变化的只是权重落在哪些有效 token 上。这个设计排除了样本级重加权、长度差异和总体权重分布差异，因而主要检验“非均匀权重是否仍有效”与“原始位置排序是否必要”这两个问题。它不声称能够从单次置乱中证明某类 token 的因果价值。

#### 3.3.3 Signed Reversal Baseline

为比较 unsigned weighting 与 signed reversal，我们定义有符号 gap：

$$
s_t =
\log q^c_t(\hat{y}_t) -
\log q^0_t(\hat{y}_t).
$$

AntiSD-style baseline 使用其符号决定优化方向，可写为：

$$
\mathcal{L}_{\text{signed}} =
\frac{1}{\sum_t m_t}
\sum_{t=1}^{T}
m_t \cdot
\left[-s_t \cdot
\mathrm{KL}\!\left(q^c_t \,\|\, p_{\theta,t}\right)\right].
$$

最小化该目标时，$s_t>0$ 的位置被推离 privileged teacher，$s_t<0$ 的位置仍被推向它；实现中同样应用 clipping。该基线代表一种更激进的解释，本文只将其作为参照，不预设其正确。

### 3.4 Candidate Stabilization: Floor、Schedule 与 Artifact Gate

Raw PGTM 权重过尖时，少数 high-gap token 可能主导梯度；权重过平时，又会退化回 dense JSD。为考察这些风险，我们定义三类候选稳定化机制。

首先，weight floor 为每个有效 token 保留最小蒸馏权重：

$$
\tilde{w}_t = \max(w_t, \lambda_{\text{floor}}).
$$

这为低 gap token 保留最低蒸馏强度，避免其被完全忽视；它不同于后文额外加入的 dense JSD anchor。

其次，schedule 随训练进度逐渐降低 PGTM 分支的系数，并保留独立的 dense JSD 分量。令 $k$ 为优化步数、$K$ 为 schedule horizon，则线性衰减写为：

$$
\alpha_k = \max(0, 1-k/K), \qquad
\mathcal{L}_k = \alpha_k \mathcal{L}_{\text{PGTM}}^{\text{floor}} + \mathcal{L}_{\text{dense}}.
$$

这里的 dense term 是独立 anchor。因此该 schedule 在早期同时使用选择性 PGTM 与 dense JSD，随后逐步退回 dense JSD，对应“PGTM 是早期选择性信号，而非全程唯一目标”。

最后，artifact gate 作为可选的格式风险控制，对已知模板或格式 token 进行保守降权，例如空白、换行、`\boxed`、`####`、代码块 fence 和 EOS 等。该机制不是为了删除格式信息，也不是 PGTM 核心目标的一部分，而是用于检验输出形式 token 在 high-gap 情况下是否过度主导训练。

这些机制构成待检验的递进路径：raw PGTM 定义 token 权重，weight floor 保留低 gap token 的最低监督，floor-to-dense schedule 再把加权分支按阶段衰减到 dense JSD。600-step 对比选择 `floor=0.10` 而非 300-step 网格单点最优的 `floor=0.15`，因为该网格只是 seed42 单 seed 的筛选证据，不能将单个 cell 的选择外推为稳健最优；`floor=0.10` 也与早期 50/100/200-step 的 floor10 轨迹一致。

### 3.5 Gap Variants

为分析 raw gap 的噪声来源，我们定义多种仅用于诊断的 gap。记 $q^r_t$ 为只看到参考信息的 reference-only teacher，$q^e_t$ 为使用通用控制 prompt 的 empty-control teacher。则：

$$
g_t^{\text{ref}} =
\left|
\log q^r_t(\hat{y}_t) -
\log q^e_t(\hat{y}_t)
\right|
$$

衡量参考信息相对于空控制的影响。subtract-purified gap 定义为：

$$
g_t^{\text{pur}} =
\left[
g_t - \lambda g_t^{\text{ref}}
\right]_+,
$$

其中 $\lambda$ 是诊断用的 purification coefficient，$[z]_+=\max(z,0)$。question-conditioned gap 则定义为：

$$
g_t^{\text{question}} =
\left|
\left(\log q^c_t(\hat{y}_t)-\log q^r_t(\hat{y}_t)\right)
-
\left(\log q^0_t(\hat{y}_t)-\log q^e_t(\hat{y}_t)\right)
\right|.
$$

这些 gap 均不作为主训练目标，只用于诊断 privileged signal 是否集中于推理决策，还是混入普通词、格式 token 与 reference-only 风格效应。图 6 的 taxonomy 显示，original gap 的 reasoning-like share 仅 5.8%，purified gap 为 5.2%，question-conditioned/reference-only gap 分别提高到 14.1%/14.8%，但仍不是纯推理 token detector。因此本文将 privileged gap 定位为 noisy importance estimator。

## 4. 实验设置

### 4.1 数据与任务

训练数据来自 NuminaMath 派生的数学推理 prompt 集，每个样本包含问题与参考答案/参考解题信息。评估覆盖六个数学基准：GSM8K、MATH、Minerva Math、Gaokao 2023 EN、College Math 和 OlympiadBench。主指标是六基准 accuracy 的非加权宏平均。我们还报告 `metric-empty/unparseable`，即评测器未能得到有效分数或答案解析失败的样本数（对应 `*_metrics.json` 的 `empty_samples`）；它在六基准全部 10,469 个样本上做微平均，反映答案 marker 缺失、解析失败与格式漂移，但不直接替代 accuracy。

### 4.2 模型与训练协议

本文的焦点实验使用 Qwen2.5-Math-1.5B。学生与教师共享底座，仅教师端接收 privileged context；学生 rollout 使用普通 prompt，要求逐步推理并在 `\boxed{}` 中输出答案。训练只对 completion tokens 计算损失。

JSD 使用 $\beta=0.5$ 与 per-token clipping（0.05）。除 5.5 的 raw loss-scale 分析外，表 2/4 的 `PGTM weighted` 均指带 clipping 的主实现；表 3 专门报告 completion 内置乱控制。主训练实现使用 AdamW（$\mathrm{lr}=5\times10^{-6}$、$\beta_1=0.9$、$\beta_2=0.95$、weight decay $=0.01$），cosine schedule、5% warmup、gradient clipping $0.1$；学生 rollout 使用 temperature $1.0$、top-$p=0.95$、top-$k=20$。200/600-step matched runs 使用 micro-batch 1、gradient accumulation 8、effective batch size 8 和 `max_completion_length=512`；1030-step long run 使用 `max_completion_length=1024`。50/100-step 来自 seed 42 的独立 logging run，300-step 网格用于筛选 schedule/floor，200/600-step 则使用四 seed matched 对比。另有三颗匹配 seed（43/44/45）用于 completion 内置乱控制；该控制只置乱有效 completion 位置上的最终权重，不改变每条样本的权重多重集合、长度或训练预算。

表 1 进一步区分训练阶段边界：200/600-step 来自四个 seed 的同协议 matched 对比，1030-step 来自独立 long-run runs/checkpoints，只用于刻画长程边界。

| 证据 | 训练来源 | Max completion | 评估与解读 |
|---|---|---:|---|
| 200/600-step matched | 四个 seed 的同协议 matched 对比 | 512 | 相同六基准协议；用于短程可重复性与中程方向性比较 |
| 1030-step boundary | 独立 long-run runs/checkpoints | 1024 | 相同六基准协议；用于长程边界，不作为严格最终排行榜 |

### 4.3 Prompt、数据治理与复现边界

学生 prompt 为 `{question} Let's think step by step and output the final answer within \boxed{}.`，并通过 Qwen2.5-Math-1.5B 的 chat template 构造输入。privileged 分支在同一问题后加入 `Reference answer` 或 `Reference solution`，再附加“使用参考信息作为上下文、独立完成逐步推理、最终答案置于 `\boxed{}` 中”的过渡指令；blind 分支与学生使用相同的无特权 prompt。所有 teacher prompt 与 completion 的拼接、截断和 completion mask 均在同一训练脚本中完成。

本文当前只能将训练数据描述为 NuminaMath 派生数据，不能把这一描述误写成完整的数据集版本声明。正式投稿前，数据卡必须补充具体来源版本、样本规模、筛选与去重规则、参考答案/解题信息的构成、六个评测集的 split 与样本数、授权信息，以及训练集与评测集的 exact/near-duplicate contamination audit。在这些元数据完成前，本文的实验结论应被理解为当前数据构造与评测协议下的结果，而不是对某个公开数据版本的完全可复现实验声明。

### 4.4 Baselines 与 Variants

我们比较以下方法：

- Dense JSD：标准 OPSD token-level dense distillation。
- PGTM weighted：使用 privileged gap 作为候选 token-level supervision signal 的来源；置乱控制中保留同一权重多重集合，仅改变其在 completion 内的落点。
- PGTM combined：加权 PGTM 分支与 dense JSD 分支组合。
- AntiSD：使用 signed gap reversal 的对照方法。
- Floor/schedule PGTM：加入 weight floor 和 PGTM-to-JSD schedule。
- Artifact-gated PGTM：对已知模板和格式 token 进行保守降权。
- FiRe-OPD-style：使用 teacher-confidence weighting、valid-mean normalization 和 top-80% 保留策略的同框架复现配置。
- Purified OPSD：使用 reference-only component subtraction，purification coefficient 为 1.0。
- PACED：使用基于学生 pass rate 的样本级 frontier weighting，alpha=beta=0.5。

这些 baseline 分别对照等权监督、token-level reweighting、signed reversal、候选稳定化组件以及相邻选择性蒸馏方法。FiRe-OPD-style、Purified OPSD 和 PACED 已在 seed43--45 的相同 200-step 预算与六基准评测协议下完成复现；由于它们是同代码框架下的配置复现、且尚未覆盖 seed42，表 2a/2b 仅用于当前短预算设置内的方法定位，不替代 PGTM weighted 与 Dense JSD 的四 seed matched 对比。

## 5. 实验结果

### 5.1 跨训练阶段的证据链

不同训练时长回答不同问题：50/100-step checkpoint 观察信号何时出现，200-step matched-seed 检验固定短预算下的可重复性，300-step 网格探索候选稳定化配置，600-step matched-seed 给出中程延伸读数。由于没有同协议的 dense JSD 50/100-step checkpoint，早期结果只用于描述信号出现时机，不用于声称早期已优于 dense JSD。表 1 汇总各证据层级的读数，而非单一最终排行榜。

**表 1：跨训练阶段的核心证据。** 50/100-step 和 300-step 结果是 seed 42 的 checkpoint/grid 证据；200-step 和 600-step 结果是多 seed matched 对比。不同列的数值用于回答不同实验问题，不构成同一协议下的单一排行榜。

| 证据层级 | 训练设置 | Seed/规模 | Macro accuracy | Metric-empty/unparseable rate | 主要结论 |
|---|---|---:|---:|---:|---|
| 早期 checkpoint | PGTM floor10 @50 | 42 / 六基准 | 33.15 | 25.61% | PGTM run 已出现选择性信号 |
| 早期 checkpoint | PGTM floor10 @100 | 42 / 六基准 | 34.23 | 25.21% | 早期信号在 100 step 仍保持 |
| 短预算 matched 对比 | PGTM weighted @200 vs dense JSD | 4 seeds | 28.39 vs. 24.50 | 35.07% vs. 43.47% | 四颗 seed 均同方向 |
| 位置控制 | PGTM weighted vs. Original（completion 内置乱） | 3 seeds | 29.64 vs. 28.64 | 30.75% vs. 34.52% | 置乱条件平均高 1.00 pp；支持加权，不支持精确定位 |
| 中程策略筛选 | 最佳 floor/schedule @300 | 42 / 九格 | 29.53 | 33.03% | floor=0.15 + linear decay 为最佳 cell |
| 中程 matched 对比 | floor10 -> JSD decay @600 vs dense JSD | 4 seeds | 26.30 vs. 23.80 | 42.48% vs. 47.91% | 4 个 seed 中 3 个 accuracy 更高 |

这一证据链的核心是：privileged gap 的短程 selective signal 很快出现，但固定选择性目标并不天然适合无限延长训练；在部分中程设置中，floor、smooth decay 与 dense anchor 的组合给出较好的方向性读数，但尚不足以说明其能缓解退化或保证长程优势。

![Checkpoint trajectory](figures/pgtm_checkpoint_trajectory_followup.png)

**图 2：训练阶段轨迹。** seed 42 的 floor10 checkpoint probe 在 50/100 step 达到早期高点，随后固定 floor10 在 200--600 step 退化；floor10-to-JSD decay 是针对该现象测试的中程候选路径。50/100-step 与 200/400/600-step 来自相同配置族的 checkpoint 评估。

### 5.2 200-Step Matched-Seed 短预算结果

为避免把短程结果误读为单次运行的偶然现象，我们比较四颗随机种子下、相同预算与评估协议的 dense JSD 与 PGTM weighted。表 2 显示，PGTM weighted 在四个 seed 上均取得正向提升，平均 macro accuracy 从 24.50 升至 28.39（+3.90 pp），平均 metric-empty/unparseable rate 从 43.47% 降至 35.07%（-8.39 pp）。这一提升来自 benchmark 聚合层面的平均，而非单一数据集的异常。

**表 2：200-step matched-seed 短预算结果。**

| Seed | Dense JSD | PGTM weighted | Delta Acc | Dense Metric-empty | PGTM Metric-empty | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 26.00 | 27.65 | +1.65 | 4308 | 3844 | -464 |
| 43 | 25.82 | 30.35 | +4.53 | 4223 | 3255 | -968 |
| 44 | 22.30 | 28.18 | +5.88 | 4928 | 3653 | -1275 |
| 45 | 23.87 | 27.38 | +3.52 | 4743 | 3935 | -808 |
| Mean | 24.50 | 28.39 | +3.90 | 4550.5 | 3671.8 | -878.8 |

这一结果支持：在当前数据、模型与固定 200-step 预算下，按 privileged gap 重新分配 token-level supervision 与跨 seed、跨 benchmark 的短程正向读数相关。更谨慎地说，gap 暴露出一个具有短程训练价值的候选 token-level supervision signal，而非已经被证明的精确 token selector；这也不是 PGTM 在所有训练阶段都优于 dense JSD 的证据。

为加固同预算方法定位，我们在 seed43--45、200 steps 与相同六基准协议下复现 FiRe-OPD-style、Purified OPSD 和 PACED。表 2a 报告每种方法的 seed-level 原始 macro accuracy、三 seed 均值与样本级格式/解析失败统计；PGTM-vs-Dense 的四 seed 短预算结论仍以表 2 为准。

**表 2a：200-step、seed43--45 同预算方法对照。数值为宏平均 accuracy；括号内为三 seed 标准差。**

| Method | Seed 43 | Seed 44 | Seed 45 | Mean Acc | Metric-empty/unparseable | Rate | Delta vs. PGTM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense JSD | 25.82 | 22.30 | 23.87 | 23.99 (1.76) | 4631.3 | 44.24% | -4.64 pp |
| FiRe-OPD-style | 22.18 | 24.83 | 26.00 | 24.34 (1.96) | 4448.3 | 42.49% | -4.30 pp |
| Purified OPSD | 23.67 | 21.45 | 23.62 | 22.91 (1.27) | 4960.7 | 47.39% | -5.73 pp |
| PACED | 22.63 | 29.92 | 29.05 | 27.20 (3.98) | 3839.3 | 36.67% | -1.44 pp |
| **PGTM weighted** | **30.35** | **28.18** | **27.38** | **28.64 (1.54)** | **3614.3** | **34.52%** | **0.00 pp** |

在这三个 seed 和已测配置中，PGTM weighted 的 macro accuracy 均为最高，平均 accuracy 比第二名 PACED 高 1.44 pp、比 Dense JSD 高 4.64 pp；同时其 metric-empty/unparseable rate 最低。PACED 的均值最接近 PGTM，但 seed 间波动更大（3.98 vs. 1.54）。这些读数加强了一个受限判断：在当前 200-step 数学 OPSD 协议和所复现配置中，PGTM 的短程正向读数不依赖单一随机种子；它们不构成对原始方法实现或其它训练预算的普遍排序。

**表 2b：200-step、seed43--45 六基准 accuracy（均值 ± 标准差）。**

| Benchmark | Dense JSD | FiRe-OPD-style | Purified OPSD | PACED | PGTM weighted |
|---|---:|---:|---:|---:|---:|
| GSM8K | 29.90 ± 3.04 | 29.10 ± 4.06 | 28.03 ± 2.16 | 32.40 ± 7.57 | **37.27 ± 2.80** |
| MATH | 35.87 ± 2.80 | 36.30 ± 4.12 | 32.23 ± 1.16 | 40.90 ± 6.56 | **42.80 ± 2.10** |
| Minerva Math | 7.33 ± 1.00 | 7.73 ± 0.35 | 7.63 ± 1.50 | **10.07 ± 0.57** | 9.93 ± 1.29 |
| Gaokao 2023 EN | 25.80 ± 2.14 | 26.07 ± 1.80 | 24.93 ± 1.60 | 30.23 ± 5.50 | **31.43 ± 2.06** |
| College Math | 29.57 ± 2.03 | 29.53 ± 0.42 | 27.47 ± 2.11 | 30.90 ± 2.52 | **32.13 ± 1.60** |
| OlympiadBench | 15.50 ± 1.04 | 17.30 ± 1.22 | 17.17 ± 0.51 | **18.70 ± 1.83** | 18.27 ± 0.70 |

表 2b 显示，PGTM 在六个基准中四个取得最高平均 accuracy；在 Minerva Math 与 OlympiadBench 上，PACED 的均值略高，但其跨 seed 方差也更大。因而本文将结论限定为当前三 seed、200-step 配置内的 macro-average 优势，而不声称 PGTM 在每个 benchmark、训练预算或相邻方法实现上逐项支配。

### 5.3 Completion 内置乱控制

为区分“非均匀加权有效”与“原始 gap 位置已经被准确识别”，我们在 seed 43--45 上进行 completion 内置乱对照。表 3 中的 `PGTM weighted (permuted)` 按当前实验表格口径表示置乱条件下的 PGTM 加权结果，`Original` 表示未置乱的原始对照。两者逐样本保留相同的最终权重多重集合、completion 长度、训练预算与评测脚本；因此比较的重点是权重分配的形式，而不是样本选择或总权重规模。

**表 3：completion 内置乱控制。** `Delta Acc` 为 PGTM weighted 相对 Original 的 accuracy 差值；metric-empty/unparseable 越低越好。

| Seed | Original | PGTM weighted (permuted) | Delta Acc | Original Metric-empty | PGTM Metric-empty (permuted) |
|---:|---:|---:|---:|---:|---:|
| 43 | 30.35 | **31.65** | **+1.30** | 3255 | **2881** |
| 44 | 28.18 | **28.77** | **+0.59** | 3653 | **3338** |
| 45 | 27.38 | **28.50** | **+1.12** | 3935 | **3440** |
| Mean | 28.64 | **29.64** | **+1.00** | 3614.3 | **3219.7** |

三个匹配 seed 上，PGTM weighted 均高于 Original，平均提升 1.00 pp；metric-empty/unparseable count 同时下降 394.6。由于该控制保持每条 completion 的权重集合和总尺度不变，这一结果支持一个较窄但重要的结论：短程收益不必依赖原始权重序列的精确位置对齐，gap 仍可能提供具有训练价值的候选 token-level supervision signal。与此同时，置乱版优于原始版意味着本文不能进一步声称 privileged gap 已经学会了可解释的 token 价值排序；更稳妥的解释是，PGTM 当前首先提供了一个有用的“强调多少”的信号，而“强调哪里”的定位仍不充分。

这一结果与 6.1 的 token taxonomy 一致：gap 对推理、语义、结构和格式 token 都可能敏感，因而它适合作为带噪声的监督强度信号，而不是 faithful rationale extractor 或精确 span selector。该对照也不证明随机置乱在其它模型、任务或训练时长下必然更优，结论范围仍限于当前三 seed、200-step 数学 OPSD 协议。

### 5.4 200-Step Compute-Aligned 消融

表 4 给出 200-step compute-aligned 目标形式消融。PGTM weighted 将 macro accuracy 从 26.00 提高到 27.65，并把 metric-empty/unparseable count 从 4308 降到 3844；PGTM combined 的精度提升较小；AntiSD 明显失稳，accuracy 降至 14.38，metric-empty/unparseable count 增至 5915。

**表 4：200-step compute-aligned 目标形式消融。**

| Method | GSM8K | MATH | Minerva | Gaokao | College | Olympiad | Mean Acc | Metric-empty/unparseable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense JSD | 32.8 | 38.3 | 9.2 | 25.7 | 31.6 | 18.4 | 26.00 | 4308 |
| PGTM weighted | 35.3 | 42.4 | 10.7 | 28.8 | 31.1 | 17.6 | 27.65 | 3844 |
| PGTM combined | 37.1 | 41.5 | 7.7 | 26.8 | 31.6 | 16.0 | 26.78 | 3958 |
| AntiSD | 17.9 | 24.2 | 4.0 | 16.9 | 7.3 | 16.0 | 14.38 | 5915 |

这一单 seed 消融与 matched-seed 短预算结果方向一致：PGTM 的正向读数同时出现在 accuracy 与 metric-empty/unparseable rate 上；额外 dense 分支并未在该预算下自动改善结果，dense anchoring 的作用仍需结合训练时长、floor 与 schedule 分析。

### 5.5 Loss-Scale Matched Control

当前 PGTM 实现使用

$$
\mathcal{L}_{\mathrm{PGTM}} =
\frac{\sum_t m_t w_t \mathrm{JSD}_t}{\sum_t m_t},
$$

而不是用 $\sum_t m_t w_t$ 归一化。因此 raw PGTM 同时改变 token 相对强度与整体 loss scale；训练期 logging 中 floor10 分支的 valid-token weight mean 约为 0.119，说明不能只凭 raw PGTM 排除尺度差异。

为区分这两个因素，我们补充逐样本 `valid_mean` 归一化。更严格的尺度控制应在一个 effective optimizer update 的全部有效 token 上实施 `batch_mean`，使其权重均值为 1，同时保持 token 间的相对权重；当 physical micro-batch 小于 effective batch 时，仅在单个 micro-batch 内归一化会退化为逐样本或小批量控制。当前尚无这种 update-level `batch_mean` 的完整评测结果，因此本文不将尺度混淆视为已排除的问题。

| Setting | Mean Acc | Metric-empty/unparseable | Rate | Interpretation |
|---|---:|---:|---:|---|
| Dense JSD @200 | 26.00 | 4308 | 41.15% | dense reference |
| PGTM weighted, raw | 27.65 | 3844 | 36.72% | selectivity + lower aggregate scale |
| PGTM weighted, valid_mean | 21.22 | 5064 | 48.37% | scale normalized per sample, but worse |
| PGTM combined, raw | 26.78 | 3958 | 37.81% | dense anchor + raw PGTM |
| PGTM combined, valid_mean | 22.92 | 4847 | 46.30% | per-sample normalization still worse |

`valid_mean` 反而使 weighted 分支 accuracy 从 27.65 降至 21.22、metric-empty/unparseable rate 从 36.72% 升至 48.37%。这与“收益只由较小整体尺度造成”的简单解释不一致，但 `valid_mean` 同时改变样本间的相对贡献；在 update-level `batch_mean` 完成前，本文不将尺度混淆视为完全排除。

### 5.6 短程 Bootstrap 稳健性

我们对 200-step 六 benchmark 聚合结果做 bootstrap。Benchmark-level resampling 给出 +1.65 pp 平均提升，95% CI 为 [0.217, 3.067] pp；aggregate-binomial bootstrap 的 95% CI 为 [-0.043, 3.371] pp，略跨过 0。metric-empty/unparseable count 的下降更稳定，观测差 -464，95% CI [-602, -325]。

该分析针对表 4 的单次 compute-aligned 对比，说明 accuracy 改善不像是 benchmark composition artifact，但不替代 matched-seed 证据，也不等于 per-sample 显著性检验。

![200-step bootstrap](figures/pgtm_200step_bootstrap.png)

**图 3：200-step 短程信号的 bootstrap 分析。** accuracy 的正向区间在 aggregate-binomial bootstrap 下略跨过 0，metric-empty/unparseable 的下降区间更稳定；该图支持短程方向性信号，而非严格的 per-sample 显著性结论。

### 5.7 600-Step Floor-to-Dense Schedule

由于 fixed PGTM 在长程训练中可能过度依赖 noisy high-gap token，我们测试 floor10-to-JSD linear decay：保留 0.10 floor，在 600 steps 内将 PGTM 分支衰减到 0，同时保留 dense JSD anchor。

四 seed matched setting 中，dense JSD mean accuracy 为 23.80，decay 为 26.30（+2.50 pp）；metric-empty/unparseable rate 从 47.91% 降至 42.48%（-5.43 pp）。decay 的 seed 间标准差为 3.64，低于 dense JSD 的 5.27，但仍存在较大 variance，因此应写作中程方向性候选而非稳定优势。

**表 5：600-step matched-seed schedule 对比。**

| Seed | Dense Mean | Dense Metric-empty | Decay Mean | Decay Metric-empty | Delta Mean | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 18.13 | 6141 | 20.87 | 5600 | +2.74 | -541 |
| 43 | 26.10 | 4514 | 27.73 | 4163 | +1.63 | -351 |
| 44 | 21.02 | 5753 | 28.08 | 4033 | +7.07 | -1720 |
| 45 | 29.97 | 3654 | 28.53 | 3992 | -1.43 | +338 |
| Mean | 23.80 | 5015.5 | 26.30 | 4447.0 | +2.50 | -568.5 |

四个 seed 中三个 accuracy 更高，平均提升 2.50 pp；但现有 bootstrap 区间跨过 0，因此本文不把它表述为统计显著优势。

![600-step schedule bootstrap](figures/pgtm_schedule_600_bootstrap.png)

**图 4：600-step schedule 的 matched-seed bootstrap。** 四 seed aggregate 提供正向中程读数，但现有 bootstrap 仅覆盖 seed43--45，accuracy 区间跨过 0，应理解为 promising but inconclusive 的方向性证据。

### 5.8 300-Step Schedule/Floor 网格

为检验稳定化是否依赖某个 floor 或 schedule，我们在 seed 42 上运行 3 个 floor（0.05/0.10/0.15）与 3 个 schedule（linear/cosine/early-then-off）的九格实验。单点最优是 `floor=0.15 + linear_decay`（macro accuracy 29.53）。按 floor 聚合后，linear decay 平均 macro accuracy 为 28.39，优于 cosine 的 25.26 与 early-then-off 的 25.24，平均 metric-empty/unparseable rate 也最低。

在这组单 seed 网格内，linear decay 的跨 floor 聚合读数较高，但并非逐点支配其它 schedule；因此我们只将 linear decay 作为 600-step 的候选配置，不把最佳 cell 当作最终方法性能或稳健超参数结论。

![300-step schedule/floor grid](figures/pgtm_schedule_300_grid.png)

**图 5：300-step floor/schedule 网格。** linear decay 的跨 floor 聚合表现最好，但网格仍是 single-seed 设计筛选证据。

### 5.9 长程边界：1030-Step 结果

1030-step 给出 PGTM 的关键边界。Dense JSD @1030 的 macro accuracy 为 34.07，PGTM weighted/OPSD long-run 为 30.15，floor10-to-JSD decay 为 28.48；metric-empty/unparseable count 分别为 3057、3677 和 4291。三项结果来自独立 long-run runs/checkpoints，用于刻画长程边界，不代表同一 optimizer resume 下的最终排行榜。

**表 6：1030-step 长程边界。**

| Method | Mean Acc | Metric-empty/unparseable | Metric-empty Rate | 结论 |
|---|---:|---:|---:|---|
| Dense JSD @1030 | 34.07 | 3057 | 29.20% | 长程 anchor |
| PGTM weighted / OPSD @1030 | 30.15 | 3677 | 35.12% | fixed weighting 仍落后 |
| Floor10 -> JSD decay @1030 | 28.48 | 4291 | 40.99% | schedule 不可直接外推 |

这个负结果限定了本文的结论：PGTM 不是 dense JSD 的简单替代品。现有证据只支持早期出现、并在固定短预算下可复现的 selective signal；600-step 仅提供中程方向性读数，长程边界尚未解决。显式保留该边界，避免把短程与中程观察外推到最终训练长度。

## 6. 分析

### 6.1 Privileged Gap 到底选择了什么 Token？

本节用固定人工 token 词典把每样本 top-10 高权重 token 分为 ordinary word、numeric、math-symbol、connector、reasoning-like、artifact 和 other。图 6 显示，original 与 purified gap 主要由 ordinary word 和 other symbols 构成，reasoning-like share 分别只有 5.8% 和 5.2%；question-conditioned 与 reference-only gap 提升到 14.1% 和 14.8%，numeric token 占比更高，但整体仍非纯推理 token detector。

![Gap definition taxonomy](figures/coling_gap_definition_taxonomy.png)

**图 6：不同 privileged-gap definition 的 high-weight token taxonomy。** raw gap 不能直接解释为关键推理 token；question-conditioned/reference-only gap 提高 reasoning-like 比例，但仍有大量 neutral token。

这一发现直接限制 PGTM 的 claim：它可以利用 privileged context sensitivity 构造一个可能具有短程训练价值的候选 token-level weighting signal，但不能自动发现具有固定语义价值的关键推理 token；purification、floor 和 schedule 只是应对 gap noise 的候选机制，而非已被证明的必要组件。

completion 内置乱控制进一步把“加权信号有效”与“位置排序正确”区分开来：在保持每条 completion 权重多重集合不变的条件下，置乱条件下的 PGTM weighted 仍高于 Original，且平均高 1.00 pp。因而，当前证据更适合支持 gap 产生了可利用的非均匀监督强度，而不适合支持 gap 已经完成了语义可解释的 token 定位。置乱版的正向结果也提示，当前原始位置排序可能包含噪声；这应被作为方法边界写入，而不是被重新解释成定位成功。

### 6.2 为什么不用 Signed Reversal？

图 7 给出 signed vs unsigned decomposition。Unsigned、positive signed-gap 与 negative signed-gap top tokens 的 useful-type share 分别为 79.7%、79.5% 和 78.6%；positive bucket 中 word 占 72.8%，numeric/math-symbol/connector 合计约 6.7%，artifact 仅约 1.2%。这说明 positive shift 并非 artifact-dominated，但 useful-type 不等于 reasoning-token share。

![Signed unsigned risk](figures/coling_signed_unsigned_risk.png)

**图 7：Signed reversal 的误伤风险。** positive signed-gap top tokens 主要是 ordinary word，并含部分 numeric/math-symbol/connector；直接反转可能排斥仍具语义或代数价值的 token。

这解释了 AntiSD 在表 4 中的失稳：其 accuracy 仅 14.38，metric-empty/unparseable count 达 5915，missing marker 与 code block leakage 明显恶化。问题不只是分数低，而是 signed reversal 的设计假设在当前数学推理设置下不可靠。

### 6.3 个案分析：高 Gap Token 与失败模式

定性案例显示，高 gap token 有时落在计算动作、数值、变量和结构转换处，如 GSM8K 中的 `Calculate`、`Average`、`difference`，以及 OlympiadBench 中的 `final`、`number` 与数值 token。这支持“privileged context 会改变教师对部分语义位置的判断”的机制直觉。

![Case study](figures/pgtm_case_study_token_weights.png)

**图 8：高 gap token 的定性案例。** privileged gap 有时落在计算动作、数值和结构转换处，也会覆盖普通词、问题条件词与答案格式位置。

但这些案例也暴露边界：部分样本缺少 `\boxed{}` 或 `####` marker，导致答案无法解析；另一些在 max completion length 附近被截断，或出现 Markdown/code-block 漂移。这些案例提示 PGTM 可能同时影响推理、输出格式与终止行为；它们不能证明因果机制，但说明 dense anchor 与格式控制值得作为后续诊断方向。

### 6.4 输出 Artifact 与长程不稳定性

输出 artifact 与 PGTM 的长程退化同时出现，但当前实验不能据此判定因果关系。1030-step floor10-to-JSD decay 的 average words 为 1247.5，missing marker 34.9%，code block leakage 13.3%。加入 evaluation-time no-code-fence stop 后，code block leakage 降至 0.0%，但 macro accuracy 从 28.48 降到 25.15，missing marker 从 34.9% 升至 45.1%。

![Artifact quality](figures/pgtm_artifact_quality_followup.png)

**图 9：输出 artifact 与评测质量的权衡。** no-code-fence stop 定向降低 code-block leakage，但会损害答案 marker 与 macro accuracy。

这说明简单 hard stop 会截断部分仍可能正确的生成。更合适的方向是在 logits-level 或 training objective 中控制代码块 token、答案 marker 与终止行为。

## 7. 消融实验

### 7.1 Gap Definition

与 6.1 的 taxonomy 一致，gap definition 的作用应被理解为诊断和稳定化，而不是证明某个 gap 已能精确定位推理 token：original 与 purified gap 的 reasoning-like share 均较低，question-conditioned 与 reference-only gap 则更偏题面数值和数学符号，但仍会选中普通名词与题面 token。

### 7.2 Weight Floor 与 Schedule

第 5.8 节已经给出 300-step floor/schedule grid 的单 seed 读数。表 7 进一步列出九个 cell，便于复现：`floor=0.15 + linear_decay` 是该网格中的单点最优，linear decay 的跨 floor 聚合读数也较高。

**表 7：300-step floor/schedule grid。**

| Rank | Floor | Schedule | Macro Acc | Metric-empty | Metric-empty Rate |
|---:|---:|---|---:|---:|---:|
| 1 | 0.15 | linear_decay | 29.53 | 3458 | 33.03% |
| 2 | 0.10 | cosine_decay | 28.83 | 3857 | 36.84% |
| 3 | 0.05 | linear_decay | 28.62 | 3879 | 37.05% |
| 4 | 0.10 | early_then_off | 28.33 | 4033 | 38.52% |
| 5 | 0.10 | linear_decay | 27.03 | 4235 | 40.45% |
| 6 | 0.05 | cosine_decay | 26.95 | 3983 | 38.05% |
| 7 | 0.05 | early_then_off | 24.03 | 4742 | 45.30% |
| 8 | 0.15 | early_then_off | 23.35 | 5098 | 48.70% |
| 9 | 0.15 | cosine_decay | 19.98 | 5672 | 54.18% |

该网格提示 weight floor 与平滑衰减值得进一步检验，但它仍是 single-seed 300-step 设计，适合解释候选超参数选择，不适合单独作为最终方法优越性或稳定性的证据。

### 7.3 Artifact Gate

Template artifact gate 在 200-step 多 seed 结果中给出较高 accuracy 和较低 metric-empty/unparseable rate。seed 42/43/44 的 mean accuracy 分别为 35.97、33.78 和 27.90，三 seed 均值为 32.55；平均 metric-empty/unparseable count 为 2959.7。这个结果说明 artifact-aware weighting 可能是 PGTM 稳定化的重要方向。

不过，artifact gate 并未完全解决所有格式问题。例如 code block rate 仍在 15.3% 到 20.2% 之间变化，说明模板 token 降权和代码块抑制并不是同一个问题。论文中应将 artifact gate 写成稳定性诊断与候选机制，而非最终解决方案。

## 8. 局限性

首先，raw privileged gap 不是纯推理 token detector：original gap 的 reasoning-like share 仅 5.8%，因此 PGTM 可用于加权蒸馏，但不能直接作为 faithful rationale extraction。

其次，固定短预算下的正向读数不能保证中长程优势。200-step 四 seed 支持 selective signal；600-step 仅给出方向性读数；1030-step 中 fixed weighting 与 floor-to-dense schedule 均仍落后于 dense JSD。`valid_mean` 控制未改善结果，而 update-level `batch_mean` 尚未完成。因此本文不能声称 PGTM 已替代 dense OPSD。

此外，completion 内置乱控制支持的是“非均匀监督强度有用”，而不是“privileged gap 已准确识别每个 token 的价值”。在当前三 seed、200-step 条件下，置乱条件下的 PGTM weighted 平均高于 Original 1.00 pp；这使得精确的原始位置排序仍是未解决问题，也意味着本文不应把 PGTM 描述为可解释的 token selector 或 rationale span detector。该正向置乱结果同样不能外推为随机位置在其它任务、模型或训练时长下必然更优。

第三，当前证据主要限于数学推理。该领域的 token taxonomy、答案 marker 与 code-block artifact 未必迁移到代码生成、多模态问答或 agent trajectory；迁移时需重新诊断 privileged context 与 signed-shift 风险。此外，FiRe-OPD-style、Purified OPSD、PACED 虽已完成 seed43--45 的同协议复现，但仍是同框架配置复现；bootstrap 与 50/100-step/300-step 证据仍是 benchmark/seed 聚合或单 seed 读数。因此，表 2a/2b 仅支持当前 200-step 设置内的方法定位，不能作为对原始论文实现或所有相邻方法的普遍排名。

最后，artifact mitigation 仍不完善。No-code-fence stop 可将 code block leakage 降到 0，但会损害 accuracy 与 marker 可解析性。未来需要更细粒度的 logits-level 控制、答案 marker 保护与训练期 artifact-aware objective。

## 9. 结论

本文提出 PGTM，一种基于 privileged teacher gap 的 token-level selective on-policy distillation 方法。其核心是检验：教师对 privileged context 的敏感性是否可作为具有候选训练价值的 token-level weighting signal，用于在同一条 completion 内重新分配 JSD 强度。

实验表明，选择性信号在 50/100-step 已出现；在当前数学 OPSD 协议和固定 200-step 预算下，四 seed 的 PGTM weighted 相对 dense JSD 平均提升 3.90 pp。三 seed completion 内置乱控制中，PGTM weighted 相对 Original 平均提升 1.00 pp，且 metric-empty/unparseable count 同步下降；这一结果支持 privileged gap 暴露出具有短程训练价值的候选 token-level supervision signal，但不支持把 gap 解释为已解决的精确位置排序。600-step 的 selective-to-dense 平均提升 2.50 pp 仅构成方向性读数，而 1030-step 表明当前固定选择性权重与所测 schedule 均非全程最优。本文的主要 takeaway 不是“PGTM 永远优于 dense JSD”，而是：privileged gap 可作为一个在固定短预算下可复现的候选 token-level selective signal；其长程稳定性、尺度控制、位置解释性和 artifact interaction 仍需进一步验证。

## 参考文献（候选，部分已核验）

以下条目均已在 arXiv 页面核对题名、首位作者、提交时间和 arXiv 编号；截至 2026 年 9 月 9 日，本文不对这些预印本的会议接收状态作额外断言。

1. Siyan Zhao et al. (2026). *Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models*. arXiv:2601.18734. https://arxiv.org/abs/2601.18734
2. Yuying Li et al. (2026). *Filter, Then Reweight: Rethinking Optimization Granularity in On-Policy Distillation*. arXiv:2606.02684. https://arxiv.org/abs/2606.02684
3. Yuanda Xu et al. (2026). *PACED: Distillation and On-Policy Self-Distillation at the Frontier of Student Competence*. arXiv:2603.11178. https://arxiv.org/abs/2603.11178
4. Guobin Shen et al. (2026). *Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information*. arXiv:2605.11609. https://arxiv.org/abs/2605.11609
5. Zhanming Shen et al. (2026). *Purified OPSD: On-Policy Self-Distillation Without Losing How to Think*. arXiv:2607.02234. https://arxiv.org/abs/2607.02234
6. Yifeng Liu et al. (2026). *Self-Distilled Policy Gradient*. arXiv:2606.04036. https://arxiv.org/abs/2606.04036
7. Shenzhi Yang et al. (2026). *OPRD: On-Policy Representation Distillation*. arXiv:2606.06021. https://arxiv.org/abs/2606.06021
8. Meng Wang et al. (2026). *Denser != Better: Limits of On-Policy Self-Distillation for Continual Post-Training*. arXiv:2607.01763. https://arxiv.org/abs/2607.01763
9. Geoffrey Hinton, Oriol Vinyals, and Jeff Dean (2015). *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531. https://arxiv.org/abs/1503.02531
10. J. Lin (1991). *Divergence Measures Based on the Shannon Entropy and the Jensen-Shannon Divergence*. IEEE Transactions on Information Theory, 37(1), 145-151.

数据集引用仍需补齐或确认版本：GSM8K、MATH、Minerva/量化推理、Gaokao 2023 EN、OlympiadBench，以及当前项目内部使用的 College Math 划分。尤其是 College Math 的公开来源和具体 split 不能仅凭数据集名称推断，定稿时应根据实际下载版本补充。

## 附录 A：图表清单

| 编号 | 文件 | 作用 |
|---|---|---|
| Figure 1 | `figures/pgtm_method_framework_v2.png` | 方法总览，解释 student rollout、shared-parameter no-grad privileged/blind branches 和 weighted JSD。 |
| Figure 2 | `figures/pgtm_checkpoint_trajectory_followup.pdf` | 支撑 50/100/200/400/600-step 训练阶段证据链；不同点的 run 来源在 caption 中说明。 |
| Figure 3 | `figures/pgtm_200step_bootstrap.pdf` | 支撑 200-step short signal 及其统计边界。 |
| Figure 4 | `figures/pgtm_schedule_600_bootstrap.pdf` | 支撑 600-step schedule 的方向性改进和统计边界。 |
| Figure 5 | `figures/pgtm_schedule_300_grid.pdf` | 支撑 floor/schedule 消融。 |
| Figure 6 | `figures/coling_gap_definition_taxonomy.pdf` | 支撑 raw gap noisy importance estimator 的分析。 |
| Figure 7 | `figures/coling_signed_unsigned_risk.pdf` | 支撑 signed reversal 风险分析。 |
| Figure 8 | `figures/pgtm_case_study_token_weights.png` | 支撑定性案例。 |
| Figure 9 | `figures/pgtm_artifact_quality_followup.pdf` | 支撑 artifact/stability discussion。 |

## 附录 B：仍待核验的引用与实验占位

提交前需要查证并补 BibTeX：

1. 将正文中的作者-年份引用转换为最终投稿格式的 BibTeX。
2. 核对 GSM8K、MATH、Minerva/量化推理、Gaokao 2023 EN、OlympiadBench 和 College Math 的实际数据版本与 split。
3. FiRe-OPD-style、Purified OPSD 和 PACED 已补齐 seed43--45，但仍应避免将同框架复现结果等同于官方实现或包装为对所有相邻方法的全面胜出。
4. 补充 per-sample paired significance，以及更完整的 600/1030-step schedule 多 seed 复现。
5. 若后续加入跨任务实验，再补充代码生成或多模态问答中的 privileged-gap transfer。
