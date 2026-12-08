# ECSD：Error-Conditioned Self-Distillation

> 基于错误感知的自适应在线自蒸馏框架

---

## 1. 动机与出发点

### 1.1 现有方法的局限

**OPSD 的核心问题**：直接将参考答案塞入教师上下文，教师会不可避免地"抄近道"——沿着参考答案的推理风格生成轨迹，而非维持模型自身的推理风格。这导致蒸馏信号与学生的真实分布产生风格偏差，学生学到的是"如何模仿参考答案"，而不是"如何修正自己的推理"。

**GRPO 的核心问题**：对于模型完全答不对的题目，所有 rollout 的奖励均为 0，梯度信号消失，训练陷入停滞。这类"全错题"恰恰是最需要学习的样本。

**SFT 的核心问题**：强制模仿（Forward KL）会导致模式覆盖（mode-covering），在模型分布与专家分布差异较大的区域产生虚假概率，破坏后续 RL 的探索空间（TRAPO 论文中已有实验验证）。

### 1.2 核心洞察

> 教师应该"看到学生的错误之后"再给出指导，而不是直接给出正确答案。

这与人类学习的直觉一致：一个好的老师不会只把答案写在黑板上，而是先看学生哪里做错了，再有针对性地讲解。同时，不同难度的题目应该采用不同的训练策略：完全不会的题需要密集的 token 级引导，部分会的题用 RL 强化已有的正确路径即可。

---

## 2. 框架总览：ECSD

**ECSD（Error-Conditioned Self-Distillation）** 是一个三阶段自适应训练框架，根据模型在每道题上的通过率（pass rate）动态分配训练策略：

```
阶段 0：TrSFT 预热（可选，约 100-200 steps）
    ↓
阶段 1：多路 Rollout + 通过率估计（每道题采样 k=8 条）
    ↓
    ├── pass@k = 0（全错）  →  Error-Conditioned OPSD（EC-OPSD）
    ├── 0 < pass@k < 1（部分对）  →  On-Policy RL（GRPO）
    └── pass@k = 1（全对）  →  跳过 或 轻量 EC-OPSD（见 §4.4）
```

整个框架不依赖任何外部教师模型，所有角色（学生、教师、经验总结者）均由同一个模型在不同上下文条件下扮演。

---

## 3. 阶段 0：TrSFT 预热

### 3.1 为什么需要预热

直接从 base 模型开始做 OPSD/RL，教师信号的质量高度依赖模型的初始理解能力。对于较弱的模型，即使教师看到了参考答案，也无法产生有效的分布引导（OPSD 论文中 1.7B 模型效果有限的原因之一）。

标准 SFT 预热存在一个根本性问题（TRAPO 论文 §2.2 实验验证）：SFT 的 Forward KL 目标会产生**模式覆盖（mode-covering）**现象，将概率分配到专家分布和当前模型分布都不支持的"空洞区域"，导致模型生成重复或错误的 token，破坏后续 RL 的探索空间。

TrSFT 预热的目标不是让模型"记住"正确答案，而是让模型进入一个**对问题结构有基本理解**的状态，同时保留足够的探索空间供后续 RL 使用。

### 3.2 TrSFT 目标函数

标准 SFT 使用 Forward KL（NLL loss），其梯度为：

$$\nabla_\theta \mathcal{L}_{\text{SFT}} = -\sum_n \frac{1}{p_\theta(y_n)} \nabla_\theta p_\theta(y_n)$$

当 $p_\theta(y_n)$ 很小（模型对该 token 几乎没有概率）时，梯度会爆炸，强行将模型推向专家分布的所有模式，产生 mode-covering 问题。

TrSFT 通过引入信任域参数 $\alpha \in (0, 1]$ 对每个 token 的梯度权重进行裁剪：

$$w_n = \min\left(1,\ \alpha \cdot \frac{p_\theta(y_n)}{p_E(y_n)}\right)^{-1} = \min\left(1,\ \frac{\alpha \cdot p_\theta(y_n)}{p_E(y_n)}\right)$$

实际实现中，等价于对 token 级损失乘以权重：

$$\mathcal{L}_{\text{TrSFT}} = -\sum_n \min\left(1,\ \frac{p_\theta(y_n)}{p_E(y_n) / \alpha}\right) \cdot \log p_\theta(y_n  \mid x, y_{<n})$$

- **在信任域内**（$p_\theta$ 与 $p_E$ 接近，比值接近 1）：权重为 1，等价于标准 Forward KL
- **在信任域外**（$p_\theta$ 远小于 $p_E$，比值远小于 1）：权重衰减，梯度被压制，等效向 Reverse KL（mode-seeking）偏移，避免强制覆盖低概率区域

这一设计的理论依据：Reverse KL 具有 mode-seeking 特性，只会让模型专注于专家分布最显著的模式，而不会在空洞区域产生虚假概率。

### 3.3 预热数据选择策略

预热阶段**只使用模型能部分理解的题目**（即 pass@k > 0 的题目），对完全不会的题目跳过。

具体做法：
1. 在预热前，对训练集每道题采样 $k=4$ 条 rollout 做快速通过率估计
2. 只将 pass@4 > 0 的题目纳入 TrSFT 预热数据集
3. 对于 pass@4 > 0 的题目，从其正确 rollout 中选取最短的一条作为 SFT 目标（最短正确轨迹通常更简洁，减少风格模仿风险）

这避免了在模型完全无法理解的样本上做无效的模式覆盖，同时保证了预热数据的质量。

---

## 4. 阶段 1：自适应训练策略

### 4.1 通过率估计

对每道训练题目，采样 $k$ 条 rollout（推荐 $k=8$），用规则验证器（答案匹配，如 `\boxed{}` 内容比对）计算通过率：

$$\text{pass@}k(x) = \frac{\text{正确 rollout 数}}{k}$$

根据通过率将题目分为三类，分别采用不同的训练策略。

---

### 4.2 策略 A：EC-OPSD（全错题，pass@k = 0）

这是本框架最核心的创新点。

#### 4.2.1 经验总结生成（Experience Summarization）

对于全错题，不直接将参考答案给教师，而是先让模型生成一段**错误分析与经验总结**。

**第一步：构造经验总结 prompt**

从 $k$ 条错误 rollout 中选取 1-2 条代表性错误轨迹（选取标准：覆盖不同的错误模式，优先选择推理步骤最长的，因为它包含更多可分析的信息）。对每条错误轨迹，截取至答案生成前的推理部分（去掉最终错误答案 ，只保留推理过程）。

经验总结 prompt 构造如下：

```
[问题 x]

=== 我的尝试（错误推理过程）===
{错误轨迹的推理部分，截断至最多 512 tokens}

=== 正确解法 ===
{参考答案 y*}

请分析上述尝试在哪个关键步骤出现了错误，正确的思路应该是什么。
用自己的语言总结解题经验和关键洞察，不要复述参考答案的具体步骤。
```

模型基于此 prompt 生成经验总结 $s$（最大长度 1024 tokens）。

**第二步：构造教师上下文**

将经验总结 $s$ 作为教师的额外上下文，构造教师 prompt：

```
[问题 x]

=== 解题经验 ===
{经验总结 s}

请基于以上经验，用自己的推理方式一步步解决这道题，
把最终答案放在 \boxed{} 中。
```

教师分布为 $p_T(\cdot \mid x, s)$，注意这里**没有直接给教师参考答案**，只给了从错误中提炼的经验。

#### 4.2.2 为什么这样设计

- **避免风格模仿**：教师看到的不是参考答案本身，而是从错误中提炼的经验，这迫使教师用模型自身的推理风格重新推导，而不是照抄参考答案的推理路径
- **错误对比信号**：经验总结中包含了"哪里错了"的信息，教师分布会在出错的关键 token 位置与学生分布产生最大的 KL 差异，蒸馏信号天然集中在真正需要纠正的地方
- **解决梯度消失**：全错题在 GRPO 中梯度为零，EC-OPSD 仍然能提供 token 级别的密集监督信号，不浪费这些最有学习价值的样本

#### 4.2.3 损失函数

学生从自身 prompt 采样一条 on-policy rollout $\hat{y} \sim p_S(\cdot \mid x)$，在此轨迹上计算 JSD：

$$\mathcal{L}_{\text{EC-OPSD}} = \mathbb{E}_{x, y^*} \left[ \mathbb{E}_{\hat{y} \sim p_S(\cdot|x)} \left[ \frac{1}{|\hat{y}|} \sum_{n=1}^{|\hat{y}|} \text{JSD}_\beta\left(p_T(\cdot \mid x, s, \hat{y}_{<n}) \,\Big\|\, p_S(\cdot \mid x, \hat{y}_{<n})\right) \right] \right]$$

其中 $\text{JSD}_\beta(p_T \| p_S) = \beta \cdot D_{\text{KL}}(p_T \| m) + (1-\beta) \cdot D_{\text{KL}}(p_S \| m)$，$m = \beta p_T + (1-\beta) p_S$。

同时保留 per-token KL clipping（继承自 OPSD），防止风格 token（如 `wait`、`think`）主导梯度：

$$\text{JSD}_{\text{clipped}}(n) = \min\left(\text{JSD}_\beta(n),\ \delta\right), \quad \delta = 0.05$$

梯度只流经学生的 logits，教师分布作为固定的监督目标（`torch.no_grad()`）。

---

### 4.3 策略 B：On-Policy RL（部分对题，0 < pass@k < 1）

对于部分能答对的题目，模型已经具备了解题能力，只是不稳定。此时 RL 的奖励信号是有效的（正负样本都存在），直接使用 GRPO：

$$\mathcal{L}_{\text{GRPO}} = -\mathbb{E}_{\hat{y} \sim p_S} \left[ \sum_{n} \min\left(\rho_n \cdot A_n,\ \text{clip}(\rho_n, 1-\epsilon, 1+\epsilon) \cdot A_n\right) - \lambda \cdot D_{\text{KL}}(p_S \| p_{\text{ref}}) \right]$$

其中：
- $\rho_n = p_S(\hat{y}_n \mid x, \hat{y}_{<n}) / p_{\text{old}}(\hat{y}_n \mid x, \hat{y}_{<n})$ 为重要性采样比
- $A_n = R(\hat{y}) - b$，$b$ 为同一题目 $k$ 条 rollout 的平均奖励（group baseline）
- $R(\hat{y}) \in \{0, 1\}$ 为二元答案正确性奖励
- $\epsilon = 0.2$ 为 PPO clip 参数，$\lambda$ 为 KL 惩罚系数

**为什么这里不用 EC-OPSD？**

部分对题的模型已经能自发生成正确轨迹，RL 可以直接强化这些正确轨迹，不需要教师的额外引导。强行加入教师信号反而可能干扰模型已经找到的正确推理路径，且增加了经验总结生成的额外计算开销。

---

### 4.4 策略 C：全对题（pass@k = 1）的处理

全对题有两种处理方式：

**方案 C1（跳过，推荐初期实验）**：全对题不参与训练，节省计算资源，专注于有提升空间的题目。

**方案 C2（轻量标准 OPSD）**：对全对题使用标准 OPSD（教师上下文只包含参考答案，不加错误轨迹），用于维持模型在已掌握题目上的分布稳定性，防止遗忘。损失权重设置为 $0.1\times$ 以避免过度约束。

**推荐**：初期实验使用方案 C1，验证核心假设后再考虑 C2。

---

## 5. 关键技术细节

### 5.1 错误轨迹的选取与截断

不直接将所有错误 rollout 全部塞入上下文（太长），而是进行筛选和截断：

1. **错误模式聚类**：对 $k$ 条错误 rollout，按照最终错误答案分组。每组只保留推理步骤最长的一条（包含更多可分析信息）
2. **最多保留 2 条**：覆盖最多 2 种不同的错误模式，避免上下文过长
3. **截断策略**：每条错误轨迹截断至最多 512 tokens，优先保留推理的前半段（出错通常发生在推理早期的关键分叉点）

### 5.2 通过率的动态更新与课程调整

随着训练进行，模型能力提升，题目的通过率会变化：

- 每 $T=50$ 步重新采样评估一次通过率（使用 $k=4$ 条快速估计，节省计算）
- 题目的策略分配随之动态调整：全错题可能升级为部分对题，进而切换到 RL
- 引入**滞后机制**：连续 2 次评估结果一致才切换策略，避免因采样噪声导致频繁切换

这形成了一个**自适应课程学习（Adaptive Curriculum）** 的效果：随着模型能力提升，越来越多的题目从 EC-OPSD 切换到 GRPO，训练重心自然地从"密集引导"转向"自主探索"。

### 5.3 经验总结的质量过滤

经验总结 $s$ 的质量直接影响教师信号的有效性。加入以下简单的质量过滤规则：

- **长度过滤**：如果经验总结 $< 30$ tokens，认为模型没有真正理解错误，退化为标准 OPSD（直接给参考答案）
- **重叠度过滤**：计算经验总结与参考答案之间的 4-gram 重叠率（BLEU-4）。如果重叠率 $> 0.5$，说明模型在直接复述参考答案，退化为标准 OPSD
- **退化处理**：退化为标准 OPSD 时，教师上下文改为 `[问题 x] + [参考答案 y*] + [过渡提示]`，与原始 OPSD 的 `reason_first=False` 模式一致

### 5.4 超参数设置建议

| 超参数 | 推荐值 | 说明 |
|---|---|---|
| $k$（rollout 数） | 8 | 通过率估计的样本数 |
| $\beta$（JSD 权重） | 0.5 | 标准 JSD，平衡 mode-covering 和 mode-seeking |
| `jsd_token_clip` $\delta$ | 0.05 | 继承自 OPSD，防止风格 token 主导梯度 |
| TrSFT $\alpha$ | 0.2 | 信任域参数，控制 Forward KL 向 Reverse KL 的偏移程度 |
| 错误轨迹最大长度 | 512 tokens | 每条错误轨迹的截断长度 |
| 经验总结最大长度 | 1024 tokens | 控制经验总结的生成长度 |
| 通过率更新频率 $T$ | 50 steps | 动态课程调整频率 |
| 策略切换滞后次数 | 2 | 连续 2 次评估一致才切换策略 |
| 全对题损失权重 | 0.1 | 仅在使用方案 C2 时 |
| GRPO clip $\epsilon$ | 0.2 | PPO 重要性采样裁剪参数 |

---

## 6. 与现有方法的对比

| 维度 | SFT | GRPO | OPSD | TRAPO | **ECSD（本方案）** |
|---|---|---|---|---|---|
| 训练分布 | Off-policy | On-policy | On-policy | 混合 | On-policy |
| 监督粒度 | Token 级 | 序列级 | Token 级 | Token+序列 | Token 级 |
| 全错题处理 | ✅ 有信号 | ❌ 梯度消失 | ✅ 有信号 | ⚠️ 依赖前缀长度 | ✅ 有信号 |
| 教师风格偏差 | — | — | ⚠️ 存在 | — | ✅ 通过经验总结缓解 |
| 自适应难度分流 | ❌ | ❌ | ❌ | ✅（自适应前缀） | ✅（策略级分流） |
| 需要外部模型 | ❌ | ❌ | ❌ | ❌ | ❌ |
| 预热稳定性 | ⚠️ mode-covering | — | — | ✅ TrSFT | ✅ TrSFT |
| 计算效率 | 高 | 低（多 rollout） | 高 | 中 | 中（经验总结有额外开销） |

---

## 7. 创新点总结

**1. Error-Conditioned Teacher Context（核心创新）**
教师上下文包含学生的错误轨迹摘要，使教师信号天然具有"错误对比"属性。蒸馏信号集中在真正需要纠正的 token 位置，而不是均匀分布在整条轨迹上。

**2. Experience Summarization 替代直接答案注入**
通过让模型先生成经验总结，避免教师直接模仿参考答案的推理风格。教师被迫用自身的推理方式重新推导，保持了模型推理风格的一致性，减少了 train-test 分布偏差。

**3. Pass-Rate-Adaptive Strategy（三路分流）**
根据题目难度（通过率）动态分配训练策略：全错题用 EC-OPSD 提供密集引导，部分对题用 GRPO 强化已有正确路径，实现计算资源的最优分配。这解决了 GRPO 在全错题上梯度消失的根本问题。

**4. TrSFT Warm-up**
用信任域约束的 SFT 预热，避免标准 SFT 的 mode-covering 问题破坏后续 RL 的探索空间。预热数据只选取模型能部分理解的题目，进一步提升预热效率。

**5. Dynamic Curriculum via Pass-Rate Tracking**
通过定期重新评估通过率，实现训练过程中的自适应课程调整。随着模型能力提升，训练重心自然地从"密集引导（EC-OPSD）"转向"自主探索（GRPO）"，无需人工设计课程。

---

## 8. 实验设计建议

### 8.1 消融实验（建议按顺序逐步验证）

| 实验编号 | 配置 | 目的 |
|---|---|---|
| E0 | 标准 OPSD（baseline） | 基准线 |
| E1 | OPSD + 错误轨迹（无经验总结） | 验证错误轨迹本身的价值 |
| E2 | EC-OPSD（错误轨迹 + 经验总结） | 验证经验总结的额外价值 |
| E3 | EC-OPSD + GRPO 分流（无 TrSFT 预热） | 验证自适应分流策略 |
| E4 | TrSFT 预热 + EC-OPSD + GRPO 分流（完整 ECSD） | 完整框架 |
| E5 | 标准 SFT 预热 + EC-OPSD + GRPO 分流 | 对比 TrSFT vs 标准 SFT 预热 |

### 8.2 评估指标

- **主要指标**：AIME24/25、HMMT25 的 pass@1 和 pass@8（与 OPSD 论文保持一致）
- **效率指标**：达到目标性能所需的训练 token 数（与 GRPO 对比）
- **分析指标**：
  - 不同通过率区间（全错/部分对/全对）的题目，各策略的学习曲线
  - 经验总结质量退化率（退化为标准 OPSD 的比例）
  - 策略分布随训练步数的变化（EC-OPSD 题目比例随时间下降）

### 8.3 模型选择

建议从 **Qwen3-4B** 开始实验（OPSD 论文显示 4B 以上教师信号质量稳定，经验总结生成质量也更可靠），验证核心假设后再扩展到 1.7B 和 8B。

---

## 9. 潜在风险与应对

| 风险 | 描述 | 应对方案 |
|---|---|---|
| 经验总结质量不稳定 | 模型可能生成无意义或直接复述参考答案的总结 | §5.3 的质量过滤机制，退化为标准 OPSD |
| 教师上下文过长 | 错误轨迹 + 经验总结可能超出上下文窗口 | 错误轨迹截断至 512 tokens，经验总结限制 1024 tokens |
| 通过率估计计算开销 | 每道题需要 8 次 rollout | 初期可用固定分流（预先离线估计），后期引入动态更新 |
| 策略切换不稳定 | 题目在策略间频繁切换导致训练不稳定 | §5.2 的滞后机制（连续 2 次评估一致才切换） |
| 经验总结生成的额外延迟 | 每个全错题需要额外一次前向生成 | 可与学生 rollout 并行生成；或离线预生成经验总结缓存 |
| TrSFT $\alpha$ 敏感性 | 信任域参数对性能影响较大 | 建议在 {0.1, 0.2, 0.5} 上做 grid search |

---

## 10. 参考文献

- **OPSD**：Zhao et al., *Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models*, arXiv:2601.18734, 2026
- **TRAPO/TrSFT**：Su et al., *Trust-Region Adaptive Policy Optimization*, arXiv:2512.17636, 2024
- **GKD**：Agarwal et al., *GKD: Generalized Knowledge Distillation for Auto-regressive Sequence Models*, 2023
- **GRPO**：Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024
- **STaR**：Zelikman et al., *STaR: Bootstrapping Reasoning With Reasoning*, NeurIPS 2022
- **MiniLLM**：Gu et al., *MiniLLM: Knowledge Distillation of Large Language Models*, ICLR 2024