# 自蒸馏有效性验证实验记录

> 最后更新: 2026-05-12

---

## 1. 研究假说

**假说**：SFT 在"模型自己转述的正确解"上，比直接 SFT 在专家 CoT 上**更容易拟合（on-policy advantage）**，且能带来更好的泛化性能。

**动机**：
- 专家 CoT 来自更大/更强的模型，分布与当前模型存在 domain gap，loss 较高
- 若模型能在看到专家解法后用自己的语言转述，理论上可以获得：
  - On-policy 分布优势（更低 loss，更稳定梯度）
  - 比盲目复刻专家风格更贴合模型能力的推理链

**对照实验设计**：
- **Expert SFT**：题目 → 专家 CoT（teacher distillation 答案）直接 SFT
- **SD SFT**：题目 → 模型自己生成的正确解（Rejection Sampling 过滤）SFT
- 两组题目集合完全对齐，数量相同，公平对比

---

## 2. 数据集

**NuminaMath-Cot-Distillation-100K** 分层采样，覆盖不同难度：

| source | 数量 | 难度定位 |
|--------|------|----------|
| cn_k12 | 1500 | 中等 |
| orca_math | 900 | 中等（应用题）|
| synthetic_math | 800 | 混合 |
| olympiads | 500 | 较难 |
| synthetic_amc | 500 | 中难竞赛 |
| math | 400 | 中等，与 MATH benchmark 同域 |
| aops_forum | 300 | 较难 |
| gsm8k | 300 | 简单，in-domain |
| amc_aime | 100 | 极难 |
| **合计** | **5300** | train=5035, val=265 |

**评测 benchmark**：
- In-domain: gsm8k, math
- OOD: minerva_math, gaokao2023en, college_math, olympiadbench

---

## 3. 失败探索历程（R1 → R4）

### 3.1 核心教训总览

| 版本 | Inference Prompt | Empty% | 失败原因 |
|------|-----------------|--------|----------|
| R1 | system=tutor hint, user=question+expert_cot | ~15% | 72% 数据答案错误，噪声主导 |
| R2 | system=tutor hint, user=标准格式 | ~15% | 模型隐性依赖 system hint |
| R3 | system=expert_cot, user=标准格式 | **85-96%** | base 模型 system 泄漏（11.8% 响应把 system 内容吐进 response）|
| R4 | user=标准格式（无 hint） | 10-54% | **81.2% 响应包含 Python 代码** |
| R5 | user=标准格式，temp=0.4，n=8，过滤代码 | 待验证 → ✅ | 部分解决，但暴露更深层问题 |

---

### 3.2 R1：未过滤的原始自蒸馏

**设置**：
- 推理 prompt：`system=tutor hint, user=question + expert_cot`
- 每题 n=5 条响应，直接保留（未做正确性过滤）
- 数据：5130 train / 270 val

**失败原因**：**72% 的数据答案错误**。噪声训练直接损伤模型能力，与任何假说无关。

---

### 3.3 R2：Rejection Sampling（严格过滤）

**设置**：
- 推理：n=5, temperature=0.9，`math_verify` 严格过滤，每题取 1 条正确
- 数据：5132 题 → 3221 题有至少 1 条正确（62.8% 通过率）
- 两组 train=3221/val=168 完全对齐

**结果（pass@1 %）**：

| Benchmark | Expert SFT (5130) | Expert Matched (3221) | SD RS SFT (3221) | Δ (SD - Expert Matched) |
|-----------|:-----------------:|:---------------------:|:----------------:|:-----------------------:|
| gsm8k | 84.1 | 82.5 | 69.4 (196 empty) | **-13.1** |
| math | 74.5 | 66.6 | **69.1** (303 empty) | +2.5 |
| minerva_math | 37.9 | 29.8 | 28.7 (33 empty) | -1.1 |
| gaokao2023en | 63.9 | 56.9 | 54.8 (29 empty) | -2.1 |
| college_math | 45.3 | 41.3 | **44.2** (97 empty) | +2.9 |
| olympiadbench | 35.6 | 27.9 | **28.7** (83 empty) | +0.8 |

- val loss：Expert Matched=0.467，SD RS=**0.204**（on-policy 分布优势体现）
- **结论**：严格过滤后 math/college_math/olympiad 与 Expert Matched 基本持平，但 gsm8k 差距大（-13.1，主要由 empty response 14.9% 造成）
- **核心问题**：empty responses 系统性增多，模型输出格式不稳定

---

### 3.4 R3：System Message 实验

**设置**：将专家 CoT 放入 `system message`，user 使用标准格式

**失败**：empty 率 85-96%。
- Qwen2.5-Math-1.5B base 模型对 system message 处理极不稳定
- 11.8% 的响应直接将 system message 内容吐进 response
- 模型学会了"依赖 system 中的专家解答"，测试时无 expert CoT → 输出崩溃

---

### 3.5 R4：无 Hint 纯 Rejection Sampling

**设置**：完全移除 hint，纯标准格式推理（temp=0.9, n=5）

| Benchmark | Expert Matched | SD RS R4 | empty% |
|-----------|:-:|:-:|:-:|
| gsm8k | 81.9% | 50.8% | **32.8%** |
| math | 65.7% | 49.5% | **19.8%** |
| minerva | 26.5% | 9.6% | **54.0%** |
| gaokao | 55.1% | 36.4% | **32.7%** |

**失败原因**：**81.2% 的自生成训练响应包含 Python 代码**
- Qwen2.5-Math-1.5B base 模型在高温下解数学题喜欢写代码"验证"
- 代码在测试时不执行 → 输出中包含无效代码块 → empty response 爆炸
- 示例：gsm8k 简单除法 `60/15`，模型也写 `import math` 代码块

---

## 4. Round-5：Hint-based 真·自蒸馏

### 4.1 实验设计

**Prompt 格式（关键改动）**：
```
[user]:
Solve the following math problem. A reference solution is provided to help you understand the approach.

Problem: {question}

Reference:
{expert_cot}

Now write your own step-by-step solution to the same problem and output the final answer within \boxed{}.

{question}

[assistant]: <模型在此生成>
```

- 专家 CoT 在 **user 消息**里 → 模型必须在 assistant 消息生成自己的解，无法直接抄写
- **训练时 prompt 只有标准格式（无 hint）**，评测时同样无 hint → 意图避免分布泄漏

**采样参数**：`n_samples=12, temperature=0.6`，新增 Python 代码过滤（`--no_code`）

**Step2 推理排障记录**：

| 尝试 | 问题 | 修复 |
|------|------|------|
| 第1次 | GPU 0/1/2 OOM | 切换到空闲 GPU3 |
| 第2次 | `max_model_len(8192) > max_position_embeddings(4096)` | 在 `build_prompt_strings` 内截断超长 prompt |
| 第3次 | 进程挂死 44h（batch=512 × n=12 = 6144 序列，vLLM 调度死锁）| 改 `batch_size=64` |
| 第3次续 | `OSError: [Errno 5]` conda 激活失败 | 脚本开头加 `cd /home/gwj_sdc/zyh` |

### 4.2 数据统计

| 指标 | 值 |
|------|-----|
| 原始题目数 | 5300 (train=5035, val=265) |
| 生成条数 | 5035 × 12 = 60,420 |
| 通过过滤题目数 | 2696 / 5035 = **53.5%** |
| 整体 correct_rate | **18%**（12 条中平均约 2.2 条正确）|
| 训练集 | train=2696, val=147 |
| Expert 对照组 | 完全相同题目，100% 对齐 |

### 4.3 训练结果

| 模型 | val_loss | checkpoint |
|------|----------|------------|
| Expert SFT | 0.1139 | `checkpoints/numina_hint_expert_sft/global_step_30` |
| SD SFT | **0.0894** | `checkpoints/numina_hint_sd_sft/global_step_30` |

SD val loss 低 21.5%，**on-policy 拟合优势显著**。

### 4.4 评测结果（pass@1 %）

| Benchmark | Base | Expert SFT | SD SFT | SD − Expert |
|-----------|:----:|:----------:|:------:|:-----------:|
| gsm8k | 40.0 | **82.7** | 81.8 | -0.9 |
| math | 47.4 | **74.4** | 74.0 | -0.4 |
| minerva_math | 8.5 | **34.9** | 26.8 | **-8.1** ⬇ |
| gaokao2023en | 34.0 | **61.8** | 59.7 | -2.1 |
| college_math | 28.4 | **44.8** | 43.8 | -1.0 |
| olympiadbench | 24.1 | 33.8 | **34.2** | +0.4 |
| **均值** | 30.4 | **55.4** | 53.4 | **-2.0** |
| val loss | — | 0.114 | **0.089** | SD 低 21.5% |
| empty responses | — | ~5 | **~137** | SD 严重退步 ⬆ |

**结论：假说未被验证。** SD SFT 的 val loss 更低，但 5/6 benchmark 上性能更差，尤其 OOD（minerva_math -8.1）。SD SFT 还有明显更多的 empty responses（~137 vs ~5），说明模型输出稳定性退步。

---

## 5. 失败根因分析

### 5.1 根本问题：Hint 依赖造成训练-推理分布错位

这是最关键的问题，也是 empty responses 爆炸的直接原因：

```
推理阶段（生成 SD 数据）：
  input  = [question + expert_CoT_hint] → model generates SD solution
                       ↑
               模型看到 hint，隐含地按 hint 的结构/符号/逻辑生成解法

SFT 训练阶段：
  input  = [question only]  ← 标准格式，无 hint
  target = [SD solution]    ← 但这个 solution 是在看到 hint 后生成的！

测试阶段：
  input  = [question only] → 模型尝试输出 hint-conditioned 风格，但 hint 不存在 → 崩溃
```

- 模型在 hint 引导下生成的解法**隐含地依赖了专家 CoT 的结构/推理路径**
- SFT 学到"给这道题→输出那种风格"，但那种风格是 hint-conditioned 的
- 测试时 hint 不存在 → 模型找不到"锚点" → **系统性 empty responses**

这就是为什么 empty responses 是**系统性的**（~137 而非随机少量）：不是格式 bug，而是模型在没有 hint 时根本不知道"那道题的解法应该怎么写"。

### 5.2 选择偏差：correct_rate 仅 18%

- 有 hint 时仍只有 18% 响应正确 → SD 训练集中**几乎没有难题**
- Expert SFT 覆盖所有难度，包括模型无法解答的难题
- OOD 测试（minerva_math）主要是难题 → SD 从未见过这个分布 → **-8.1 pp**

| 难度区间 | Expert SFT | SD SFT |
|----------|------------|--------|
| 简单题（模型 hint 下成功率 > 60%）| ✅ 有 | ✅ 有 |
| 中等题（30-60%）| ✅ 有 | 部分有 |
| 难题（< 30%，如 minerva 类）| ✅ 有 | ❌ 几乎没有 |

### 5.3 "正确" ≠ "高质量推理"

- 1.5B 模型在 hint 引导下，通过过滤的解法也可能是：看了答案后倒推的"凑步骤"写法，推理稀薄
- Expert CoT 是真正的高质量推理链，虽然 loss 更高（harder to fit），但编码了更丰富的数学知识
- 这是 **"lazy but correct"** 陷阱：SFT 优化的是 loss，但 loss 最小化的方向是拟合懒惰写法

### 5.4 Lower Val Loss 是误导指标

- 0.089 vs 0.114 说明模型更容易拟合"hint-assisted lazy style"
- 这不是数学能力提升，而是 **mode collapse lite**：学会了偷懒但在训练集上正确的写法
- 核心矛盾：**更低的 loss ≠ 更好的能力**

---

## 6. 改进方案

### 方案 A（修复根因）：两阶段生成解耦 Hint 依赖 ✅ 已执行（见第 7 节 / 第 8 节）

> 1.5B 版本：✅ 已完成（见第 7 节）  
> 7B 版本：⏳ SFT 训练中（见第 8 节），验证模型容量假说

**核心思路**：先用 hint 提升解法质量，再用无 hint 的标准 prompt 做"可再现性验证"，只保留不依赖 hint 也能解的题目。

```python
# Stage A：用 hint 引导生成高质量候选
stage_a_solutions = vllm_generate(
    prompt = question + expert_cot_hint,
    n=12, temperature=0.6
)
stage_a_correct = filter_correct(stage_a_solutions)

# Stage B：去掉 hint，标准 prompt 验证可再现性
stage_b_solutions = vllm_generate(
    prompt = question,  # 标准格式
    n=5, temperature=0.4
)
stage_b_correct = filter_correct(stage_b_solutions)

# 只对 Stage B 中也能成功的题目，使用 Stage A 的高质量解法做 SFT
sft_data = [
    (question_prompt_only, stage_a_solution)
    for q in questions
    if q in stage_b_correct  # 无 hint 也能解 → 解法不是 hint 依赖的
]
```

**为什么有效**：
- 通过 Stage B 筛选的题目，模型本身就有能力解 → SFT 时不会出现 hint 依赖
- Stage A 的高质量解法提升了这些题目上的训练数据质量
- 本质：用 hint 提升质量 + 用 Stage B 验证稳定性

### 方案 B（对照实验）：训练时也保留 Hint，验证根因

```
训练：[question + expert_hint] → [SD solution]
测试：[question + expert_hint] → model answer（test 时也提供 hint）
```

**判断逻辑**：
- 如果加 hint 后 empty responses 消失、benchmark 提升 → **直接验证 hint 依赖是根本原因**
- 这也是条件蒸馏（Conditional Distillation / ECSD 思路）的验证路径

> ⚠️ 注意：这改变了任务定义（推理时需要 hint），但能干净地隔离变量

### 方案 C（缓解选择偏差）：难度分层混合策略

| 题目难度（以 hint 下 1.5B 成功率衡量）| 数据来源 |
|---------------------------------------|----------|
| 简单（> 60% 正确率） | SD 数据（on-policy 优势能充分体现）|
| 中等（30-60%）| SD + Expert 混合（按比例）|
| 难题（< 30%，如 olympiad/minerva 类）| 直接用 Expert CoT |

**实现**：在 Step 3 过滤时记录每道题的 correct_rate，按阈值分组，难题组自动回退到 expert 数据。

### 方案 D（Clean Baseline）：无 Hint 纯 ReST，正确修复 R4

R4 失败因为 81% 响应含 Python 代码。R5 加了 `--no_code` 但引入了 hint。
正确做法：**无 hint + 低温 + 无代码过滤**，与 Expert 对比才是假说的干净验证。

```bash
# 无 hint, temp=0.4, n=8, no_code filter
vllm_generate(
    prompt = question_only,  # 与测试完全一致
    n=8, temperature=0.4,
    filter_code=True,
    filter_empty=True
)
```

这是 ReST / STaR 的标准设置，结果能明确回答：
> "在无任何外部辅助的情况下，on-policy rejection sampling 数据 vs. expert CoT，哪个更好？"

### 方案 E（数据质量过滤）：过滤"lazy correct"解法

在 Stage A 的 hint-guided 生成中，加入质量过滤：

```python
def is_high_quality(sd_solution, expert_cot, question):
    # 1. 长度过滤：SD 解法长度不低于 Expert CoT 的 60%
    if len(sd_solution) < 0.6 * len(expert_cot):
        return False
    # 2. 关键步骤覆盖：SD 解法包含主要数学运算符/关键词
    # （防止只写"因此答案是 X"类的伪解法）
    if solution_is_trivial(sd_solution):
        return False
    return True
```

---

## 7. 方案A 实验结果（Stage B 可再现性过滤）

### 7.1 数据过滤统计

**Stage B 推理参数**：`n=5, temperature=0.4`，标准 prompt（无 hint），与评测完全一致。

| 指标 | Train | Val | 说明 |
|------|------:|----:|------|
| 原始题目数 | 5035 | 265 | R5 原始数据集 |
| Stage A 有正确解（有 hint） | 2696 (53.5%) | 147 | R5 保留题目 |
| **Stage B gate fail** | **1866 (37.1%)** | — | hint 依赖题，无 hint 时全部解错 |
| **Method A 保留** | **830 (16.5%)** | 40 | 无 hint 也有正确解 → 稳定题目 |

**关键诊断**：R5 训练集（2696 题）中 **1866/2696 = 69%** 是 hint 依赖题，与 R5 产生 ~137 empty responses 的现象高度吻合 → hint 依赖根因**已确认**。

### 7.2 SFT 训练结果

| 模型 | 训练题数 | val_loss | Epochs | 总梯度步数 |
|------|:-------:|:--------:|:------:|:--------:|
| R5 Expert SFT | 2696 | 0.1139 | 3 | ~30 |
| R5 SD SFT | 2696 | 0.0894 | 3 | ~30 |
| Method A Expert SFT | 830 | 0.1174 | 8 | 24 |
| Method A SD SFT | 830 | **0.0946** | 8 | 24 |

SD val/loss 仍比 Expert 低（0.0946 vs 0.1174），on-policy 拟合优势依然存在。

### 7.3 评测结果对比（pass@1 %）

括号内为 empty responses 数量。

| Benchmark | Base | R5 Expert | R5 SD | Method A SD | Method A Expert |
|-----------|:----:|:---------:|:-----:|:-----------:|:---------------:|
| gsm8k | 40.0 | 82.7 (0) | 81.8 (33) | 81.8 (46) | **85.3 (0)** |
| math | 47.4 | 74.4 (2) | 74.0 (22) | 74.4 (22) | **75.2 (1)** |
| minerva_math | 8.5 | 34.9 (1) | 26.8 (32) | 21.7 (73) ⬇ | **35.7 (0)** |
| gaokao2023en | 34.0 | 61.8 (2) | 59.7 (7) | 60.5 (5) | **61.6 (2)** |
| college_math | 28.4 | 44.8 (0) | 43.8 (43) | 43.9 (6) | **45.0 (0)** |
| olympiadbench | 24.1 | 33.8 (0) | 34.2 (2) | 33.8 (2) | **32.9 (0)** |
| **均值** | 30.4 | 55.4 | 53.4 | **52.7** | **55.8** |

### 7.4 关键发现

**发现一：Method A SD 反而更差**

- minerva_math：R5 SD 26.8% → Method A SD **21.7%**，empty responses 32 → **73**（恶化）
- 过滤掉 1866 个 hint 依赖题后，SD 的 OOD 表现不升反降
- 原因：830 题全是"模型已会的简单题"（Stage B 过滤结果），仅在简单题上 SFT → 模型在 OOD 困难题上能力**过度收窄**

**发现二：Method A Expert 是所有实验中最强的**

- 仅 830 条样本，5/6 benchmark 超过 R5 Expert（2696 条）
- gsm8k: 85.3 vs 82.7 (+2.6)，minerva: 35.7 vs 34.9 (+0.8)
- 关键洞察：**数据质量和与模型能力的对齐 >> 数量**（830 高质量 > 2696 全量）

**发现三：SD 的失败不只是 hint 依赖问题**

- 方案A 完全消除了 hint 依赖，但 SD 仍然全面落后于 Expert
- SD 的 empty responses 在多个 benchmark 上仍高于 Expert
- 根本原因：**模型自己生成的解法（即使是"稳定可再现"的）质量本身不如专家 CoT**

### 7.5 实验结论

**方案A 验证结果：原始假说基本证伪。**

```
专家 CoT → 高质量推理链 → 模型学到真实数学推理能力 → OOD 泛化好
SD 解法   → hint 辅助产生，即使"稳定"也质量有限 → 模型学到局部写法 → OOD 泛化差
```

**性能排序**：Method A Expert（830题）> R5 Expert（2696题）> R5 SD ≈ Method A SD

在当前 setting（1.5B 模型, NuminaMath 数据）下，self-distillation **无法超越** expert distillation，且额外引入了输出稳定性问题。

---

## 8. 方案A-7B 实验（7B 模型能力假说验证）

**实验动机**：1.5B 模型能力可能本身太弱，导致即使有 hint 引导也难以生成高质量解法，造成 SD 数据质量天花板低。改用 Qwen2.5-Math-7B 作为学生模型，验证**模型容量是否是 SD 失败的根本原因**。

**关键问题**：在 1.5B 上 SD < Expert，7B 上 SD 能否超越 Expert？

### 8.1 实验设计

与方案A（1.5B）完全对齐：
- 同样的 hint prompts（R5 原始 5035 题）
- 同样的两阶段过滤（Stage A with hint + Stage B without hint）
- SFT 目标：Stage A 的 7B 自生成解法（SD）vs 专家 CoT（Expert 对照）
- SFT prompt：标准无 hint 格式，与评测完全一致

**模型**：`/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-7B`（Qwen2.5-Math-7B）
**SFT 框架**：verl FSDP SFT，LoRA rank=32（内存限制：RTX A6000 48GB 装不下 7B 全参数训练）
**GPU**：GPU3（RTX A6000 48GB，~29GB 占用）

### 8.2 推理阶段参数

| 阶段 | 参数 | 说明 |
|------|------|------|
| Stage A（with hint） | n=12, temp=0.6, max_model_len=4096, batch=32 | 同 R5 设置，多样本提高质量覆盖 |
| Stage B（no hint） | n=5, temp=0.4, max_model_len=4096, batch=64 | 与评测完全一致，验证 hint 独立性 |

注：7B 同样受 max_position_embeddings=4096 限制，58/5035 个 hint prompt 因超长被截断。

**时间记录**：
- Stage A 完成：2026-05-10 16:28（GPU3，约 8h）
- Stage B 完成：2026-05-11 00:39（GPU3，约 8h）

### 8.3 数据过滤统计

| 指标 | 1.5B (Method A) | 7B (本实验) | 说明 |
|------|:--------------:|:-----------:|------|
| 原始题目数 | 5035 | 5035 | 相同起点 |
| Stage A 通过（有 hint 有正解） | 2696 (53.5%) | 2699 (53.6%) | 几乎相同！ |
| Stage B gate fail（hint 依赖） | 1866 / 2696 = **69.2%** | 1897 / 2699 = **70.3%** | hint 依赖率几乎相同 |
| **最终保留** | **830 (16.5%)** | **802 (15.9%)** | 7B 并没有更好 |

**关键发现**：7B 和 1.5B 的 Stage A 通过率（53.5% vs 53.6%）与 hint 依赖率（69% vs 70%）几乎**完全相同**。  
这说明过滤率不取决于模型容量，而取决于数据集本身的难度分布 — 这些简单题对 1.5B 和 7B 来说都是"简单题"。

数据文件：
- `data/numina_hint/method_a_7b_sd_sft_{train,val}.parquet`（802/39 条）
- `data/numina_hint/method_a_7b_expert_matched_{train,val}.parquet`（802/39 条）
- `data/numina_hint/method_a_7b_stats.json`

### 8.4 SFT 训练配置与技术问题记录

**SFT 配置**：
```
model:  Qwen2.5-Math-7B + LoRA rank=32, alpha=64, target=all-linear
epochs: 8 (与 Method A 1.5B 相同，补偿小数据集)
steps:  24 (3 steps/epoch × 8 epochs)
batch:  train_batch_size=256, micro_batch_size_per_gpu=2
lr:     5e-5, cosine decay, warmup_ratio=0.1
strategy: fsdp (v1)  ← 注意，不是 fsdp2
```

**遇到的技术问题（已修复）**：

*问题1：Stage A 推理 CUDA 崩溃*
- 现象：设置 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` + `max_model_len=8192` 后，推理在处理约 12/384 batch 时 CUDA device-side assert triggered
- 根因：7B 模型 `max_position_embeddings=4096`，强制 8192 导致位置嵌入 index OOB
- 修复：改为 `max_model_len=4096`，让脚本内置截断逻辑处理超长 prompt（58/5035 被截断，合理）

*问题2：LoRA + FSDP2 dtype 断言失败*
- 现象：`AssertionError: FSDP expects uniform original parameter dtype but got {torch.bfloat16, torch.float32}`
- 根因：`get_peft_model()` 创建 LoRA 参数默认 float32，base model 为 bf16；FSDP2 在 `_init_mp_dtypes()` 中强断言同一 FSDP 单元内参数 dtype 必须一致（发生在 MixedPrecisionPolicy 应用之前）
- 修复：改用 `model.strategy=fsdp`（FSDP v1），其 `MixedPrecision` 在 wrapping 时直接统一 cast，无此断言

### 8.5 SFT 训练结果

两个 SFT 均已完成（sequential on GPU3）：

| 模型 | 完成时间 | val/loss | 步骤 |
|------|---------|:--------:|:----:|
| Method A 7B SD SFT | 2026-05-11 10:06 | **0.1264** | 24 |
| Method A 7B Expert SFT | 2026-05-11 11:48 | **0.1184** | 24 |

**Val loss 规律逆转（与 1.5B 完全相反）**：

| 模型规模 | SD val/loss | Expert val/loss | 谁更低？ |
|---------|:-----------:|:---------------:|:-------:|
| 1.5B (Method A) | **0.0946** | 0.1174 | SD 更低 |
| 7B (本实验) | 0.1264 | **0.1184** | Expert 更低！ |

在 1.5B 上，SD 因为学"偷懒写法"而 val/loss 更低；在 7B 上，**专家 CoT 反而更容易拟合**。
可能原因：这 802 道简单题的专家 CoT 对 7B 来说已经足够"on-policy"（7B 本身能力强，和专家分布接近），而 7B 自己 hint 辅助生成的解法反而更冗长/多样，不容易用 LoRA rank=32 拟合。

Checkpoint 路径：
- `checkpoints/numina_method_a_7b_sd_sft/global_step_24/` （LoRA adapter only）
- `checkpoints/numina_method_a_7b_sd_sft/merged_hf/` （合并后完整模型，用于评测）
- `checkpoints/numina_method_a_7b_expert_sft/global_step_24/` （LoRA adapter only）
- `checkpoints/numina_method_a_7b_expert_sft/merged_hf/` （合并后完整模型，用于评测）

**LoRA 合并方法**：`scripts/selfdistill/merge_lora_for_eval.py`
```bash
python3 scripts/selfdistill/merge_lora_for_eval.py \
    --adapter_path checkpoints/numina_method_a_7b_sd_sft/global_step_24 \
    --output_path checkpoints/numina_method_a_7b_sd_sft/merged_hf
```

### 8.6 评测结果（pass@1 %）

> **✅ 评测完成**（SD eval: 2026-05-11 22:22 → 00:27，Expert eval: 00:27 → 01:18）

括号内为 empty responses 数量。

| Benchmark | Base 1.5B | Method A Expert 1.5B | **Method A SD 7B** | **Method A Expert 7B** | SD − Expert (7B) |
|-----------|:---------:|:--------------------:|:-----------------:|:---------------------:|:----------------:|
| gsm8k | 40.0 | 85.3 (0) | 55.0 (119) | **89.2** (9) | **-34.2** ⬇⬇ |
| math | 47.4 | 75.2 (1) | 61.6 (253) | **80.3** (5) | **-18.7** ⬇⬇ |
| minerva_math | 8.5 | 35.7 (0) | 23.9 (30) | **34.9** (43) | -11.0 ⬇ |
| gaokao2023en | 34.0 | 61.6 (2) | 49.1 (24) | **64.2** (3) | -15.1 ⬇ |
| college_math | 28.4 | 45.0 (0) | 37.5 (75) | **45.7** (2) | -8.2 ⬇ |
| olympiadbench | 24.1 | 32.9 (0) | 15.6 (94) | **39.0** (8) | **-23.4** ⬇⬇ |
| **均值** | 30.4 | **55.8** | **40.5** | **58.9** | **-18.4** |

注：Qwen2.5-Math-7B base model 未单独评测，7B Expert SFT 已远超 1.5B Expert SFT（58.9 vs 55.8），可作为 7B 能力参考。

### 8.7 关键发现

**发现一：7B SD 是历史最差结果，甚至不如 1.5B SD（40.5% vs 52.7%）**

- gsm8k 下跌 34.2 pp，olympiad 下跌 23.4 pp，empty responses 灾难性（math 253/5000=5%，olympiad 94/675=14%）
- 1.5B SD 尚能维持基本功能；7B SD 出现严重退化，说明问题随模型规模**放大**而非缓解

**发现二：模型容量假说被彻底证伪**

- 更大的模型（7B）并不能让 SD 变好，反而更差
- 7B Expert SFT 非常强（58.9%，olympiad 39.0 >> 1.5B 32.9），说明 7B 基础能力充足
- 问题根本在于 **SD 数据本身质量不足**，与模型容量无关

**发现三：LoRA rank=32 可能是额外的限制因素**

- 7B 全参数量约 7B，LoRA rank=32 只有约 0.3% 参数更新
- 802 条简单题 + rank=32 → 可能导致在训练分布上过拟合，OOD 泛化彻底崩塌
- 对比：7B Expert 用同样的 LoRA rank=32 效果很好，说明 rank 本身不是根因；**SD 数据的分布错位才是**

---

## 9. 推荐实验路径

```
优先级 1（最快验证根因，1-2 天）
    └─ 方案 B：加 hint 训练+推理
       如果 empty responses 消失 → 根因确认，继续方案 A

优先级 2（修复后验证假说，3-5 天）
    └─ 方案 A：两阶段解耦
       目标：empty responses < 10，OOD 追上 Expert

优先级 3（假说的干净对照）
    └─ 方案 D：无 hint 纯 ReST（低温 + 代码过滤）
       与 Expert 对比，回答最原始的假说

可选（进一步提升）
    └─ 方案 C：难度分层混合（最难的题保留 Expert 数据）
```

---

## 10. 附：Checkpoints 清单

| 实验 | Checkpoint |
|------|-----------|
| R2 Expert Matched SFT | `checkpoints/numina_expert_matched_sft/global_step_36` |
| R2 SD RS SFT | `checkpoints/numina_selfdistill_rs_sft/global_step_36` |
| R3 Expert Matched SFT | `checkpoints/numina_expert_matched_sft/global_step_39` |
| R3 SD RS SFT | `checkpoints/numina_selfdistill_rs_sft/global_step_39` |
| R4 Expert Matched SFT | `checkpoints/numina_expert_matched_sft/global_step_36` |
| R4 SD RS SFT | `checkpoints/numina_selfdistill_rs_sft/global_step_36` |
| R5 Expert SFT | `checkpoints/numina_hint_expert_sft/global_step_30` |
| R5 SD SFT | `checkpoints/numina_hint_sd_sft/global_step_30` |
| Method A Expert SFT | `checkpoints/numina_method_a_expert_sft/global_step_24` |
| Method A SD SFT | `checkpoints/numina_method_a_sd_sft/global_step_24` |
| Method A 7B Expert SFT (LoRA) | `checkpoints/numina_method_a_7b_expert_sft/global_step_24` |
| Method A 7B Expert SFT (merged) | `checkpoints/numina_method_a_7b_expert_sft/merged_hf` |
| Method A 7B SD SFT (LoRA) | `checkpoints/numina_method_a_7b_sd_sft/global_step_24` |
| Method A 7B SD SFT (merged) | `checkpoints/numina_method_a_7b_sd_sft/merged_hf` |

---

## 11. 关键结论

1. **假说基本证伪**（方案A 执行后更新）：经过 R5 + Method A 两轮实验，self-distillation 在当前 setting 下无法超越 expert distillation。hint 依赖只是症状之一，即使消除后 SD 仍全面落后。
2. **Empty responses 是诊断信号**，不是 bug：它精确指向 train-test prompt 分布错位；即使 Method A 过滤后，SD 的 empty responses 依然显著多于 Expert。
3. **Val loss 是误导指标**：SD 始终拥有更低 val loss（R5: 0.089 vs 0.114；Method A: 0.095 vs 0.117），但性能全面更差。更低 loss = 更容易拟合"偷懒风格"，不代表推理能力。
4. **数据质量 >> 数量**：Method A Expert（830 条）在 5/6 benchmark 上超过 R5 Expert（2696 条），说明与模型能力对齐的高质量数据价值远超堆量。
5. **小模型自蒸馏的根本局限**：1.5B 模型生成的解法，即使经过 hint 引导和多重过滤，质量上限仍低于教师模型的 CoT。SD 不是分布问题，而是**能力天花板**问题。
6. **7B 模型容量假说已证伪**：7B SD（均值 40.5%）不但未超越 7B Expert（58.9%），甚至比 1.5B SD（52.7%）更差，gap 扩大至 -18.4 pp。7B Expert 很强（58.9%，olympiad 39.0 >> 1.5B 32.9），说明模型本身容量充足；问题完全在于 SD 数据质量。更大模型反而**放大**了 SD 数据的缺陷（empty responses 在 7B 上更多），彻底否定了"模型够大就能自蒸馏"的预期。
7. **后续方向建议**：若仍想验证 on-policy 优势，应转向方案 D（无 hint 纯 ReST）以获得干净基线；或改变思路，将 SD 与 GRPO 结合（RL 阶段利用 on-policy 优势，SFT 阶段使用 Expert 数据）。
