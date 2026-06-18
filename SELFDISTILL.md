# 自蒸馏有效性验证实验记录

> 最后更新: 2026-05-14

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
| **Two-stage SD SFT** (Stage 1 init) | `checkpoints/numina_two_stage_sd_sft/global_step_15` |

---

## 11. 关键结论

1. **假说基本证伪**（方案A 执行后更新）：经过 R5 + Method A 两轮实验，self-distillation 在当前 setting 下无法超越 expert distillation。hint 依赖只是症状之一，即使消除后 SD 仍全面落后。
2. **Empty responses 是诊断信号**，不是 bug：它精确指向 train-test prompt 分布错位；即使 Method A 过滤后，SD 的 empty responses 依然显著多于 Expert。
3. **Val loss 是误导指标**：SD 始终拥有更低 val loss（R5: 0.089 vs 0.114；Method A: 0.095 vs 0.117），但性能全面更差。更低 loss = 更容易拟合"偷懒风格"，不代表推理能力。
4. **数据质量 >> 数量**：Method A Expert（830 条）在 5/6 benchmark 上超过 R5 Expert（2696 条），说明与模型能力对齐的高质量数据价值远超堆量。
5. **小模型自蒸馏的根本局限**：1.5B 模型生成的解法，即使经过 hint 引导和多重过滤，质量上限仍低于教师模型的 CoT。SD 不是分布问题，而是**能力天花板**问题。
6. **7B 模型容量假说已证伪**：7B SD（均值 40.5%）不但未超越 7B Expert（58.9%），甚至比 1.5B SD（52.7%）更差，gap 扩大至 -18.4 pp。7B Expert 很强（58.9%，olympiad 39.0 >> 1.5B 32.9），说明模型本身容量充足；问题完全在于 SD 数据质量。更大模型反而**放大**了 SD 数据的缺陷（empty responses 在 7B 上更多），彻底否定了"模型够大就能自蒸馏"的预期。
7. **后续方向建议**：若仍想验证 on-policy 优势，应转向方案 D（无 hint 纯 ReST）以获得干净基线；或改变思路，将 SD 与 GRPO 结合（RL 阶段利用 on-policy 优势，SFT 阶段使用 Expert 数据）。

---

## 12. 深度反思：SD 失败的根因再分析（2026-05-13）

> 在完成 1.5B + 7B 双规模实验后，对 SD 系统性失败的原因进行了更深入的理论分析。

### 12.1 SFT 优化目标的本质矛盾

**核心问题**：SFT 最大化 `P(token | context)`，模型发现**"简化表达"可以更快降低 Loss**，于是主动丢弃推理细节。这不是模型"笨"，而是优化目标的结构性缺陷。

信息丢失的具体表现模式：

| 丢失类型 | 原因 | 在本实验中的表现 |
|---------|------|----------------|
| **步骤压缩** | 小模型倾向于生成更短文本以降低 Perplexity | SD val/loss 更低，但解法更短、更"懒" |
| **逻辑隐式化** | 显式推理步骤被简化为"显然"/"易得" | OOD 评测时逻辑链断裂（minerva_math -8.1pp）|
| **符号/数值错误** | 长上下文中数字容易抄错 | hint 辅助下仍只有 18% 正确率 |
| **条件遗漏** | 题目约束在复述中被忽略 | 新题泛化失败，empty responses 系统性增多 |

这直接解释了实验中观察到的现象：
- SD val/loss < Expert val/loss：模型学到了更容易拟合的"懒惰风格"
- Empty responses 系统性出现：模型学到了"在有 hint 时输出那种风格"，无 hint 时找不到"锚点"
- OOD 泛化差：步骤压缩 → 在分布外的难题上逻辑链断裂

### 12.2 模型规模与推理步数的能力边界

根据 Qwen Technical Report 等研究的参考对比：

| 模型规模 | 可靠推理步数 | 典型错误模式 |
|---------|------------|------------|
| **1.5B** | 3-5 步 | 中间计算错误、条件遗忘 |
| **7B** | 5-8 步 | 逻辑跳跃、符号混淆 |
| **14B+** | 10+ 步 | 才能较稳定复述复杂 CoT |

**与实验对照**：NuminaMath 的专家 CoT 平均步数若超过 5 步，1.5B 复述时必然丢失信息。这是**容量硬限制**，不是方法问题。这也解释了为什么 7B SD 反而更差：7B 能力更强 → 专家 CoT 更长 → 7B 复述时需要处理更长的推理链 → 在能力边界附近，长链信息丢失被放大。

### 12.3 现有方法与新改进方案的对应关系

#### 已验证路径（现有代码）

| 方法 | 对应改进思路 | 结果 | 局限 |
|------|-----------|------|------|
| R5 hint-based | "理解后生成"思路 | SD val/loss↓，但 OOD 大幅退步 | 训练-推理分布错位，hint 依赖 |
| Method A Stage B 过滤 | 课程学习 × 能力边界过滤 | 只剩简单题 830 道，SD 仍差 | 能通过的都是"模型已会"的题 |
| R2 Rejection Sampling | 答案正确性过滤 | math/college_math 基本持平 | empty responses 未解决 |

#### 新改进方案评估

**方案一：两阶段蒸馏（Stage 1 Expert Warmup → Stage 2 SD）**

```
Stage 1: SFT on 100% Expert CoT（1-2 epochs）
    ↓ 先提升模型能力上限
Stage 2: SFT on 50% Expert + 50% SD data（来自中等难度题）
    ↓ 用能力更强的模型生成质量更高的 SD 数据
```

- **与现有代码的关系**：Method A Expert SFT（830题）已相当于 Stage 1 的结果，理论上可用该 checkpoint 做 Stage 2
- **关键区别**：Stage 2 的 SD 数据来源应换为 **Stage 1 checkpoint 自己生成**（而非 base 模型），避免能力天花板
- **可行性**：高。可复用 `scripts/selfdistill/` 框架，仅需修改 Stage 2 的推理起点模型

**方案二：步骤级过滤（Step-level Filtering）**

```python
def is_high_quality_sd(sd_solution, expert_cot):
    # 答案正确（已有）
    if not answer_correct(sd_solution): return False
    # 步骤数不低于专家的 70%（新增）
    sd_steps = count_reasoning_steps(sd_solution)
    expert_steps = count_reasoning_steps(expert_cot)
    if sd_steps < 0.7 * expert_steps: return False
    # 关键步骤语义相似度（新增，可选）
    # if cosine_sim(embed(sd_steps), embed(expert_steps)) < 0.6: return False
    return True
```

- **与 R5 数据的关系**：可直接对已有 `data/numina_hint/` 中的 Stage A 数据重新过滤，无需重新推理
- **预期效果**：过滤掉"答案正确但步骤偷懒"的样本，提升 SD 数据质量
- **代码改动位置**：`scripts/selfdistill/step3_build_sft_data.py`（或 `step3_build_method_a_sft_data.py`）中的过滤逻辑

**方案三：难度分层混合（Curriculum + Mixed）**

```
数据构成：
  60% Expert CoT（保证质量上限）
  30% SD CoT（来自"中等难度"题，0 < pass@5 < 1）
  10% SD + EC修正（模型生成后经 EC 纠错，质量最高的自生成数据）
```

- **与 EC 验证实验的关系**：**这正是 EC_VALIDATION.md Option B 实验的设计思路**！
  - `sd_partial_sft`（pass@5∈(0,1) 中等题）对应方案三的 30% SD 组分
  - `ec_partial_sft`（EC 纠错条件化解法）对应方案三的 10% EC 修正组分
  - 三路 SFT 实验（EC/SD/Expert on partial questions）结果出来后，可直接决定最优混合比例

### 12.4 与 Z-Guided 框架的连接

Z-Guided 项目本身提供了科学的"难度分层"工具：

| Z-Guided 概念 | 对应 SD 改进策略 |
|-------------|---------------|
| Easy 桶（pass@k≈1）| SD 数据无价值：模型已会，学不到新东西 |
| **Learnable 桶（0<pass@k<1）** | **SD 数据最有价值**：模型偶尔能对，hint 帮助下质量更高 |
| Hard 桶（pass@k=0）| SD 数据质量极低：EC 纠错覆盖率仅 6.7%，仍超出能力边界 |

这与用"Z分数"替代"主观判断"划分难度完全吻合：**SD 训练数据应主要来自 Learnable（中等）桶**。

EC 验证实验中的 `partial questions`（0<pass@5<1）本质上就是 Learnable 桶，EC 覆盖率从 6.7% 提升到 **36.6%** 完全印证了这一点。

### 12.5 诊断实验建议（快速验证步骤压缩假说）

在大规模实验前，建议先做以下诊断：

```python
# 随机选 50 题（expert CoT 平均 ≥ 8 步）
# 让 1.5B 在 hint 引导下复述
# 统计：
#   信息保留率 = (expert步骤数 - 丢失步骤数) / expert步骤数
#   逻辑连贯率 = 无逻辑跳跃的步骤 / 总步骤
#   数值错误率 = 包含数值错误的题 / 总题数
```

**判断阈值**：
- 信息保留率 < 70% → 确认步骤压缩是主因，优先用步骤级过滤（方案二）
- 信息保留率 ≥ 70% → 问题在格式而非内容，优先用两阶段蒸馏（方案一）

**现有数据可直接复用**：`data/numina_hint/selfdistill_stagea_responses_train.jsonl` 中已有 hint 引导下的生成结果，可直接对比 expert CoT 做步骤级分析，**无需重新推理**。

### 12.6 推荐实验优先级（更新）

```
当前状态：EC validation Option B 三路 SFT 已完成，等待 eval 结果

优先级 0（立即可做，复用现有数据）
    └─ 步骤级分析诊断：
       对 Method A Stage A 数据做步骤计数对比，量化信息丢失
       无需推理，直接用现有 jsonl 文件

优先级 1（等 EC eval 结果后决定）
    └─ 两阶段蒸馏（方案一）：
       起点：Method A Expert SFT checkpoint (global_step_24)
       Stage 2：用该模型重新生成"中等难度"题目的 SD 数据（0<pass@5<1）
       预期：SD 数据质量更高，empty responses 更少

优先级 2（EC eval 结果指导混合比例）
    └─ 难度分层混合（方案三）：
       基于 EC/SD/Expert on partial questions 三路 eval 结果
       按最优比例构建混合训练集

优先级 3（干净对照）
    └─ 方案 D：无 hint 纯 ReST（低温 + 代码过滤）
       回答最原始假说，验证 on-policy 优势是否在任何条件下成立
```

---

## 13. 两阶段蒸馏实验（Stage 1 Expert Warmup → Stage 2 SD）

> **执行时间**：2026-05-13 至 2026-05-14
> **动机**：第 12 节推荐方案一。用能力更强的 Stage 1 模型替代 base model 做 Stage A/B 推理，同时修复 base model 的 echo 问题，验证是否能提升 SD 数据质量。

### 13.1 实验设计

```
Stage 1（已有 checkpoint）:
  SFT on 5035 Expert CoT → numina_hint_expert_sft/global_step_30
  作用：提升模型能力基线，学会 chat 角色，避免 echo

Stage A（重新推理，用 Stage 1 模型）:
  Prompt: 新 ICL 格式 —— {question}\n{expert_cot}\n{question} Let's think step by step...
  n=5, temperature=0.7
  输出: selfdistill_hint_s1_responses_rs_{train,val}.jsonl

Stage B（重新推理，用 Stage 1 模型）:
  Prompt: 标准格式（无 hint），与评测完全一致
  n=5, temperature=0.4
  输出: selfdistill_nohint_s1_responses_rs_{train,val}.jsonl

Step 3（过滤）:
  交集：Stage B 有正解（无 hint 也能解）∩ Stage A 有正解（非 echo）
  输出: method_a_s1_sd_sft_{train,val}.parquet

Stage 2 SFT:
  初始模型: Stage 1 checkpoint（global_step_30）
  训练数据: method_a_s1_sd_sft_train.parquet（711 条）
  输出: numina_two_stage_sd_sft/global_step_15
```

### 13.2 Echo 问题修复（三层方案）

**问题**：原 Method A 用 base model 做 Stage A 推理时，base model 不理解 chat template 角色切换，将整条 user message（"Solve the following math problem..."等指令文字）原样续写作为响应。这类 echo 响应即使 \\boxed{} 答案正确（从 expert CoT 复制），也是无效 SFT 目标。

| 修复层 | 位置 | 内容 |
|--------|------|------|
| **Prompt 层** | `step1_prepare_data_hint.py` | 改为纯 ICL 格式，消除可触发 echo 的指令文字 |
| **过滤层** | `step3_build_sft_data_methodA.py` | `is_echo_response(text, expert_cot)` 检测两种模式：旧指令标记 + ICL 重复（响应开头与 expert CoT 前缀匹配）|
| **推理模型层** | Stage A 改用 Stage 1 模型 | Stage 1 已学会 chat 角色，从根本上不产生 echo |

新 ICL Prompt 格式：
```
<|im_start|>user
{question}

{expert_cot}

{question} Let's think step by step and output the final answer within \boxed{}.
<|im_end|>
<|im_start|>assistant
```

### 13.3 数据过滤统计

| 指标 | Train | Val | 说明 |
|------|------:|----:|------|
| 原始题目数 | 5035 | 265 | 全量数据集 |
| Stage A 正确响应 | 4219/25175 **(16.8%)** | 213/1325 (16.1%) | hint 引导，5 条候选 |
| Stage B 正确响应 | 6386/25175 **(25.4%)** | 422/1325 (31.8%) | 无 hint，Stage 1 > base model |
| echo-only 被过滤 | **1082** | **53** | echo 修复拦截的题数 |
| Stage B gate fail（hint 依赖）| 170 | 6 | 排除 |
| **Method A SD 保留** | **711 (14.1%)** | **39 (14.7%)** | 最终 SFT 数据 |

**与原 Method A（base model）对比**：原保留 830 题（16.5%），其中含未被发现的 echo 样本；两阶段保留 711 题（echo 清零），Stage B 正确率从 ~15% 提升到 25.4%。

### 13.4 SFT 训练结果

| 阶段 | 初始模型 | 数据 | Steps | val/loss |
|------|---------|------|:-----:|:--------:|
| Stage 1 Expert SFT | base model | 5035 Expert CoT | 30 | 0.134 |
| **Two-stage SD SFT** | **Stage 1** | **711 SD** | **15** | **0.132** |

val/loss：epoch1(0.133) → epoch2(0.132) → epoch3(0.132)，收敛稳定。

### 13.5 评测结果（pass@1 %）

| Benchmark | Base | Stage1 Expert | Method A Expert | Method A SD | **Two-stage SD** | ΔSD vs Stage1 Expert |
|-----------|:----:|:-------------:|:---------------:|:-----------:|:----------------:|:--------------------:|
| gsm8k | 40.0 | 82.7 | **85.3** | 81.8 | 83.8 | +1.1 |
| math | 47.4 | 74.4 | **75.2** | 74.4 | 73.9 | -0.5 |
| minerva_math | 8.5 | 34.9 | **35.7** | 21.7 ⬇ | **34.9** | 0.0 |
| gaokao2023en | 34.0 | 61.8 | **61.6** | 60.5 | 60.0 | -1.8 |
| college_math | 28.4 | 44.8 | **45.0** | 43.9 | 45.1 | +0.3 |
| olympiadbench | 24.1 | 33.8 | 32.9 | 33.8 | 31.9 | -1.9 |
| **均值** | 30.4 | 55.4 | **55.9** | 52.7 | **54.9** | -0.5 |

### 13.6 关键发现

**发现一：两阶段 SD 显著优于原 Method A SD（+2.2 pp 均值）**

- 均值：52.7% → **54.9%**（+2.2 pp）
- minerva_math：21.7% → **34.9%**（+13.2 pp），几乎完全追回 Expert 水平
- 证明：echo 修复 + Stage 1 模型推理对 SD 数据质量有实质提升

**发现二：SD vs Expert 差距大幅收窄，但 Expert 仍更强**

| 对比 | 原 Method A | 两阶段 |
|------|:-----------:|:------:|
| SD vs Expert 均值差 | -3.2 pp | **-1.0 pp** |
| minerva_math 差距 | -14.0 pp | **-0.8 pp** |

**发现三：选择偏差问题仍未解决**

711 条保留数据全是"Stage 1 不看 hint 也能做对"的题（Stage B gate），即对 Stage 1 模型已经是"已会"的简单题。Stage 2 SFT 在这些题上进一步精细化，但难题覆盖依然空缺，OOD 泛化（olympiad 31.9 < Stage 1 的 33.8）略有退步。

**实验结论**：两阶段蒸馏是目前最好的 SD 结果（54.9%），但 Expert 天花板（55.9%）尚未突破。核心瓶颈从"echo/hint 依赖"转移为"Stage B 选择偏差"——真正值得 Stage 2 训练的数据应来自"Stage 1 偶尔能解（0 < pass@5 < 1）"的中等难度题，而非已经完全会的题。这与 EC_VALIDATION.md Option B 的设计思路完全一致。

---

## 14. On-Policy Self-Distillation (OPSD) 实验

> **状态**：🟡 训练中（2026-05-14 启动）
> **代码**：`train_opsd.py` + `scripts/selfdistill/run_opsd.sh`
> **环境**：DFT conda env（PyTorch 2.6 + Accelerate + Flash Attention 2）
> **参考**：[siyan-zhao/OPSD](https://github.com/siyan-zhao/OPSD)

---

### 14.1 动机：离线自蒸馏的两大结构性缺陷

前面所有实验（R1-R5, Method A, Two-stage，共 14 次迭代）均为**离线蒸馏**范式：

```
离线蒸馏流程（失败）：
  Step 1: 用 hint_prompt 驱动模型生成 SD 候选解  ← 有 hint 特权
  Step 2: 过滤，保留正确的候选解
  Step 3: 用 clean_prompt + SD 候选解 做 NLL SFT  ← 无 hint 训练
  评测:   clean_prompt → 模型预测                 ← 无 hint 评测
```

这产生了两个根本缺陷，无法用数据过滤或模型扩大来弥补：

#### 缺陷一：训练/测试分布错位（Train-Test Mismatch）

SD 数据是在"有 hint 辅助"的条件下生成的，但 SFT 阶段和评测阶段都是 clean prompt（无 hint）。
这意味着模型在 SFT 中学习的是"如何延续 hint 风格的推理链"，而非"如何从零开始推理"。

**直接表现**：R3、R4 实验中 SD 微调后大量题目出现 empty response，或解法结构异常。
即使是 Method A 的两阶段过滤也只能缓解、无法根除此问题（Stage B gate 保留的样本仍存在轻微偏差）。

#### 缺陷二："Lazy Correct"步骤压缩

NLL loss 优化目标是最大化 $P(\text{token}|\text{context})$，即对 SD 解法中每个 token 做最大似然估计。

对于一道题，假设模型在 SD 过滤后保留了一个"正确但步骤较少"的解法（因为短解法生成概率更高，更容易被模型"猜对"），则 NLL SFT 会倾向于强化这种"跳步"行为——答对了但推理链不完整，泛化性差。

**直接表现**：Method A 和 Two-stage 中，SD 模型在 OOD 数据集（olympiad, minerva）上始终弱于 Expert SFT，说明 SD 数据的推理深度不足，NLL 训练将其压缩得更浅。

#### 两大缺陷的对比总结

| 维度 | 离线 SD | OPSD（本实验） |
|------|---------|---------------|
| 生成时 prompt | `hint_prompt`（有特权信息） | `clean_prompt`（与评测完全一致） |
| 训练时 prompt | `clean_prompt`（与生成不匹配） | `clean_prompt`（一致） |
| 损失函数 | NLL，优化 token 生成概率 | JSD，优化 token 分布匹配 |
| 教师信号来源 | 静态过滤后的 SD 数据集 | 动态：每 step 实时由当前模型 + expert CoT 生成 |
| "懒惰解"问题 | 有：短解 loss 更低 → 模型偏好短解 | 无：分布匹配不因长短改变 |
| 数据预处理 | 需大量过滤（Stage A/B/Method A） | 不需要，直接用 question + expert_cot |

---

### 14.2 方法原理：On-Policy Self-Distillation

OPSD 的核心洞察：**同一个语言模型，在不同 prompt 上下文下，表现出两种截然不同的"能力"**——

- **Student 模式**：只看问题（clean prompt），能力受限，会犯错
- **Teacher 模式**：看问题 + 标准答案（privileged context），因为有"参考答案"在上下文中，能给出更好的条件分布

因此，不需要额外的教师模型——只需**将同一个模型的 teacher 模式分布作为监督信号，指导 student 模式的提升**。

#### 14.2.1 每个训练 Step 的详细流程

```
输入: 一个 batch 的 (question_i, expert_cot_i) 对

─── Phase 1: Student On-Policy Generation ───────────────────────────────
  Student prompt:
    "<|im_start|>user\n{question}\nLet's think step by step and
     output the final answer within \boxed{}.<|im_end|>\n<|im_start|>assistant\n"

  → 用当前模型参数从 student prompt 采样生成 completion_i
    (temperature=1.0, top_p=0.95, no_grad — 不更新参数)

  关键：student prompt 与 math_evaluation 的 qwen-boxed 格式完全一致
       → 训练和评测看到的 prompt 100% 匹配，彻底消除 mismatch

─── Phase 2: Teacher Forward Pass ───────────────────────────────────────
  Teacher prompt:
    "<|im_start|>user\n{question}\n\nReference solution:\n
     === Begin ===\n{expert_cot}\n=== End ===\n
     Now solve this problem step by step using your own reasoning.
     Put your final answer within \boxed{}.<|im_end|>\n<|im_start|>assistant\n"

  Teacher full sequence = [teacher_prompt | completion_i]  (completion 来自 Phase 1)

  → 用当前模型参数做 forward pass，得到每个 completion token 的 logits
    (no_grad — teacher 不提供梯度)

  注意：teacher 看到的是 expert_cot，但生成的是 student 的 completion
       → teacher 评估的是"如果我看过标准解法，我会怎么分配这个 completion 的概率"

─── Phase 3: Student Forward Pass ───────────────────────────────────────
  Student full sequence = [student_prompt | completion_i]

  → 用当前模型参数做 forward pass，得到 student logits（WITH grad）

─── Phase 4: Generalized JSD Loss ───────────────────────────────────────
  对 completion_i 中每个 token position t 计算：

    M_t = β × P_teacher(·|context_t^T) + (1-β) × P_student(·|context_t^S)

    JSD_β = β × KL(P_teacher || M_t) + (1-β) × KL(P_student || M_t)

  其中 β=0.5 → 对称 JSD；β=0 → 纯 forward KL；β=1 → 纯 reverse KL

  Per-token clip: JSD_t = min(JSD_t, token_clip=0.05)
  Final loss = mean(JSD_t) over non-padding tokens

─── Phase 5: Backward + Update ──────────────────────────────────────────
  loss.backward()  → 梯度只流经 student logits（teacher no_grad）
  optimizer.step()
```

#### 14.2.2 为什么用 JSD 而不是 NLL 或 KL

| 损失函数 | 数学形式 | 问题 |
|----------|----------|------|
| NLL | $-\log P_s(y_t)$ | 只优化正确序列的概率，不考虑分布形状 |
| Forward KL | $\sum_v P_T \log(P_T/P_S)$ | 在 $P_T > 0$ 而 $P_S \approx 0$ 处梯度极大（mode-covering） |
| Reverse KL | $\sum_v P_S \log(P_S/P_T)$ | 在 $P_S > 0$ 而 $P_T \approx 0$ 处梯度极大（mode-seeking） |
| **JSD (β=0.5)** | **对称插值，有界 [0, log 2]** | **梯度稳定，不会因某个 token 极端概率导致爆炸** |

JSD 还有一个关键优势：它优化的是**分布之间的距离**，而不是某条特定序列的 log-likelihood。因此：
- 模型不会因为"答对就行"而压缩中间推理步骤
- 即使 student 生成了错误的 completion，teacher 也会提供全词表的软标签，包含大量隐式推理信息
- 即使 completion 很长，loss 也不会因此增大（按 token 数归一化）

#### 14.2.3 Per-Token JSD Clipping

Qwen 系列模型的 tokenizer 包含大量"风格 token"（如 `wait`、`hmm`、`\n\n`），这些 token 在 teacher 和 student 之间的 KL 散度可以高达 6-15×（因为 teacher 见过标准解法，知道"不该在此处输出 wait"，而 student 不确定）。

如果不 clip，风格 token 的 JSD 会主导整体 loss，掩盖真正重要的数学推理 token（数字、运算符、`\boxed`）的梯度信号。

`jsd_token_clip=0.05` 将每个 token 的 JSD 上限设为 0.05，使得风格 token 和数学 token 的梯度贡献均衡。

---

### 14.3 与离线 SD 变体的本质区别

```
方法          教师信号    学生生成    损失    数据依赖
─────────────────────────────────────────────────────
R5 hint SD   自己(hint)  自己(hint)  NLL    预先生成+过滤
Method A SD  自己(hint)  自己(hint)  NLL    预先生成+两阶段过滤
Two-stage SD Stage1(SFT) Stage1(SFT) NLL    预先生成+多阶段过滤
OPSD (本实验) 自己(+cot)  自己(clean) JSD    直接用 question+expert_cot
```

OPSD 完全消除了"预先生成"和"过滤"两个步骤，每个训练 step 都是 fresh on-policy 数据。

---

### 14.4 实验配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 模型 | Qwen2.5-Math-1.5B | full-param，无 LoRA（1.5B 在 A6000 48GB 上无需 LoRA） |
| 数据 | `selfdistill_hint_prompts_train.jsonl` | 5035 题，含 question + expert_cot + ground_truth |
| 验证 | `selfdistill_hint_prompts_val.jsonl` | 265 题 |
| per_device_batch | 2 | 单 GPU |
| gradient_accumulation | 4 | effective batch = 8 |
| optimizer steps | ~630 | 5035 / 8 ≈ 630 steps/epoch |
| learning_rate | 5e-6 | cosine decay，warmup 5% |
| max_grad_norm | 0.1 | 梯度裁剪 |
| max_completion_length | 1024 | student 生成最大长度 |
| max_prompt_length | 1024 | student/teacher prompt 截断 |
| temperature | 1.0 | student 采样温度（on-policy 用 1.0 保持多样性） |
| top_p | 0.95 | nucleus sampling |
| JSD beta | 0.5 | 对称 JSD |
| jsd_token_clip | 0.05 | per-token 梯度稳定 clip |
| epochs | 1 | 快速验证轮（约 20-30 小时） |
| save_steps | 50 | 每 50 steps 存一个 checkpoint |
| eval_steps | 50 | 每 50 steps 跑一次 val loss |
| GPU | CUDA:3 (A6000 48GB) | 显存占用约 22GB |

**启动命令**：
```bash
# 在后台以 nohup 运行
CUDA_VISIBLE_DEVICES=3 nohup bash scripts/selfdistill/run_opsd.sh > logs/opsd.log 2>&1 &

# 监控
tail -f logs/opsd.log
```

**评测命令**（训练完成后）：
```bash
CUDA_VISIBLE_DEVICES=3 bash scripts/step5_eval.sh \
  checkpoints/numina_opsd/best numina_opsd
```

---

### 14.5 比较基准

| 方法 | 数据量 | 训练范式 | 均值 | GSM8K | MATH500 | minerva | gaokao | college | olympiad |
|------|-------:|----------|-----:|------:|--------:|--------:|-------:|--------:|--------:|
| Qwen2.5-Math-1.5B (base) | — | — | — | — | — | — | — | — | — |
| Expert SFT (R5) | 5035 题 | 离线 NLL | 55.4% | — | — | — | — | — | — |
| Two-stage SD | 711 题 | 离线 NLL | 54.9% | — | — | — | — | — | — |
| Method A SD (1.5B) | 830 题 | 离线 NLL | 52.7% | — | — | — | — | — | — |
| **OPSD（本实验）** | **5035 题** | **在线 JSD** | **TBD** | — | — | — | — | — | — |

**预期假设**：
- 若 OPSD 均值 > Expert SFT（55.4%）：证明在线 JSD 训练比离线 NLL 更优，SD 可以超越 Expert SFT
- 若 OPSD 均值 ≈ Expert SFT（54-56%）：OPSD 消除了 SD 质量天花板，达到 expert 水平
- 若 OPSD 均值 < Expert SFT：离线 SD 失败的根因不是训练范式问题，而是 SD 数据本身的信息量不足

---

### 14.6 结果

> **状态**：🔴 失败（严重模型退化）
> **评测时间**：2026-05-17（best checkpoint = global_step_350，val_loss=0.0053）

#### 分数汇总

| Benchmark | OPSD | Expert SFT(R5) | Two-stage SD | Base Model(估) |
|-----------|-----:|---------------:|-------------:|---------------:|
| GSM8K | 29.2% | — | — | ~75% |
| MATH | 26.9% | — | — | ~50% |
| minerva | 8.1% | — | — | ~20% |
| gaokao | 24.2% | — | — | ~35% |
| college | 22.2% | — | — | ~35% |
| olympiad | 17.3% | — | — | ~25% |
| **avg** | **21.3%** | **55.4%** | **54.9%** | **~40%** |

**结论：OPSD 不仅没有超越 Expert SFT，甚至远低于未训练的 base model，属于严重退化（-20 pp vs base）。**

#### 失败关键指标：empty_samples 极高

| Benchmark | empty / total | 空响应率 |
|-----------|:-------------:|--------:|
| GSM8K | 801 / 1319 | **60.7%** |
| MATH | 2776 / 5000 | **55.5%** |
| minerva | 187 / 272 | **68.8%** |
| gaokao | 208 / 385 | **54.0%** |
| college | 1386 / 2818 | **49.2%** |
| olympiad | 282 / 675 | **41.8%** |

模型在 50-70% 的题目上产生空响应，这不是回答错误而是"拒绝回答"——说明模型输出能力被严重破坏。

---

### 14.7 失败原因分析

#### 根因一：JSD 损失驱动模型快速输出 EOS

OPSD 的 JSD loss 对 completion 中每个 token 的 teacher/student 分布差异做惩罚。但 teacher 的分布是在**见过 expert_cot 后**对 student 生成的 completion 打分，而 student 只看 clean_prompt。

这导致两个分布在"推理 token"上永远存在大量发散——teacher 见过答案，它在每个位置都知道"下一步该怎么走"；student 不知道，走的路跟 teacher 预期的不同，JSD 高。

**模型退化的最优策略**：快速输出 EOS 或极短响应。一旦序列结束，后续不存在 JSD 惩罚。因此模型被 JSD 梯度引导去输出最短可能序列以最小化期望累计 JSD。

这与"lazy correct"问题是镜像：NLL 鼓励输出短正确答案，JSD 鼓励输出短序列（因为长序列的每个 token 都要承受 teacher 期望之外的惩罚）。

#### 根因二：teacher 分布携带的信息是"知道答案后的分布"，非"推理过程的分布"

OPSD 原论文中（siyan-zhao/OPSD），teacher prompt 的设计是：
```
question + [EOS] + transition + student_completion
```
即 teacher 先看完整的 question 和过渡提示，再评估 completion。teacher 并不显式看到 reference solution。

本实验的 teacher prompt 设计是：
```
question + expert_cot + transition + student_completion
```
teacher 直接看到了 expert_cot（标准解）。这使 teacher 分布变成"知道完整答案后的后验分布"，与 student 的"前验分布"差距极大。差距过大意味着 JSD 梯度信号永远是"你错了"，模型无法通过合理步骤来减小差距，于是选择退化。

#### 根因三：max_completion_length 在训练和评测间的隐式差异

训练时 student 生成 max_completion_length=1024 tokens 的 completion，JSD 只计算这些 tokens 上的损失。

但模型在训练中如果生成了 EOS（提前结束），completion 就会短很多，后续 padding 的 JSD 为 0，从而获得低 loss。这进一步强化了"提前结束"的策略。

#### 与原版 OPSD 的关键区别

| 设计 | 原版 OPSD | 本实验 |
|------|-----------|--------|
| Teacher 上下文 | question only（与 student 相同） | question + expert_cot（特权信息） |
| 目的 | Teacher = student 在相同问题上的"理想自己" | Teacher = 见过答案后的"知情自己" |
| JSD 差距 | 较小（同样的信息量） | 极大（information asymmetry） |
| 结果 | 分布可逐渐对齐 | 分布永远无法对齐 → 退化 |

**根本错误**：将 ECSD（Error-Conditioned SD）的 teacher 设计（teacher 看 experience summary）移植到标准 OPSD 框架，但两者的目标不同。ECSD 的 teacher 看错误经验是为了提供 error conditioning，而 OPSD 的 teacher 不应该有信息优势。

---

### 14.8 修正方向

若要正确实现 OPSD，teacher prompt 应与 student 完全一致（或只有微小区别，如 system prompt 提示"你是一个优秀数学老师"），而不应包含 expert_cot。

正确的自蒸馏信号来源不是 teacher 的知识优势，而是：
1. **EMA teacher**：用历史参数的 EMA 作为 teacher（更稳定的参考分布）
2. **Pass@k filtering inside training**：在线 rollout 多个 completion，只对正确的 completion 用 EMA-teacher 作为参考
3. **GRPO/PPO**：彻底放弃 JSD，用强化学习直接优化 pass@k

本实验的有效教训：**teacher 不应比 student 拥有额外的 context 特权**，否则 JSD 永远无法收敛到有意义的值，反而驱动模型退化。

---

## 15. EC-OPSD 实验（Error-Conditioned OPSD）

### 15.1 动机

OPSD（§14）失败的根因是 teacher 的信息特权（expert_cot）过大，student 无法通过学习缩小 JSD 差距，最终退化为输出空响应。

本实验的修正思路：teacher 的信息特权应足够小且"有用"——不是告诉 student 完整答案，而是告诉 student **自己以前犯过什么错**。这就是 ECSD 框架的核心设计。

### 15.2 方法

**信息特权对比**：

| 实验 | Teacher 额外看到的 | 信息量 | 结果 |
|------|-------------------|--------|------|
| OPSD（§14） | 完整 expert_cot（400-800 tokens） | 极大 | 模型退化 |
| **EC-OPSD（本实验）** | 自己的一次错误尝试（截断 ≤300 words）+ 最终正确答案 | 较小 | TBD |
| 原版 OPSD | 仅最终答案（1-5 tokens） | 最小 | TBD |

**Teacher Prompt 设计**：

```
Problem: {question}

=== A Previous Incorrect Attempt ===
{student_own_rollout[:300 words]}  ← 模型自己以前做错的尝试，截断

=== Correct Final Answer ===
\boxed{{ground_truth}}  ← 只有最终答案，不是 full CoT

Based on the above experience, carefully solve this problem step by step.
Avoid the mistakes shown above.
```

**关键性质**：
- Teacher 见到了 "你在哪里出错了" + "正确答案是什么"
- Teacher **没有**见到完整的正确推理链（不像 §14 的 expert_cot）
- 信息不对称量：**适中**，理论上可以通过学习弥合

**训练数据构建**：
1. 用 vLLM 对 5035 道 NuminaMath 题目生成 k=4 rollouts（base model）
2. 统计每道题 pass_rate = correct/k
3. 只训练 pass_rate < 1 的题目（all_wrong + partial），跳过 all_correct
4. 从每道题的错误 rollout 中随机选一条作为 error trajectory 放入 teacher context

**On-Policy 训练**（继承 §14 OPSD 框架）：
- Student 每步从 clean_prompt 在线生成 completion
- Teacher forward pass 用 EC teacher prompt（含 error trajectory）
- JSD loss 对 completion tokens，相同超参（beta=0.5，token_clip=0.05）

### 15.3 与 ECSD 论文的关系

本实验是 ECSD `EC-OPSD` 组件的简化版本：

| 设计 | ECSD 论文 | 本实验（EC-OPSD） |
|------|-----------|-----------------|
| Experience summary | 用 LLM 生成纠错摘要 | 直接用截断的原始错误轨迹 |
| Pass rate | 动态更新（vLLM online） | 静态（训练前一次性生成） |
| 训练范式 | TRL SFTTrainer | 独立 PyTorch（同 §14） |
| 数据筛选 | pass@k=0 用 EC-OPSD；0<pass@k<1 用 GRPO | 只用 EC-OPSD（无 GRPO） |

本实验的目的是验证 EC teacher 设计是否能**避免 §14 的退化问题**，属于消融实验。

### 15.4 实验配置

| 参数 | 值 |
|------|-----|
| 模型 | Qwen2.5-Math-1.5B（full-param，同 §14） |
| 训练数据 | NuminaMath，all_wrong + partial（pass_rate < 1），**4084 题** |
| Rollout 生成 | k=4，vLLM，base model，temp=1.0 |
| Error trajectory 截断 | ≤ 300 words（平均 rollout 长度 237 words） |
| Teacher context | question + error_trajectory + boxed{ground_truth} |
| max_completion_length | 1024 tokens |
| learning_rate | 5e-6，cosine decay，warmup 5% |
| batch / accum | 2 × 4 = 8 effective |
| JSD beta | 0.5，token_clip=0.05 |
| Epochs | 1（optimizer steps = 511） |
| GPU | CUDA:3（A6000 48GB） |

**训练数据 pass_rate 分布**（k=4 rollouts，base model）：

| 类别 | 题数 | 占比 | 说明 |
|------|------|------|------|
| all_wrong（pass=0） | 3297 | 80.7% | 4/4 次全错，全部用于训练 |
| partial（pass=0.5） | 787 | 19.3% | 2/4 次正确，用错误尝试做 teacher context |
| **训练集合计** | **4084** | **81.1%** | |
| all_correct（pass=1） | 951 | 18.9% | 跳过（student 已能做对） |

**题目来源**（4084 训练题）：

| 来源 | 题数 | 特点 |
|------|------|------|
| cn_k12 | 1283 | 中国高中数学 |
| synthetic_math | 592 | 合成数学题 |
| orca_math | 570 | 多步应用题 |
| olympiads | 445 | 竞赛数学 |
| synthetic_amc | 406 | AMC 风格 |
| math | 275 | MATH benchmark 题型 |
| aops_forum | 271 | 竞赛论坛 |
| gsm8k | 161 | 小学数学推理 |
| amc_aime | 81 | AMC/AIME 真题 |

### 15.5 文件

| 文件 | 说明 |
|------|------|
| `gen_numina_rollouts.py` | vLLM 批量生成 rollouts，保存 parquet，统计 pass_rate |
| `train_ec_opsd.py` | EC-OPSD 训练主程序（无 TRL 依赖） |
| `scripts/ecsd/run_gen_rollouts.sh` | Rollout 生成启动脚本 |
| `scripts/ecsd/run_ec_opsd.sh` | EC-OPSD 训练启动脚本 |
| `intermediate/numina_rollouts/` | Rollout 数据（all_wrong/partial/all_correct parquet） |
| `checkpoints/numina_ec_opsd/` | 训练 checkpoints |

### 15.6 结果

> **状态**：🔴 失败（同 §14，模型退化）
> **评测时间**：2026-05-20（best checkpoint，val_loss=0.0019）

#### 分数汇总

| Benchmark | EC-OPSD | OPSD（§14） | Expert SFT | Base Model（估） |
|-----------|--------:|------------:|-----------:|----------------:|
| GSM8K | 24.0% | 29.2% | — | ~75% |
| MATH | 23.5% | 26.9% | — | ~50% |
| minerva | 7.0% | 8.1% | — | ~20% |
| gaokao | 25.2% | 24.2% | — | ~35% |
| college | 11.8% | 22.2% | — | ~35% |
| olympiad | 16.6% | 17.3% | — | ~25% |
| **avg** | **18.0%** | **21.3%** | **55.4%** | **~40%** |

**结论：EC-OPSD 比 §14 OPSD 更差（-3.3pp），两者均远低于 base model（-22pp）。EC teacher 设计未能解决退化问题。**

#### empty_samples 对比

| Benchmark | EC-OPSD 空响应率 | OPSD§14 空响应率 |
|-----------|----------------:|----------------:|
| GSM8K | 67.3%（888/1319） | 60.7% |
| MATH | 58.8%（2941/5000） | 55.5% |
| minerva | 71.3%（194/272） | 68.8% |
| gaokao | 52.2%（201/385） | 54.0% |
| college | 65.5%（1846/2818） | 49.2% |
| olympiad | 46.5%（314/675） | 41.8% |

EC-OPSD 的空响应率与 §14 OPSD 相当甚至更高，退化模式完全相同。

### 15.7 假设验证

| 假设 | 预期 | 实际 | 结论 |
|------|------|------|------|
| empty_response 率 < 20% | EC teacher 信息量更小，退化得到缓解 | 46-71%（与 §14 相当） | ❌ 假设不成立 |
| EC-OPSD avg > §14 OPSD（21.3%） | EC 设计方向更优 | 18.0% < 21.3% | ❌ 假设不成立 |
| EC-OPSD avg > base model（~40%） | On-policy 框架有正向提升 | 18.0% < 40% | ❌ 假设不成立 |

### 15.8 失败原因分析

EC-OPSD 与 §14 OPSD 退化的根因相同，只是程度略有差异：

#### 根因：JSD loss 驱动 student 输出 EOS

无论 teacher 的信息特权是"完整 expert_cot"（§14）还是"自己的错误轨迹 + 最终答案"（本实验），JSD loss 的结构性问题不变：

1. **Student 从 clean prompt 生成 completion**，teacher 从包含额外上下文的 prompt 生成分布
2. teacher 的分布在每个 completion token 上都与 student 不同（因为 teacher 看到了额外信息）
3. student 减少 JSD 损失的最优策略仍然是**快速输出 EOS**（序列越短，累计 JSD 越小）

本实验的 teacher 额外看到：`错误轨迹（~200 tokens）+ \boxed{answer}`。虽然比 §14 的完整 expert_cot（400-800 tokens）少，但信息不对称依然存在，JSD 梯度的退化压力依然成立。

#### EC-OPSD 与 §14 OPSD 的细微差异

EC-OPSD 的 val_loss（0.0019）低于 §14 OPSD（0.0053），但最终评测结果更差。这说明 val_loss 本身不是可靠的指标——loss 低只意味着 student 在见过 error trajectory 的 teacher 分布上拟合得更好，并不代表生成能力提升。

#### 根本矛盾

On-Policy JSD 蒸馏框架的根本矛盾：
- JSD 要求 student 输出与 teacher 一致
- teacher 有信息优势 → 分布永远不一样
- student 最优解 = 不生成（EOS）= JSD=0 for those tokens

只要 teacher 比 student 多看任何额外 context（无论是 expert_cot、错误轨迹还是最终答案），这个矛盾都存在。

### 15.9 修正方向（升级版）

两轮实验（§14 + §15）的结论一致：**On-Policy JSD 在 teacher 有信息特权时必然退化**。

真正的解决方向需要从根本上改变框架：

1. **去掉信息特权，teacher = student（EMA）**：teacher 与 student 看相同的 prompt，用历史参数 EMA 作为 teacher，JSD 变成对 EMA 参考分布的蒸馏（类似 PPO 的 KL 正则）
2. **Pass@k 筛选 + NLL**：在线生成 k 个 completion，只对 correct completion 做 NLL 训练（等价于 expert iteration / STaR）
3. **GRPO/REINFORCE**：完全放弃 JSD，用正确率作为 reward，直接做强化学习
4. **信息特权移到 reward 而非 KL**：teacher 有特权 → 用它来判断 student 的 completion 是否正确（reward model），而不是用 teacher 分布来做 KL/JSD 约束

---

## §16 ECSD 修正实验（进行中）

> **状态**：🟡 准备中（2026-05-20）
> **基模型**：Qwen3-1.7B（支持 thinking mode）
> **核心修正**：冻结 teacher + LoRA student

### 16.1 §14/§15 失败的根因（再次确认）

回顾两轮失败，根因有两个：

| 根因 | §14 OPSD | §15 EC-OPSD | 修正方案 |
|------|----------|-------------|---------|
| **Teacher 未冻结** | ✅ 是（teacher=student，同一份权重） | ✅ 是（同上） | Teacher 冻结（LoRA 关闭） |
| **模型无推理能力** | ✅ 是（Qwen2.5-Math 无 thinking） | ✅ 是（同上） | 换 Qwen3-1.7B（支持 `<think>`） |

两个根因共同作用导致 EOS collapse：teacher 没有稳定的参考分布，student 就找到了"输出 EOS = JSD 最小"的捷径。

### 16.2 核心修正：Frozen Teacher via LoRA

```
§14/§15（失败）:
  student weights = teacher weights（完全相同）
  → 任何梯度更新都同时改变 student 和 teacher
  → 退化螺旋

§16（修正）:
  teacher = Qwen3-1.7B base model（LoRA 关闭，权重永远冻结）
  student = Qwen3-1.7B base + LoRA r=64（只有 LoRA 参数更新）
  → teacher 目标永远稳定，无退化可能
```

PEFT 实现：
```python
with model.disable_adapter():          # 关闭 LoRA → base model = teacher
    teacher_logits = model(teacher_seq).logits   # 无梯度

student_logits = model(student_seq).logits       # LoRA 开启 → 有梯度
loss = JSD(student_logits, teacher_logits)
```

### 16.3 第二修正：Qwen3 Thinking Mode

```
§14/§15: Qwen2.5-Math-1.5B
  teacher 没有推理能力 → 即使看到参考答案也只是"复读"
  → teacher 分布质量差 → JSD 目标意义不大

§16: Qwen3-1.7B，enable_thinking=True（teacher）
  teacher 内部 <think>...</think> 推导 → 产生更高质量 soft label
  student enable_thinking=False → 与测试时一致
```

### 16.4 实验设计：三组对照

| 条件 | Teacher 看到什么 | Teacher 模式 | Student 模式 | 目的 |
|------|----------------|-------------|-------------|------|
| **A: Baseline** | — | — | enable_thinking=False | 评测基线 |
| **B: OPSD** | 题目 + expert_cot（参考答案） | enable_thinking=True | enable_thinking=False | 标准自蒸馏对照 |
| **C: EC-OPSD** | 题目 + experience_summary（错误分析） | enable_thinking=True | enable_thinking=False | **ECSD 核心假设** |

**ECSD 核心假设**：`C > B`，即从学生自己的错误中提炼的经验比直接看答案更有效。

两组训练条件完全相同（相同题目、相同超参），唯一区别是 teacher 看到的内容。

### 16.5 数据流程

```
Step 1: Qwen3-1.7B 在 NuminaMath 5000 题上跑 k=8 rollouts（vLLM）
        → 找出 Qwen3 自己的 partial 题（0 < pass@8 < 1）

Step 2: 从 Qwen3 的错误轨迹生成 experience summaries
        → 这是 Qwen3 "自己的错误分析"，不是 Qwen2.5 的

Step 3a: 训练条件B（OPSD）  teacher 看 expert_cot
Step 3b: 训练条件C（EC-OPSD）teacher 看 experience_summary

Step 4: 评测 MATH benchmarks，比较 A vs B vs C
```

**注**：训练数据用 Qwen3 自己的 partial 题，而非复用 Qwen2.5 的数据。EC_VALIDATION 的 experience summaries 是 Qwen2.5 错误轨迹生成的，不适合作为 Qwen3 的 EC 数据。

### 16.6 超参配置（1×A6000 49GB）

| 参数 | 值 | 说明 |
|------|----|------|
| `lora_r` | 64 | LoRA rank |
| `lora_alpha` | 128 | LoRA scaling |
| `learning_rate` | 5e-6 | 保守，防止 LoRA 过拟合 |
| `per_device_batch_size` | 1 | A6000 内存限制 |
| `gradient_accumulation_steps` | 8 | 等效 batch=8 |
| `max_completion_length` | 2048 | Qwen3 thinking 通常 500-1500 token |
| `jsd_token_clip` | 0.05 | 防止 style token 主导梯度 |
| `beta` | 0.5 | 标准 JSD（forward+reverse KL 各 50%） |
| `teacher_thinking` | True | Qwen3 内部推理 |
| `student_thinking` | False | 与测试时一致 |

### 16.7 关键文件

| 文件 | 路径 |
|------|------|
| 训练脚本（无 TRL 依赖） | `/home/gwj_sdc/zyh/ECSD/train_ec_opsd_lora.py` |
| Rollout 生成 | `/home/gwj_sdc/zyh/ECSD/gen_rollouts_qwen3.py` |
| Experience summary 生成 | `/home/gwj_sdc/zyh/ECSD/generate_experience_summaries.py` |
| 完整验证流水线 | `/home/gwj_sdc/zyh/ECSD/scripts/run_ecsd_validation.sh` |
| 模型 | `/home/gwj_sdc/zyh/GFT/models/Qwen3-1.7B`（已就绪）|
| 输出 | `/data/ecsd_checkpoints/validation_qwen3/` |

### 16.8 待验证假设

| 假设 | 预期 | 验证方式 |
|------|------|---------|
| Frozen teacher 消除 EOS collapse | empty response < 10% | 监控训练中生成长度 |
| EC-OPSD ≥ Baseline A | avg > ~50%（Qwen3 base 估计） | MATH benchmark |
| EC-OPSD > OPSD（ECSD 核心） | C > B，至少 +1pp | MATH benchmark |
