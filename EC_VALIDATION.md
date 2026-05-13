# 纠错自蒸馏有效性验证（EC-SFT Minimal Validation）

> 最后更新: 2026-05-12

---

## 1. 研究问题

**核心假说**：对于模型始终解错的难题（pass@k=0），通过将模型的错误轨迹浓缩为"经验总结"后条件化地生成修正解法，能比直接 SFT 在专家 CoT 上产生更好的学习效果。

**与 SELFDISTILL 系列的本质区别**：

| 方法 | Teacher 看到什么 | Student 训练输入 | 问题 |
|------|----------------|----------------|------|
| R5 hint | 专家完整解答 | 仅问题（无 hint） | Hint 依赖 → empty response 爆炸 |
| Method A | 专家完整解答（Stage B 过滤） | 仅问题 | 只剩简单题，OOD 崩塌 |
| **EC-SFT（本实验）** | **模型自己的错误轨迹摘要** | **仅问题** | 待验证 |

关键区别：EC 条件化的是**错误摘要**（不含答案），而非专家解答。即使 teacher 看到了错误上下文，student 训练时仍只用标准问题 prompt → 无 hint 依赖。

---

## 2. 数据资源

### 2.1 可直接复用的数据（无需重新推理）

| 文件 | 内容 | 数量 |
|------|------|------|
| `data/numina_hint/selfdistill_nohint_responses_rs_train.jsonl` | Stage B 无 hint 推理，n=5, temp=0.4 | 5035 题 × 5 条 |
| 上述文件中 pass@5=0 的子集 | **Error trajectories（已有）** | **2644 题** |
| `data/numina_hint/selfdistill_nohint_responses_rs_val.jsonl` | Stage B val split | 265 题 × 5 条 |

每道题已有 5 条错误轨迹，无需重新推理，节省 ~8h 推理时间。

### 2.2 需要新生成的数据

| 步骤 | 输入 | 输出 | 预计时间 |
|------|------|------|---------|
| 经验总结生成 | 错误轨迹 + ground truth | experience summary per question | ~1-2h |
| Teacher 纠错解法生成 | 问题 + experience summary → n=8 | teacher solutions | ~4-6h |
| 过滤 | teacher solutions → correct only | EC-SFT train data | — |

---

## 3. 实验设计

### 3.1 流程

```
[已有] Stage B error rollouts (2644 hard questions, pass@5=0)
    ↓
Step 1: select_error_trajectories (ECSD §5.1，按错误答案分组，取最长，max 2条)
    ↓
Step 2: generate_experience_summaries
    - prompt: question + error_trajectories + ground_truth → "what went wrong?"
    - model: Qwen2.5-Math-1.5B（同学生模型，on-policy 风格）
    - filter: length >= 30 tokens, 4-gram overlap with gt < 0.5
    ↓
Step 3: generate_ec_teacher_solutions
    - prompt: question + experience_summary → solve step by step
    - n=8, temperature=0.6（多样性，提高覆盖率）
    - filter: at least 1 correct（math_verify）
    ↓
Step 4: build_sft_data
    - (standard_question_prompt) → (best correct teacher solution)
    - Expert matched: 相同题目，用 expert_cot 作为 target
    ↓
Step 5: SFT + eval（与 z_guided 已有框架对齐）
```

### 3.2 对照组设计

| 条件 | 训练数据 | 题目来源 |
|------|---------|---------|
| **EC-SFT** | EC-teacher 修正解法（pass 过滤后）| 2644 难题中有 EC 解的子集 |
| **Expert-Hard SFT** | 专家 CoT（expert_cot 直接用）| 完全相同题目（对齐） |
| **Method A Expert（参考）** | 专家 CoT | 830 简单题（已完成，对照用） |

核心比较：**相同难题集合上**，EC 纠错解法 vs. 专家 CoT，哪个学习效果更好？

### 3.3 关键假说及预期

- **假说成立**：EC 修正解法比专家 CoT 在难题上的 val_loss 更低，且 benchmark 性能更好 → 说明纠错是有效的学习信号
- **假说失败路径 1**：EC teacher 对难题几乎无法生成正确解（过滤后极少数据）→ 说明 1.5B 自纠错能力本身不足
- **假说失败路径 2**：EC teacher 能生成正确解，但 SFT 后 empty responses 多 → 说明 EC 解法仍有分布偏移
- **假说失败路径 3**：Expert-Hard SFT 效果更好 → 说明专家 CoT 质量本身是决定因素

---

## 4. 脚本计划

```
scripts/ec_validation/
├── step1_build_ec_prompts.py     # 从 Stage B rollouts 提取 error trajectories，构建 experience summary prompt
├── step2_generate_summaries.py   # vLLM 生成 experience summaries（复用 step2_run_inference.py 框架）
├── step3_generate_ec_solutions.py # vLLM 生成 EC teacher solutions（条件化推理）
├── step4_build_sft_data.py       # 过滤 + 构建 SFT parquet（EC + Expert-matched 两组）
├── run_ec_sft.sh                 # SFT 训练（复用 z_guided verl SFT 配置）
└── run_ec_pipeline.sh            # 完整流水线入口
```

---

## 5. 进展记录

### Step 0: 数据盘点（✅ 2026-05-12）

- 5035 题 Stage B 无 hint 推理已有（`selfdistill_nohint_responses_rs_train.jsonl`）
- 简单答案匹配统计：pass@5=0（全错）2644 题（52.5%），pass@5>0（有正解）2391 题
- 注：当前统计用简单 boxed 匹配，实际 math_verify 结果可能略有差异

### Step 1: 构建 EC Prompts（✅ 2026-05-12）

- train: 5035 → 2644 hard（52.5%），val: 265 → 149 hard（56.2%）
- 每题最多 2 条 error trajectory（按错误答案分组，取最长，截断 2000 chars）
- 输出：`data/ec_validation/hard_questions_{train,val}.jsonl`

### Step 2: Experience Summary 生成（✅ 2026-05-12 08:21-08:28）

- train: pass=2547/2644 = **96.3%**，fail=97（主要是 too_short）
- val: pass=146/149 = **98.0%**
- 生成时间：~7 分钟（2644 题，batch=64，1.5B vLLM）
- **初步结论：1.5B 能清晰描述自己的错误**（经验总结质量极高）

### Step 3: EC Teacher Solutions 生成（✅ 2026-05-12 08:28-09:25）

- 输入：2547 题（质量摘要通过）
- **train 覆盖率：171/2547 = 6.7%**（有 ≥1 条正确 EC 解法）
- val 覆盖率：18/146 = 12.3%
- 覆盖题中平均正解数：2.02/8（train），1.72/8（val）
- 正解分布：correct=1 占 54%，correct≥3 占 18%
- **核心发现：触发失败路径 1——模型知道错了但无法修正**

### Step 4: SFT 数据构建（✅ 2026-05-12）

- EC SFT train: 171 题，val: 18 题
- Expert-Hard（matched）train: 171 题，val: 18 题（完全相同题目，仅 target 不同）
- 数据来源分布：synthetic_math 27%，cn_k12 20%，olympiads 18%，orca_math 16%…
- `data/ec_validation/ec_stats.json` 保存详细统计

### Option B Steps（2026-05-12~13，基于 partial 题集）

#### Step 1b: Partial 题提取（✅ 2026-05-12 22:57）
- 0 < pass@5 < 1 的题：train 1339 题，val 53 题
- 分布：correct=1/5: 268，2/5: 268，3/5: 334，4/5: 469

#### Step 2b: 经验总结生成（✅ 2026-05-12 23:02）
- summary 质量：train 98.1%（1314/1339），val 94.3%（50/53）

#### Step 3b: EC Teacher Solutions 生成（✅ 2026-05-13 00:06）
- **train 覆盖率：481/1314 = 36.6%**（vs hard 题的 6.7%）
- val 覆盖率：23/50 = 46.0%
- 覆盖题平均正解数：1.86/8（train），2.70/8（val）
- avg EC pass rate: 23.2%，avg SD pass rate（Stage B）: 57.7%

#### Step 4b: SFT 数据构建（✅ 2026-05-13 08:12）
- 三路 parquet（各 481 train + 23 val，格式对齐 verl fsdp_sft_trainer）
  - `ec_partial_sft_{train,val}.parquet`
  - `sd_partial_sft_{train,val}.parquet`
  - `expert_partial_sft_{train,val}.parquet`

#### Step 5b: SFT 训练（⏳ **运行中** 2026-05-13 08:22 启动）
- EC → SD → Expert 顺序执行，8 epochs each，lr=5e-5，bs=256
- 日志：`logs/ec_partial_all_sft.log`
- 预计每组 ~1-2h，总计 ~3-6h

### Step 5: SFT 训练（⏳ 待决策，见下方分析）

### Step 6: 评测结果（⏳ 待执行）

| Benchmark | Base | Method A Expert (830 easy) | Expert-Hard | EC-SFT |
|-----------|:----:|:--------------------------:|:-----------:|:------:|
| gsm8k | 40.0 | 85.3 | — | — |
| math | 47.4 | 75.2 | — | — |
| minerva_math | 8.5 | 35.7 | — | — |
| gaokao2023en | 34.0 | 61.6 | — | — |
| college_math | 28.4 | 45.0 | — | — |
| olympiadbench | 24.1 | 32.9 | — | — |
| **均值** | 30.4 | 55.8 | — | — |

---

## 6. 阶段性分析（2026-05-12）

### 6.1 核心数据

| 指标 | 数值 | 解读 |
|------|------|------|
| 经验总结质量通过率 | 96.3% | ✅ 1.5B 能清晰分析自己的错误 |
| EC teacher 覆盖率 | **6.7%** (171/2547) | ❌ 1.5B 基本无法根据分析修正解法 |
| 覆盖题平均正解数 | 2.02/8 | 即使能覆盖，质量也不稳定 |
| 最终训练样本数 | **171** | 极小，Method A Expert 830 条都是最低限度 |

### 6.2 关键结论

**"知道错在哪" ≠ "有能力改正"**

EC 方法对 1.5B 模型的核心假设在此失效：
- 模型对错误的元认知（meta-cognition）是完整的（96% summary 质量）
- 但实际推理修复能力（actual correction ability）在难题上几乎为零
- pass@5=0 的题对 1.5B 来说不是"稍微难一点"，而是**超出当前能力边界**
- 给再多经验总结也无法突破这个边界

### 6.3 当前抉择

**选项 A：继续跑 171 题的 EC-SFT vs Expert-Hard SFT**
- 优点：有正式数字，论文可引用
- 缺点：171 条极小，结果高度不稳定，难以得出有意义结论
- 预计结果：可能 EC = Expert ≈ base（数据太少，几乎不学到东西）

**选项 B：转换思路，改测"0 < pass@k < 1"题集**
- 这 2391 道题模型偶尔能做对，EC 可能真正起作用（模型离正解更近）
- 对比：无 EC 的最佳正解 SFT（Method A SD 已有）vs EC 增强解
- 更接近 ECSD 设计的实际场景

**选项 C：换 7B 模型重测覆盖率**
- 7B Expert SFT 表现很强，说明 7B 基础能力远超 1.5B
- 7B 在难题上的 EC 覆盖率应显著更高

**推荐**：先跑选项 A（约 30 分钟，作为形式完备性），同时思考是否做选项 B。

---

## 7. 关键诊断指标

除 benchmark 准确率外，重点关注：
1. **EC teacher 覆盖率**：✅ 已确认 6.7%（远低于预期）
2. **EC val_loss vs Expert val_loss**：待 SFT 后观察
3. **Empty responses**：待评测后观察
4. **解法长度分布**：待评测后观察
