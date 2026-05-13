# Z-Guided SFT+RL 实验进展记录

> 最后更新: 2026-04-27 20:16

---

## 1. 项目概述

基于 **拟合置信度指标 Z** 对训练样本进行分桶，针对不同难度的样本采用不同训练策略：
- **Easy 样本** (Z 低): 模型已掌握，跳过或低权重混入
- **Learnable 样本** (Z 适中): 标准 SFT 训练
- **Hard 样本** (Z 高): GRPO (RL) 训练，避免 SFT 的梯度爆炸问题

### Z 指标定义
```
Z = Z_diff × Z_ratio

Z_diff  = mean(1/prob) over hard tokens     (难token的平均拟合难度)
Z_ratio = |hard_tokens| / |valid_tokens|    (难token占比)

hard token:  prob < τ_low  (默认 0.3)
valid token: prob ≤ τ_high (默认 0.9，排除trivial token)
```

### 核心配置
| 参数 | 值 |
|------|------|
| 基座模型 | Qwen2.5-Math-1.5B |
| Z 计算模型 | Qwen2.5-Math-1.5B |
| τ_low | 0.3 |
| τ_high | 0.9 |
| 前向传播次数 (K) | 3 |
| Easy 百分位 | P30 |
| Hard 百分位 | P70 |
| 框架 | verl (FSDP) |

---

## 2. 数据准备

### 2.1 原始数据 (Step 0) ✅ 已完成

从 `/home/gwj_sdc/zyh/GFT/DFT/math_evaluation/data/` 加载原始 jsonl，转换为 verl 兼容的 parquet 格式。

| 数据集 | 样本数 | data_source |
|--------|--------|-------------|
| GSM8K train | 7,473 | openai/gsm8k |
| MATH train | 7,500 | lighteval/MATH |
| **合计** | **14,973** | — |

- 输出文件: `data/train_all.parquet`
- Parquet 列: `data_source`, `prompt`, `ability`, `reward_model`, `extra_info`
- prompt 格式: 添加 "Let's think step by step and output the final answer within \boxed{}."

### 2.2 Z 值计算 (Step 1) ✅ 已完成

使用 Qwen2.5-Math-1.5B 在 teacher-forcing 下对 14,973 个样本各做 3 次前向传播，取 token 概率均值后计算 Z。

**运行参数:**
- batch_size=8, max_length=2048
- GPU: CUDA:0 (A800 80GB)
- 耗时: 约 10 分钟 (3 passes × ~3.5 min/pass)

**Z 值分布统计:**
| 统计量 | 值 |
|--------|------|
| count | 14,973 |
| mean | 113,225.4 |
| std | 275,894.2 |
| min | 3.16 |
| P10 | 49.97 |
| P30 | 304.46 |
| P50 (中位数) | 9,046.59 |
| P70 | 67,563.17 |
| P90 | 313,102.9 |
| P95 | 566,011.9 |
| P99 | 1,414,702.0 |
| max | 3,624,426.0 |

> Z 值分布高度右偏，中位数与均值差距大，说明大量样本对模型较"容易"，少部分样本极其困难。

- 输出文件: `data/z_scores.parquet`
- 列: `row_idx`, `Z_diff`, `Z_ratio`, `Z`, `N_total`, `N_valid`, `M_hard`

### 2.3 分桶 (Step 2) ✅ 已完成

按 Z 值的 P30 和 P70 百分位进行三桶划分：

| 桶 | Z 区间 | 样本数 | 占比 | 训练策略 |
|----|--------|--------|------|----------|
| Easy | Z < 304.46 | 4,492 | 30.0% | 跳过/低权重 |
| Learnable | 304.46 ≤ Z ≤ 67,563.17 | 5,989 | 40.0% | SFT |
| Hard | Z > 67,563.17 | 4,492 | 30.0% | GRPO |

**训练/验证集划分** (val_ratio=0.05):
| 桶 | 训练集 | 验证集 |
|----|--------|--------|
| Easy | 4,268 | 224 |
| Learnable | 5,690 | 299 |
| Hard | 4,268 | 224 |

**生成文件清单:**
| 文件 | 大小 | 用途 |
|------|------|------|
| `sft_learnable_train.parquet` | 3.0 MB | Phase 1 SFT 训练数据 |
| `sft_learnable_val.parquet` | 180 KB | Phase 1 SFT 验证数据 |
| `sft_easy_train.parquet` | 2.2 MB | 可选：Easy 样本低权重混入 |
| `sft_combined_train.parquet` | 5.1 MB | Learnable + Easy 合并 |
| `grpo_hard_train.parquet` | 1.9 MB | Phase 2 GRPO 训练数据 |
| `grpo_hard_val.parquet` | 111 KB | Phase 2 GRPO 验证数据 |
| `val_all.parquet` | 391 KB | 全桶验证集 |

---

## 3. 训练阶段

### 3.1 Phase 1: SFT on Learnable (Step 3) ✅ 已完成

**脚本:** `scripts/step3_sft_learnable.sh`

| 参数 | 值 |
|------|------|
| 数据 | sft_learnable_train.parquet (5,690 样本) |
| 模型 | Qwen2.5-Math-1.5B |
| batch_size | 256 |
| micro_batch_size_per_gpu | 4 |
| max_length | 2048 |
| lr | 5e-5 |
| lr_scheduler | cosine |
| warmup_ratio | 0.1 |
| epochs | 3 |
| GPU | 1× A800 80GB |
| checkpoint | `checkpoints/z_guided_sft_learnable/` |

**训练结果:**
- 总步数: 66 (22步/epoch × 3 epochs)
- 最终 train_loss: 0.516
- 最终 val_loss: 0.573
- val_loss 走势: 0.600 → 0.580 → 0.575 → 0.573
- 耗时: ~42 分钟
- Checkpoint: `global_step_50`, `global_step_66`

### 3.2 Phase 2: GRPO on Hard (Step 4) ✅ 已完成

**脚本:** `scripts/step4_grpo_hard.sh`

以 Phase 1 的 SFT checkpoint (`global_step_66`) 为起点，对 Hard 样本做 GRPO。

| 参数 | 值 |
|------|------|
| 数据 | grpo_hard_train.parquet (4,268 样本) |
| 初始模型 | Phase 1 SFT checkpoint (global_step_66) |
| batch_size | 640 |
| rollout.n | 5 (每个 prompt 采样 5 条 response) |
| actor lr | 1e-6 |
| kl_loss_coef | 0.001 |
| GPU | 2× A800 80GB (TP=2) |
| epochs | 15 |
| reward | 数学正确性 (math_verify) |
| checkpoint | `checkpoints/z_guided_grpo_hard/` |
| save_freq | 每 20 步 |
| test_freq | 每 5 步 |

**训练结果:**

| Step | Epoch | GSM8K reward | MATH reward | Score/mean | Entropy |
|------|-------|-------------|-------------|------------|--------|
| 0 | 0 | 0.842 | 0.000 | — | — |
| 5 | 0 | 0.833 | 0.000 | 0.641 | 0.520 |
| 10 | 1 | 0.837 | 0.000 | 0.644 | 0.503 |
| 15 | 2 | 0.846 | 0.000 | 0.671 | 0.474 |
| 20 | 3 | 0.824 | 0.000 | 0.696 | 0.450 |
| 60 | 9 | 0.846 | 0.333 | 0.744 | 0.416 |
| 65 | 10 | 0.851 | 0.333 | 0.759 | 0.406 |
| 70 | 11 | **0.864** | 0.333 | **0.782** | 0.413 |
| 75 | 12 | **0.873** | 0.000 | 0.740 | 0.416 |
| 80 | 13 | 0.869 | 0.333 | 0.763 | 0.418 |
| 85 | 14 | 0.869 | 0.333 | 0.770 | 0.405 |
| **90** | **14** | **0.864** | **0.333** | **0.775** | **0.410** |

**训练总结:**
- 总耗时: **12 小时 48 分钟** (每步 ~8.5 分钟)
- 完成时间: 2026-04-13 00:30
- GSM8K reward: 0.842 → **0.864** (+2.2%)
- MATH reward: 0.000 → **0.333**
- Hard 样本正确率 (Score/mean): 0.641 → **0.775** (+13.4%)
- 最佳 GSM8K: **0.873** (step 75)
- 最佳 Score/mean: **0.782** (step 70)
- Checkpoint: `global_step_20`, `global_step_40`, `global_step_60`, `global_step_80`, `global_step_90`
- 显存峰值: ~47.9 GB (gpu_memory_utilization=0.5)

### 3.3 评测 (Step 5) ✅ 已完成

**脚本:** `scripts/step5_eval.sh <model_path> <output_name>`

评测 benchmark:
- **In-domain**: gsm8k, math
- **OOD 泛化**: minerva_math, gaokao2023en, college_math, olympiadbench

**评测结果 (pass@1 accuracy %):**

| Benchmark | Base Model | Z-Guided SFT | Z-Guided GRPO (step90) | GRPO vs SFT |
|-----------|-----------|-------------|----------------------|-------------|
| **gsm8k** (in-domain) | 40.0 | 72.9 | **77.1** | +4.2 |
| **math** (in-domain) | 47.4 | 48.0 | **49.1** | +1.1 |
| minerva_math (OOD) | 8.5 | 14.7 | **16.9** | +2.2 |
| gaokao2023en (OOD) | 34.0 | 38.2 | **42.6** | +4.4 |
| college_math (OOD) | **28.4** | 26.3 | 24.4 | -1.9 |
| olympiadbench (OOD) | **24.1** | 12.6 | 14.5 | +1.9 |

**分析:**
- Z-Guided SFT+GRPO 在 gsm8k 上大幅提升: 40.0 → **77.1** (+37.1)
- GRPO 在 SFT 基础上进一步提升 gsm8k (+4.2) 和 gaokao2023en (+4.4)
- math/minerva_math 也有稳定提升
- college_math 和 olympiadbench 有所下降，可能因训练数据偏向 gsm8k/math 格式
- 评测耗时: 约 1 小时 (3 个模型 × 6 个 benchmark)

---

## 4. Baselines (对照实验)

| 编号 | 方法 | 脚本 | 状态 |
|------|------|------|------|
| B1 | Full SFT (全量数据) | `baselines/run_full_sft.sh` | ✅ 训练+评测完成 |
| B2 | SFT→GRPO (全量先SFT再GRPO) | `baselines/run_sft_then_grpo.sh` | ✅ 训练+评测完成 |
| B3 | Only GRPO (无SFT) | `baselines/run_only_grpo.sh` | ✅ `global_step_280` 评测完成（训练中断） |
| B4 | Random Split SFT+RL (随机分桶) | `baselines/run_random_split_sft_rl.sh` | ✅ 训练+评测完成（`global_step_100`） |

### B1: Full SFT 结果
- **训练**: 全量 14,973 样本, batch_size=64, 3 epochs, 699 步
- **Checkpoint**: `checkpoints/baseline_full_sft/global_step_699`

| Benchmark | Base Model | B1 Full SFT | Z-Guided (ours) |
|-----------|-----------|-------------|------------------|
| gsm8k | 40.0 | 73.6 | **77.1** |
| math | 47.4 | 47.9 | **49.1** |
| minerva_math | 8.5 | 15.4 | **16.9** |
| gaokao2023en | 34.0 | 41.8 | **42.6** |
| college_math | 28.4 | **33.8** | 24.4 |
| olympiadbench | 24.1 | **11.6** | 14.5 |

**B1 分析:** Z-Guided 在 gsm8k/math/minerva/gaokao 4 个 benchmark 上均优于 Full SFT，说明分桶策略有效。college_math 上 Full SFT 更好，可能因为全量数据覆盖了更多题型。

### B2: SFT→GRPO 训练完成
- **启动时间**: 2026-04-14 00:12
- **配置**: 基于 B1 checkpoint, 全量数据 GRPO, 15 epochs, 2×A800 TP=2
- **日志**: `baselines_b2_train.log`
- **完成时间**: 2026-04-16 21:30:09
- **最终进度**: 435/435 (100%)
- **总耗时**: 69:14:09
- **平均速度**: ~572.99s/step
- **Checkpoint**: `checkpoints/baseline_sft_then_grpo/global_step_435`

**B2 评测结果 (pass@1 accuracy %):**

| Benchmark | Base Model | B1 Full SFT | B2 SFT→GRPO | Z-Guided (ours) |
|-----------|-----------|-------------|------------|------------------|
| gsm8k | 40.0 | 73.6 | **78.5** | 77.1 |
| math | 47.4 | 47.9 | **51.6** | 49.1 |
| minerva_math | 8.5 | 15.4 | **17.3** | 16.9 |
| gaokao2023en | 34.0 | 41.8 | **43.4** | 42.6 |
| college_math | 28.4 | 33.8 | **36.6** | 24.4 |
| olympiadbench | 24.1 | 11.6 | **13.6** | 14.5 |

**B2 训练指标 (最终 step=435):**
- actor/entropy=0.448, actor/kl_loss=0.012, actor/pg_loss=0.005, actor/grad_norm=0.214
- critic/score/mean=0.705, critic/rewards/mean=0.705
- response_length/mean=182.361 (max=1024), response_length/clip_ratio=0.013
- perf/throughput=512.809, perf/time_per_step=872.254s, perf/max_memory_allocated_gb=38.631, perf/max_memory_reserved_gb=49.920
- val-core/openai/gsm8k/reward/mean@1=0.904, val-core/lighteval/MATH/reward/mean@1=0.550

### B3: Only GRPO 训练中断，`global_step_280` 评测完成
- **启动时间**: 2026-04-16 22:39
- **配置**: 全量数据直接 GRPO, 无 SFT warm start, 15 epochs, 2×A800 TP=2
- **训练日志**: `baselines_b3_train.log`
- **中断位置**: 299/435 (69%)
- **中断时间**: 2026-04-19 03:49 左右
- **失败原因**: 保存 checkpoint 时触发 `RuntimeError: Worker failure: [Errno 30] Read-only file system`
- **最近完整 checkpoint**: `checkpoints/baseline_only_grpo/global_step_280`
- **说明**: `global_step_300` 目录已创建，但仅部分 `dist_ckpt` 分片落盘，缺少 `data.pt` / `metadata` 等文件，不作为安全恢复点

**B3 `global_step_280` 评测结果 (pass@1 accuracy %):**
- **评测启动时间**: 2026-04-21 23:00 左右
- **评测输入 checkpoint**: `checkpoints/baseline_only_grpo/global_step_280`
- **评测输出目录**: `eval_results/baseline_only_grpo_step280`
- **评测日志**: `baselines_b3_eval.log`

| Benchmark | Base Model | B1 Full SFT | B2 SFT→GRPO | B3 Only GRPO (step280) | Z-Guided (ours) |
|-----------|-----------|-------------|------------|------------------------|------------------|
| gsm8k | 40.0 | 73.6 | 78.5 | **82.5** | 77.1 |
| math | 47.4 | 47.9 | 51.6 | **66.7** | 49.1 |
| minerva_math | 8.5 | 15.4 | 17.3 | **29.8** | 16.9 |
| gaokao2023en | 34.0 | 41.8 | 43.4 | **51.4** | 42.6 |
| college_math | 28.4 | 33.8 | 36.6 | **42.5** | 24.4 |
| olympiadbench | 24.1 | 11.6 | 13.6 | **28.7** | 14.5 |

**B3 备注:** 以上结果来自中断前最近完整 checkpoint `global_step_280`，不是 435 步完整训练终点结果，但已可作为当前阶段的有效 baseline 结果。

### B4: Random Split SFT+RL 训练完成（step 105 保存时崩溃）
- **启动时间**: 2026-04-21 23:23:58
- **崩溃时间**: 2026-04-23 **03:04:34**（step 105 保存 checkpoint 时）
- **进度**: GRPO **104/105 step 梯度更新完成**，第 105 步保存阶段报错退出
- **失败原因**: 同 B3 类型的 torch 序列化错误
  ```
  RuntimeError: Worker failure:
    [enforce fail at inline_container.cc:626] . unexpected pos 448 vs 342
  ```
  触发点：Megatron `dist_checkpointing/strategies/filesystem_async.py:371`
- **配置**: 按与 Z-Guided 相同比例随机分桶，先 SFT 再 GRPO
- **训练日志**: `baselines_b4_train.log`

**Checkpoint 落盘情况** (实际路径 `/data/z_guided_checkpoints/baseline_random_grpo/`):

| Checkpoint | 时间 | 状态 |
|---|---|---|
| `global_step_20` | 04-22 13:10 | ✅ |
| `global_step_40` | 04-22 16:21 | ✅ |
| `global_step_60` | 04-22 19:35 | ✅ |
| `global_step_80` | 04-22 22:52 | ✅ |
| `global_step_100` | 04-23 02:14 | ✅ **latest safe** |
| `global_step_105` | 04-23 03:04 | ⚠️ 保存过程中崩溃，可能损坏 |

`latest_checkpointed_iteration.txt = 100`。**后续评测使用 `global_step_100`**。

**B4 GRPO 训练/验证指标（选关键点）:**

| step | critic/score | entropy | val gsm8k | val MATH |
|---|---|---|---|---|
| 0 | — | — | 0.836 | 0.481 |
| 19 | 0.534 | 0.613 | 0.931 | 0.481 |
| 44 | 0.580 | 0.595 | 0.914 | 0.556 |
| 59 | 0.595 | 0.590 | 0.931 | 0.583 |
| 69 | 0.611 | 0.587 | 0.922 | 0.583 |
| 79 | 0.611 | 0.597 | **0.922** | **0.593** ← peak |
| 84 | 0.627 | 0.576 | 0.914 | 0.565 |
| 89 | 0.606 | 0.578 | 0.914 | 0.574 |
| 94 | 0.628 | 0.576 | **0.931** | 0.556 |
| 99 | 0.626 | 0.605 | 0.922 | 0.565 |
| 104 | 0.625 | — | — | — |

**B4 训练总结:**
- 总耗时: **~27.7 h**（含每 20 步的 checkpoint IO）
- 完成有效训练步数: **104 / 105**
- critic/score/mean: 0.47 → **0.63**
- 熵 0.70 → 0.58，**未塌缩**
- **val MATH 峰值 0.593（step 79~80）**，step 100 附近 val MATH 0.565；val GSM8K 稳定 0.92+
- 已**超过** B2 最终（step 435: MATH 0.550 / GSM8K 0.904）和 Z-Guided 1轮（MATH 0.481）

> ⚠️ **重要信号**: B4 随机分桶在 val 上已超过 B2 和 Z-Guided 1 轮。如果 pass@1 评测也保持，Z-Guided 1 轮被**所有 baseline 压制**，round-2 必须能明显超过 B4 才有实验价值。

**B4 评测结果 (pass@1 accuracy %):**
- **评测完成时间**: 2026-04-23 22:39
- **评测 checkpoint**: `/data/z_guided_checkpoints/baseline_random_grpo/global_step_100`
- **评测输出目录**: `eval_results/baseline_random_grpo_step100/`
- **评测日志**: `baselines_b4_eval.log`

| Benchmark | Base Model | B1 Full SFT | B2 SFT→GRPO | B3 Only GRPO (step280) | **B4 Rand Split (step100)** | Z-Guided (ours) |
|-----------|-----------|-------------|------------|------------------------|---------------------------|------------------|
| gsm8k | 40.0 | 73.6 | 78.5 | **82.5** | 77.9 | 77.1 |
| math | 47.4 | 47.9 | 51.6 | **66.7** | 49.9 | 49.1 |
| minerva_math | 8.5 | 15.4 | 17.3 | **29.8** | 18.0 | 16.9 |
| gaokao2023en | 34.0 | 41.8 | 43.4 | **51.4** | 41.6 | 42.6 |
| college_math | 28.4 | 33.8 | 36.6 | **42.5** | 31.0 | 24.4 |
| olympiadbench | 24.1 | 11.6 | 13.6 | **28.7** | 13.9 | 14.5 |

**B4 vs Z-Guided 1轮 对比分析:**
- B4 全面微弱领先 Z-Guided 1轮：gsm8k +0.8、math +0.8、minerva +1.1、college_math +6.6
- gaokao2023en 略低 (41.6 vs 42.6，-1.0)，olympiad 接近 (13.9 vs 14.5)
- **结论：Z-Guided 1轮在分桶精细度上没能转化为优势，被简单随机分桶 baseline 拉平**
- **Round-2 的价值**：必须在多个 benchmark 上明显超过 B4（>2-3 pp）才能说明 Z-Guided 策略有效

**B4 vs B2/B3：**
- B4 (step100) 弱于 B2 SFT→GRPO (step435)：gsm8k -0.6，math -1.7
- B4 远弱于 B3 Only GRPO (step280)，但 B3 训练了更多步（280 vs 100）
- 注：B4 step 数仅为 B2/B3 的 ~1/4，后续若继续训练至 435 步，性能有望接近 B2

---

## 5. 当前阻塞问题

### ✅ antlr4-python3-runtime 版本冲突 (已修复)

**现象:** 运行 verl 训练时报错
```
Exception: Could not deserialize ATN with version 3 (expected 4).
```

**原因:** `antlr4-python3-runtime==4.13.2` 与 `omegaconf==2.3.0` 不兼容。omegaconf 2.3.0 需要 `antlr4-python3-runtime==4.9.*`。

**修复方法:** (已执行)
```bash
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
pip install antlr4-python3-runtime==4.9.3
```

> 注意：latex2sympy2 报兼容性警告但不影响训练。

### ✅ GRPO batch_size 对齐问题 (已修复)

### ✅ GRPO OOM (已修复)

**现象:** 第 19 步后 vLLM rollout 阶段 `torch.OutOfMemoryError`，GPU 0 上有另一进程占用 24 GB。

**修复:** 将 `gpu_memory_utilization` 从 0.6 降为 0.5，留更多显存余量。另外 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 与 vLLM 不兼容，已移除。

### ✅ Megatron checkpoint np.product 兼容性 (已修复)

**现象:** 第 20 步保存 checkpoint 时报 `AttributeError: module 'numpy' has no attribute 'product'`

**原因:** NumPy 2.x 移除了 `np.product`，Megatron Core 的 `dist_checkpointing` 仍在使用。

**修复:** 将以下 3 个文件中的 `np.product` 替换为 `np.prod`:
- `megatron/core/dist_checkpointing/validation.py`
- `megatron/core/dist_checkpointing/exchange_utils.py`
- `megatron/core/dist_checkpointing/mapping.py`

**现象:** `AssertionError: 3072 % 640 != 0`

**原因:** verl 内部将 `ppo_mini_batch_size` 乘以 `rollout.n` (128×5=640)，而原 `train_batch_size=512` 产生的实际 batch 不被 640 整除。

**修复:** 将 `data.train_batch_size` 从 512 改为 640 (= 128×5)，确保 batch 始终是 640 的整数倍。

---

## 6. 文件结构

```
/home/gwj_sdc/zyh/z_guided/
├── prepare_data.py              # Step 0: jsonl → parquet
├── compute_z_scores.py          # Step 1: 计算 Z 值
├── split_buckets.py             # Step 2: 按 Z 分桶
├── reward_fn.py                 # GRPO reward (数学正确性)
├── README.md                    # 项目说明
├── PROGRESS.md                  # 本文件
├── data/
│   ├── train_all.parquet        # 全量训练数据 (14,973)
│   ├── z_scores.parquet         # Z 值
│   ├── bucket_info.json         # 分桶阈值信息
│   ├── sft_learnable_train.parquet  # SFT 训练 (5,690)
│   ├── sft_learnable_val.parquet    # SFT 验证 (299)
│   ├── sft_easy_train.parquet       # Easy 样本 (4,268)
│   ├── sft_combined_train.parquet   # Learnable+Easy (9,958)
│   ├── grpo_hard_train.parquet      # GRPO 训练 (4,268)
│   ├── grpo_hard_val.parquet        # GRPO 验证 (224)
│   └── val_all.parquet              # 全桶验证 (747)
├── scripts/
│   ├── step0_prepare_data.sh
│   ├── step1_compute_z.sh
│   ├── step2_split_buckets.sh
│   ├── step3_sft_learnable.sh
│   ├── step4_grpo_hard.sh
│   ├── step5_eval.sh
│   ├── run_pipeline.sh
│   └── baselines/
│       ├── run_full_sft.sh
│       ├── run_only_grpo.sh
│       ├── run_sft_then_grpo.sh
│       └── run_random_split_sft_rl.sh
├── run_grpo_nohup.sh            # nohup 后台启动 GRPO 的包装脚本
├── run_baselines_nohup.sh       # baseline 逐阶段启动脚本 (b1_train/b1_eval/...)
├── grpo_train.log               # GRPO 训练实时日志
├── baselines_*.log              # baseline 各阶段日志
├── checkpoints/
│   ├── z_guided_sft_learnable/  # ✅ SFT checkpoint (global_step_50, 66)
│   ├── z_guided_grpo_hard/      # ✅ GRPO checkpoint (step 20,40,60,80,90)
│   ├── baseline_full_sft/       # ✅ B1 checkpoint (global_step_699)
│   ├── baseline_sft_then_grpo/  # ✅ B2 checkpoint (global_step_435)
│   ├── baseline_only_grpo/      # ⚠️ B3 中断于 step 299，可用 checkpoint 到 global_step_280
│   └── baseline_random_grpo/    # 🔄 B4 已启动，等待首个 checkpoint
├── run_eval_nohup.sh            # nohup 后台启动评测的包装脚本
├── eval.log                     # 评测日志
└── eval_results/
│   ├── base_qwen25_math_1.5b/   # ✅ Base model 评测结果
│   ├── z_guided_sft/            # ✅ SFT 评测结果
│   ├── z_guided_grpo_step90/    # ✅ GRPO 评测结果
│   ├── baseline_full_sft/       # ✅ B1 评测结果
│   ├── baseline_sft_then_grpo/  # ✅ B2 评测结果
│   └── baseline_only_grpo_step280/ # ✅ B3 step280 评测结果
```

---

## 7. Round-1 结果诊断与 Round-2 计划（2026-04-22 新增）

### 7.1 核心观察：一轮 Z-Guided 全面输给 Only GRPO

一轮 Z-Guided (SFT on Learnable → GRPO on Hard) 的最终结果在 **6/6** 个 benchmark 上都弱于 B3 Only GRPO（step 280 早停评测），在 5/6 个 benchmark 上弱于 B2 SFT→GRPO。

| Benchmark | Base | Z-Guided (1轮) | B2 SFT→GRPO | B3 Only GRPO | **Z − B3** |
|---|---|---|---|---|---|
| gsm8k | 40.0 | 77.1 | 78.5 | **82.5** | −5.4 |
| math | 47.4 | 49.1 | 51.6 | **66.7** | **−17.6** |
| minerva_math | 8.5 | 16.9 | 17.3 | **29.8** | −12.9 |
| gaokao2023en | 34.0 | 42.6 | 43.4 | **51.4** | −8.8 |
| college_math | 28.4 | 24.4 | 36.6 | **42.5** | **−18.1** |
| olympiadbench | 24.1 | 14.5 | 13.6 | **28.7** | −14.2 |

### 7.2 根因分析

1. **SFT 压扁输出分布、削弱探索**
   - Base MATH=47.4，SFT on Learnable 后 MATH=48.0，几乎无增益
   - GRPO 初始 `entropy≈0.52`（远低于 base 起点），后续 RL 只能在压扁后的分布上做边际改进

2. **RL 可用数据被砍到 28.5%**
   - B3 Only GRPO：14,973 全量 × 15 epoch
   - Z-Guided GRPO：仅 4,268 Hard × 15 epoch，90 步饱和
   - 真正能出梯度的"边界样本"（50%~90% 正确率）几乎全在 Learnable 桶，**但 Learnable 被分去做 SFT 了**，没参与 RL

3. **Hard 桶对 MATH 严重欠采样**
   - Z 分布极度右偏（mean=113225 vs median=9046），P70=67563 门槛过高
   - Hard 几乎全是模型完全不会的 MATH 难题，reward=0 占比极高
   - 日志：`MATH reward` 在 step 5~20 一直 0.000，到 step 60 才跳到 0.333

4. **Easy 桶（30% 数据）完全没用**
   - `sft_easy_train.parquet` 和 `sft_combined_train.parquet` 都已生成但未被 step3/step4 使用
   - 等于直接丢掉了 1/3 的数据

### 7.3 Round-2 计划（迭代 Z-Guided）

**核心直觉:** 一轮训练后模型能力已改变，**Z 分布也随之变化**。原先的 Hard 很多变成 Learnable（RL 见效），原 Easy 保持 Easy，真正的"新前沿难点"才是二轮应该 RL 的对象。

#### 方案 A：保守版（重算 Z，换头继续同流程）
1. 用 **round-1 GRPO checkpoint `z_guided_grpo_hard_hf/global_step_90`** 作为新 Z-scorer，对全部 14,973 样本重算 Z
2. 按相同 P30/P70 重新分桶 → `data/round2/`
3. SFT on 新 Learnable（从 round-1 GRPO ckpt 继续）
4. GRPO on 新 Hard（从 round-2 SFT ckpt 继续）

对应脚本：`scripts/round2/step1b_compute_z_r2.sh`、`step2b_split_buckets_r2.sh`、`step3b_sft_r2.sh`、`step4b_grpo_r2.sh`

#### 方案 B：激进版（修桶策略，合并数据）—— 也同时作为 ablation
一轮问题不在"分桶"而在"分桶后只用一部分数据"：

| 阶段 | 数据 | 方法 |
|---|---|---|
| SFT | Easy + Learnable（9,958 = `sft_combined_train`） | 补回 30% 被丢掉的数据 |
| GRPO | Learnable + Hard（10,481） | 把最能出梯度的 Learnable 丢进 RL |

SFT 和 GRPO 在 Learnable 上重叠：先教会模板，再用 RL 提纯正确率。这正是 B2 SFT→GRPO 打赢一轮 Z-Guided 的原因（两步都在全量上做）。

对应脚本：`scripts/baselines/run_zguided_wide_grpo.sh`

#### 方案 C：多轮 Self-paced（长期路线）
```
for round in 1..N:
    Z_t = compute_Z(model_t, all_data)
    learnable_t, hard_t = split_by_percentile(Z_t)
    model_t = SFT(model_t, learnable_t, small_epochs=1)
    model_t = GRPO(model_t, hard_t ∪ boundary_t)
```
停止条件：Z 分布稳定 or 验证 reward 不再上升。

### 7.4 Z 分布迁移分析（诊断脚本）

为了量化 round-1 训练对样本难度的改变，准备了 `analyze_z_shift.py`：
- 对比 `z_scores.parquet`（base）vs `z_scores_r2.parquet`（round-1 模型）
- 输出：桶迁移矩阵（Easy/Learnable/Hard 的 3×3 转移表）、Z_ratio / Z_diff 的变化、数据集维度的均值对比
- 这是论文 / 实验报告里最值钱的图

---

## 9. Round-2 迭代 Z-Guided 训练

### 9.1 动机

Round-1 Z-Guided 被 B4（随机分桶 baseline）拉平，核心问题在于 **Z 分布是静态的**：用 base model 算出的分桶在训练结束后已过时。Round-2 用 Round-1 GRPO 模型重算 Z，让分桶反映模型当前能力边界。

### 9.2 各步骤状态

| 步骤 | 内容 | 状态 |
|------|------|------|
| Step 1b | 用 `z_guided_grpo_hard_hf/global_step_90` 重算全量 Z → `data/round2/z_scores_r2.parquet` | ✅ 完成 |
| Step 2b | 按 Round-2 Z 重新分桶 → `data/round2/` | ✅ 完成 |
| Step 3b | SFT on Round-2 Learnable（从 round-1 GRPO ckpt 继续）| ✅ 完成（`checkpoints/z_guided_sft_learnable_r2/global_step_22`） |
| Step 4b | GRPO on Round-2 Hard（从 round-2 SFT ckpt 继续）| 🔄 **运行中 70/105 步** |

**Step 4b 启动参数（关键修复）:**
- 首次启动时 checkpoint 保存路径在 `/dev/sda`，`[Errno 5] Input/output error`（同 B3 问题），step 20 时崩溃
- 修复：保存路径改为 `/data/z_guided_checkpoints/z_guided_grpo_hard_r2/`，`save_freq` 从 20 → 40
- 重启后正常运行，已保存 `global_step_40`

### 9.3 Round-2 GRPO 训练指标

**启动时间:** 2026-04-24 08:27（修复后重启）  
**日志:** `round2_grpo_train.log`  
**Init model:** `checkpoints/z_guided_sft_learnable_r2/global_step_22`  
**Checkpoint 路径:** `/data/z_guided_checkpoints/z_guided_grpo_hard_r2/`

| Step | Epoch | val GSM8K | val MATH | critic/score |
|------|-------|-----------|----------|--------------|
| 0 (init) | — | 0.833 | 0.437 | — |
| 5 | 1 | 0.817 | 0.456 | ~0.54 |
| 20 | 3 | 0.842 | 0.437 | ~0.55 |
| 40 | 7 | **0.850** | 0.408 | ~0.55 |
| 55 | 9 | 0.833 | 0.408 | ~0.55 |
| 60 | 10 | 0.825 | 0.398 | ~0.55 |
| **70** | **11** | 0.833 | 0.408 | **~0.55** ← 当前 |

**训练观察:**
- val GSM8K 在 step 40 达到峰值 0.850，之后稳定在 0.825~0.833
- val MATH 从 0.437 小幅下滑至 0.398~0.408（Hard 桶与 MATH 验证集分布差异导致）
- critic/score 稳定在 0.55，训练正常完成（90/90 步，13h49m）

### 9.4 Round-2 评测结果（pass@1 %）

**评测时间:** 2026-04-25 至 2026-04-27  
**评测 checkpoint:** `/data/z_guided_checkpoints/z_guided_grpo_hard_r2/global_step_90`  
**评测输出:** `eval_results/z_guided_grpo_r2_step90/`

| Benchmark | Base | B4 Rand Split | R1 Z-Guided | **R2 Z-Guided** | R2 vs R1 | R2 vs B4 |
|-----------|:----:|:-------------:|:-----------:|:---------------:|:--------:|:---------:|
| gsm8k | 40.0 | 77.9 | 77.1 | **78.2** | +1.1 | +0.3 |
| math | 47.4 | 49.9 | 49.1 | **49.9** | +0.8 | = |
| minerva_math | 8.5 | 18.0 | 16.9 | **12.5** | -4.4 ⬇ | -5.5 ⬇ |
| gaokao2023en | 34.0 | 41.6 | 42.6 | **40.3** | -2.3 ⬇ | -1.3 ⬇ |
| college_math | 28.4 | 31.0 | 24.4 | **30.0** | +5.6 | -1.0 |
| olympiadbench | 24.1 | 13.9 | 14.5 | **13.9** | -0.6 | = |

**结论与分析：**
- **Round-2 没有达到预期效果**：OOD benchmark（minerva_math、gaokao2023en）全面退步
- minerva_math 跌幅最大：16.9 → 12.5（**-4.4 pp**），甚至低于 Round-1 的水平
- GSM8K/MATH in-distribution 略有改善（+1.1/+0.8），但 OOD 泛化能力下降
- 与 B4（随机分桶）相比，Round-2 无明显优势，minerva_math 差 5.5 pp
- **可能原因：**
  1. Round-2 Hard 桶的分布与 OOD benchmark 差异更大（二次筛选后 Hard 样本更极端）
  2. Round-2 SFT 阶段（on Learnable）导致轻微遗忘，没有充分弥补
  3. 训练总 step 数（90 steps GRPO）相比 B3（280 steps）仍然偏少
- **迭代 Z-Guided 策略在本实验设置下未能验证有效性**，方案 B（wider GRPO）可能是更好的方向

---

## 8. 下一步行动

1. ~~**修复环境**: `pip install antlr4-python3-runtime==4.9.3`~~ ✅
2. ~~**运行 Step 3**: SFT on Learnable~~ ✅ (val_loss=0.573)
3. ~~**运行 Step 4**: GRPO on Hard~~ ✅ (GSM8K 0.864, Score/mean 0.775)
4. ~~**运行 Step 5**: 评测 SFT 和 GRPO checkpoint~~ ✅
5. ~~**运行 B1 Baseline**: Full SFT~~ ✅ (gsm8k=73.6, math=47.9)
6. ~~**运行 B2 Baseline**: SFT→GRPO~~ ✅
7. ~~**运行 B3 Baseline**: Only GRPO~~ ✅ (`global_step_280` 评测完成，训练于 step 299 中断)
8. ~~**运行 B4 Baseline**: Random Split SFT+RL~~ ✅ 评测完成 (gsm8k=77.9, math=49.9)
9. ~~**Round-2 方案 A**: 重算 Z → 重新分桶 → SFT → GRPO~~ ✅ 评测完成 (gsm8k=78.2, math=49.9，OOD 退步)
10. ~~**Round-2 评测**: Step 4b 完成后对最终 checkpoint 做 6 benchmark pass@1~~ ✅
11. **Z 分布迁移分析**: 运行 `analyze_z_shift.py`，画桶转移矩阵
12. **方案 B ablation**: `run_zguided_wide_grpo.sh`（SFT on Easy+Learnable, GRPO on Learnable+Hard）
13. **汇总结果**: 对比各方法在 gsm8k/math/OOD benchmark 上的 pass@1
14. ~~**自蒸馏 Hint 实验 Step1**~~: ✅ 数据准备完成 (5300题, train=5035, val=265)
15. **自蒸馏 Hint 实验 Step2**: 🔄 推理中 (GPU3, batch=64, 第3次启动稳定运行, `logs/hint_sd_step2.log`)
16. **自蒸馏 Hint 实验 Step3→SFT→Eval**: ⏳ 待 Step2 完成后运行

---

## 自蒸馏实验（Self-Distillation Validation）

**数据集**: NuminaMath-Cot-Distillation-100K（5400条分层采样）
**Base 模型**: Qwen2.5-Math-1.5B
**对比**:
- **Expert SFT**: 直接在教师 CoT 上做 SFT（5130 train / 270 val）
- **Self-distill SFT**: 1.5B 模型看到题目+专家CoT提示后自行生成解题过程，过滤后做 SFT（4331 train / 223 val，过滤率 84.4%）

### 评测结果（pass@1 %）

| Benchmark | Base | Expert SFT | Self-distill SFT | Δ (SD - Expert) |
|-----------|------|-----------|-----------------|-----------------|
| gsm8k | 40.0 | **84.1** | 82.0 | -2.1 |
| math | 47.4 | **74.5** | 71.7 | -2.8 |
| minerva_math | 8.5 | **37.9** | 20.6 | **-17.3** |
| gaokao2023en | 34.0 | **63.9** | 60.5 | -3.4 |
| college_math | 28.4 | **45.3** | 44.6 | -0.7 |
| olympiadbench | 24.1 | **35.6** | 29.6 | -6.0 |

### 结论
Expert SFT 在全部 6 个基准均优于 Self-distill SFT。
minerva_math 差距最大（-17.3%），Self-distill 有 25% 空回答，说明 1.5B 模型对复杂问题重述能力不足。
对于小模型，直接学习专家 CoT 优于先让模型自行重述再学习，自蒸馏引入了噪声（尤其难题）。

### Checkpoints
- Expert SFT: `checkpoints/numina_expert_sft/global_step_60`
- Self-distill SFT: `checkpoints/numina_selfdistill_sft/global_step_48`

---

## 自蒸馏实验 Round-2：Rejection Sampling（公平对照）

**动机**：Round-1 自蒸馏训练数据中 ~72% 答案错误，噪声是主因而非假说本身有误。
**修正方案**：n=5 + temperature=0.9 生成多条候选，用 math_verify 严格过滤，每题取一条正确响应；
同时输出 matched expert 数据（完全相同题目集），实现公平对照。

**数据**：5132题 → 3221题（62.8%）有至少一条正确响应，两组 train=3221 / val=168 完全对齐
**响应正确率**：10307/25660 = 40.2%（5条中平均约2条正确）
**训练 val loss**：Expert Matched=0.467，SD RS=**0.204**（on-policy 分布优势体现）

### 评测结果（pass@1 %）

| Benchmark | Expert SFT (5130) | Expert Matched (3221) | SD RS SFT (3221) | Δ (SD-RS − Expert Matched) |
|-----------|:-----------------:|:---------------------:|:----------------:|:--------------------------:|
| gsm8k | 84.1 | 82.5 | 69.4 (196 empty) | -13.1 |
| math | 74.5 | 66.6 | **69.1** (303 empty) | +2.5 |
| minerva_math | 37.9 | 29.8 | 28.7 (33 empty) | -1.1 |
| gaokao2023en | 63.9 | 56.9 | 54.8 (29 empty) | -2.1 |
| college_math | 45.3 | 41.3 | **44.2** (97 empty) | +2.9 |
| olympiadbench | 35.6 | 27.9 | **28.7** (83 empty) | +0.8 |

### 结论
- 严格过滤后，SD RS 在 math/college_math/olympiad 上与 Expert Matched 基本持平甚至略好，假说部分成立。
- gsm8k 差距（-13.1）主要由 **empty response（14.9%）** 造成，而非模型能力退步。
- SD RS 模型存在"写完推理但不输出 \\boxed{} 结束"的风格问题，推测与训练数据来自"有 hint 引导的生成"风格有关。
- **核心发现**：在同等数据量下，正确的 on-policy 自蒸馏数据在难题上不逊于专家 CoT，但需解决输出格式一致性问题。

### Checkpoints（Round-2）
- Expert Matched SFT: `checkpoints/numina_expert_matched_sft/global_step_36`
- Self-distill RS SFT: `checkpoints/numina_selfdistill_rs_sft/global_step_36`

---

## 自蒸馏实验 Round-3/4：继续修复 empty response

### R3（expert CoT → system message，user = 标准格式）
- empty 率：**85-96%**（远比 R2 更差）
- 原因：Qwen2.5-Math-1.5B base 模型对 system message 处理不稳定，**11.8% 的响应直接把 system message 内容吐进了 response**；且模型隐式学会依赖 system 中的专家解答，测试时无 expert CoT → 输出崩溃

### R4（去掉所有 hint，纯 rejection sampling，temp=0.9，n=5）
| Benchmark | Expert Matched | SD RS R4 | empty% |
|-----------|:-:|:-:|:-:|
| gsm8k | 81.9% | 50.8% | 32.8% |
| math | 65.7% | 49.5% | 19.8% |
| minerva | 26.5% | 9.6% | 54.0% |
| gaokao | 55.1% | 36.4% | 32.7% |
| college_math | 41.3% | 27.5% | 36.2% |
| olympiad | 25.2% | 24.7% | 10.8% |

- 原因：**81.2% 的自生成训练响应包含 Python 代码**
  - base 模型 (Qwen2.5-Math-1.5B) 在高温下解数学题喜欢写代码"验证"
  - 代码在测试时不执行 → 大量 empty response
  - 示例：gsm8k 简单除法题，模型也写 `import math` 代码来算 `60/15`

---

## 自蒸馏机制详解（当前 R5 版本流程）

### 实质：Rejection Sampling Fine-Tuning（不是真正的自蒸馏）

原始意图是"让模型看 expert CoT hint → 生成自己风格的解 → 训练"（true self-distillation），
但经过 4 轮失败后，expert CoT hint 被完全移除，当前做法等同于 **ReST / STaR**：
模型自己尝试解题 → 保留正确的 → 在正确解上 SFT。

### 流程细节

**Step 1** (`step1_prepare_data.py`):
- 从 NuminaMath-100K 按 source 分层采样 5400 题
- Expert SFT 数据：`question → teacher_cot`（数据集自带的 teacher 蒸馏答案，共 8 条随机取 1）
- Self-distill prompt：只有 question，格式与评测完全一致：
  `{question} Let's think step by step and output the final answer within \boxed{}.`

**Step 2** (`step2_run_inference.py`):
- 用 vLLM 加载 Qwen2.5-Math-1.5B **base 模型**
- `apply_chat_template([{"role":"user", "content": question}], add_generation_prompt=True)`
- 生成 n_samples 条响应（rejection sampling 模式）

**Step 3** (`step3_build_sft_data.py`):
- 过滤条件：① 有 `\boxed{}` ② math_verify 正确 ③ 无 Python 代码（R5 新增）
- 每题随机选 1 条通过过滤的响应
- 同时输出 matched expert SFT（同一批题的 teacher_cot）

### 4 轮 prompt 设计教训

| 版本 | Inference prompt | empty% | 原因 |
|------|-----------------|--------|------|
| R1 | system=tutor hint, user=question+expert_cot | ~15% | 72% 数据答案错 |
| R2 | system=tutor hint, user=标准格式 | ~15% | 模型隐性依赖 system |
| R3 | system=expert_cot, user=标准格式 | **85-96%** | base 模型 system 泄漏 |
| R4 | user=标准格式（无 hint） | 10-54% | 81% 响应用 Python 代码 |
| **R5** | user=标准格式，temp=0.4，n=8，过滤代码 | 待验证 | 低温减少代码生成 |

### R5 当前状态（进行中）
- 推理：temp=0.4, n=8, 无 hint（已启动，`logs/selfdistill_step2_rs5.log`）
- 过滤：新增代码过滤（`--no_code` 默认开启）
- R4 代码过滤后估计保留：~2760 题（53.8%），R5 低温预期更高

### Checkpoints（Round-3/4）
- Expert Matched R3: `checkpoints/numina_expert_matched_sft/global_step_39`
- SD RS R3: `checkpoints/numina_selfdistill_rs_sft/global_step_39`
- Expert Matched R4: `checkpoints/numina_expert_matched_sft/global_step_36`
- SD RS R4: `checkpoints/numina_selfdistill_rs_sft/global_step_36`
---

## 自蒸馏实验 Round-5（Hint-based 真·自蒸馏）

> 最后更新: 2026-05-06

### 动机

R1~R4 做的是纯 rejection sampling（模型自己盲猜），与"自蒸馏"假说（模型看到专家解答后转述）无关。
本轮回归原始假说，修复 prompt 设计，用 **few-shot 引导格式** 让模型看到专家 CoT 后在 assistant turn 生成自己的解答。

**假说**：SFT 在"模型自己转述的正确解"上，比直接 SFT 在专家 CoT 上更容易拟合（on-policy advantage）。

### 实验设计

**Prompt 格式（关键改动）：**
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
- 专家 CoT 在 **user 消息** 里 → 模型必须在 assistant 消息生成自己的解，无法直接抄写
- 训练时 prompt 只有标准格式（无 hint），评测时同样无 hint → 无分布泄漏

**严格控制变量：**
- **SD 组**：`selfdistill_hint_rs_sft_train.parquet` — 模型自己生成的正确解答
- **Expert 组**：`expert_hint_matched_sft_train.parquet` — **完全相同题目**对应的专家 CoT
- 两组题目集合 100% 对齐，数量相同

**采样策略（偏重中等难度）：**

| source | 数量 | 原因 |
|--------|------|------|
| cn_k12 | 1500 | 中等难度，hint 下成功率高 |
| orca_math | 900 | 应用题，中等 |
| synthetic_math | 800 | 混合难度 |
| olympiads | 500 | 较难，保留部分覆盖 |
| synthetic_amc | 500 | 中难竞赛题 |
| math | 400 | 中等，与 MATH benchmark 同域 |
| aops_forum | 300 | 较难 |
| gsm8k | 300 | 简单，in-domain |
| amc_aime | 100 | 极难，少量 |
| **合计** | **5300** | train=5035, val=265 |

采样参数：`n_samples=12, temperature=0.6`（有 hint 引导，低温；多采样保证数据量）

### 各步骤状态

| 步骤 | 内容 | 状态 |
|------|------|------|
| Step 1 | `step1_prepare_data_hint.py` → `data/numina_hint/` | ✅ 完成 (5300题, train=5035, val=265) |
| Step 2 | vLLM 推理 (n=12, temp=0.6, GPU3 A6000, batch=64) | ✅ 完成 (5月7日 00:40) |
| Step 3 | 过滤+对齐 → SD/Expert parquet | ✅ 完成 (train=2696/5035=53.5%, val=147/265=55.5%, correct_rate=18%) |
| Expert SFT | SFT on `expert_hint_matched_sft_train.parquet` | ✅ 完成 (val_loss=0.1139, ckpt: `numina_hint_expert_sft/global_step_30`) |
| SD SFT | SFT on `selfdistill_hint_rs_sft_train.parquet` | ✅ 完成 (val_loss=0.0894, ckpt: `numina_hint_sd_sft/global_step_30`) |
| Eval | 6 benchmark pass@1 对比 | ✅ 完成 (5月7日 21:18) |

### Step2 排障记录

| 尝试 | 问题 | 修复 |
|------|------|------|
| 第1次 (5月4日) | `No available memory for KV cache`，GPU 0/1/2 均占满 | 切换到空闲 GPU3 |
| 第2次 (5月4日) | `ValueError: max_model_len(8192) > max_position_embeddings(4096)` | 放弃扩 context，改为在 `build_prompt_strings` 内截断超长 prompt |
| 第3次 (5月4日夜) | 进程挂死 44h，batch_size=512 × n_samples=12 = 6144 序列导致 vLLM 调度死锁 | 改 `batch_size=64` |
| 第3次续 (5月6日) | `OSError: [Errno 5] Input/output error` in `os.getcwd()` (conda 激活失败) | 脚本开头加 `cd /home/gwj_sdc/zyh` 再激活 |
| **当前 (5月6日)** | ✅ 正常运行，58/5035 条 prompt 因超长被截断（1.2%）| — |

### 脚本
```bash
bash scripts/selfdistill/run_hint_sd_pipeline.sh step3
bash scripts/selfdistill/run_hint_sd_pipeline.sh expert_sft
bash scripts/selfdistill/run_hint_sd_pipeline.sh sd_sft
bash scripts/selfdistill/run_hint_sd_pipeline.sh expert_eval
bash scripts/selfdistill/run_hint_sd_pipeline.sh sd_eval
```

### 数据路径
- 原始: `data/numina_hint/sampled_raw.parquet`
- Hint prompts: `data/numina_hint/selfdistill_hint_prompts_{train,val}.jsonl`
- 推理结果: `data/numina_hint/selfdistill_hint_responses_rs_{train,val}.jsonl`
- SD SFT: `data/numina_hint/selfdistill_hint_rs_sft_{train,val}.parquet`
- Expert matched: `data/numina_hint/expert_hint_matched_sft_{train,val}.parquet`
- Checkpoints: `checkpoints/numina_hint_{expert,sd}_sft/`

### 实验结果（Round-5 最终）

| Benchmark | Base | Expert SFT | SD SFT | SD-Expert |
|-----------|------|-----------|--------|-----------|
| gsm8k | 40.0 | **82.7** | 81.8 | -0.9 |
| math | 47.4 | **74.4** | 74.0 | -0.4 |
| minerva_math | 8.5 | **34.9** | 26.8 | **-8.1** ⬇ |
| gaokao2023en | 34.0 | **61.8** | 59.7 | -2.1 |
| college_math | 28.4 | **44.8** | 43.8 | -1.0 |
| olympiadbench | 24.1 | 33.8 | **34.2** | +0.4 |
| **均值** | 30.4 | **55.4** | 53.4 | **-2.0** |
| val loss | — | 0.1139 | **0.0894** | SD低21.5% |
| empty responses | — | ~5 | **~137** | SD不稳定 ⬆ |

### 结论与分析

**假说未被验证**：SD SFT 的 val loss 显著低于 Expert SFT（0.089 vs 0.114），说明模型在自己转述的 CoT 上确实更容易"拟合"——但这一拟合优势**未能转化为更好的泛化性能**，反而在 5/6 benchmark 上低于 Expert SFT。

**可能原因分析**：
1. **分布质量差异**：模型在 hint 引导下生成的解答虽然正确，但风格可能更简洁/不完整（因模型能力有限），SFT 在此类解上会让模型学到"偷懒"写法，降低在难题上的表现
2. **Empty responses 显著增多**（SD: ~137 vs Expert: ~5），说明 SD SFT 后模型的输出格式稳定性变差，可能是因为训练数据的 CoT 风格更接近模型原始的"不完整"输出模式
3. **Loss 误导**：更低的 val loss 反映更好的拟合，但拟合的是"模型自己的不完整风格"，而不是真正的数学推理能力；Expert CoT 虽然 loss 更高（harder to fit），但蕴含的推理质量更高
4. **OOD 下差距最大**（minerva_math -8.1）：高质量专家 CoT 的价值在难题上体现更明显

**结论**：在数学推理任务上，"on-policy style advantage"（模型自身风格更容易拟合）不如"data quality advantage"（专家 CoT 质量更高）重要。自蒸馏在这个设置下未能带来收益。

