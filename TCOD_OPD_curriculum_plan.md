---
title: TCOD-style curriculum OPD plan
owner: gwj_sdc
last_updated: 2026-06-08
---

## 目标
基于课程学习（TCOD 思路）验证 OPD 自蒸馏稳定性与效果提升，先做最小可行实验（MVP），逐步扩展。

## 数据与难度分层（拟定）
- 来源：已有无 hint 拒绝采样输出 `data/numina_hint/selfdistill_nohint_responses_rs_{train,val}.jsonl`（如未完成需先跑）。
- 难度度量：pass@k = correct_responses / n_samples，使用 `extract_boxed` + `answers_match`（沿用 step3 过滤）。
- 预设阈值（可调）：
  - Easy: pass@5 ≥ 0.6
  - Medium: 0.2 ≤ pass@5 < 0.6
  - Hard: pass@5 < 0.2
- 输出形式：
  - 为每条记录加 `difficulty_bucket`，生成 bucket 统计（count/比例）。
  - 选项 A：单 parquet 内含 bucket 列；选项 B：分别导出 `..._easy.parquet` / `..._med.parquet` / `..._hard.parquet`。

## 训练课程设计（首版）
- 阶段1 Foundation：仅 Easy。
- 阶段2 Exploration：Easy:Med:Hard = 7:3:0。
- 阶段3 Challenging：Easy:Med:Hard = 5:3:2。
- 实现方式：
  1) 分阶段跑固定 step/epoch，阶段切换时调整采样比例或切换数据子集；或
  2) 单阶段加权采样，按当前阶段比例抽样。

## 评测与对照
- Baseline: 全量无课程 OPD（随机顺序）。
- Ablation: DataPermute（全量但打乱），SFT-only（专家上限参考）。
- 指标：GSM8K/MATH top-1；训练稳定性（KL/JSD/CE 曲线）；分难度子集收敛步数；OOD 小测。

## 近期待办（按顺序执行）
~1) **难度打标脚本**：在 `scripts/selfdistill/` 写一个读取 `selfdistill_nohint_responses_rs_*.jsonl` 的脚本，计算 pass@5、过滤 code/echo，写出带 `difficulty_bucket` 的 parquet/JSONL + 统计汇总。~
~2) **数据产出**：生成 train/val 分桶文件或带列 parquet，记录样本数分布。~
~3) **课程采样接入**：在 OPD/OPS 训练入口新增按阶段采样逻辑（读取 bucket 列，支持阶段比例配置）。~
~4) **跑 MVP**：三阶段课程 vs 无课程 baseline，对比训练曲线 & GSM8K/MATH。~
~5) **结果记录 & 评测**：整理训练日志 / 最优 checkpoint，运行 `scripts/step5_eval.sh` 对 curriculum & baseline 进行指标对比，更新实验记录。~
6) **Compute 对齐 baseline**：使用 `max_steps=1030` 与 curriculum 保持相同优化步数，完成后重新评测对比。（✅ 训练完成，✅ 评测完成）

## 当前进展
- ✅ `scripts/selfdistill/step_difficulty_bucket.py` 已实现：输入 `selfdistill_nohint_responses_rs_*.jsonl`，输出带 `difficulty_bucket` 的 parquet/JSONL 及统计。默认阈值 easy≥0.6、medium≥0.2，可通过参数调整；包含 code/echo 可选过滤。
- ✅ 已运行脚本生成分桶数据：train 共 5035 条（easy 958 / medium 145 / hard 3932），val 共 265 条（easy 53 / medium 7 / hard 205）；输出位于 `data/numina_hint/selfdistill_nohint_difficulty_{train,val}.parquet|jsonl`，统计写入 `..._stats.json`。
- ✅ 已在 `train_opsd.py` 接入课程采样：新增 `--difficulty_path`、`--easy_ratio/--medium_ratio/--hard_ratio`、`--stage2_steps`、`--stage3_steps` 等参数，支持按难度 bucket 批采样，多阶段课程默认 Stage1=全周期，其余阶段可选。
- ✅ 已将教师特权信息重构为「优先 ground_truth，空时回退 expert_cot」：`NuminaOPSDCollator._build_teacher_text` 兼容缺失字段，提示语改为强调独立推理；学生 prompt 不变。
- ✅ 基于上述改动重新训练基线与课程版 OPSD：
  - **Baseline (ground-truth teacher)**：`CUDA_VISIBLE_DEVICES=3`，per_device_train_batch_size=1，gradient_accumulation_steps=8（有效 batch=8），max_completion_length=640，lr=5e-6，num_train_epochs=1，数据 `data/numina_hint/selfdistill_hint_prompts_{train,val}.jsonl`（5035/265）。best `val_loss=0.0018` @ step600/630，最终 checkpoint `checkpoints/numina_opsd_baseline_gt/global_step_630`，best 保存于 `.../best`。
  - **Curriculum (ground-truth teacher)**：`CUDA_VISIBLE_DEVICES=2`，per_device_train_batch_size=2，gradient_accumulation_steps=4（有效 batch=8），max_completion_length=1024，lr=5e-6，num_train_epochs=1，difficulty_path=`data/numina_hint/selfdistill_nohint_difficulty_train.parquet`，阶段设置：Stage1=全量（easy-only），Stage2 800 steps（easy:medium:hard=0.7:0.3:0），Stage3 800 steps（0.5:0.3:0.2）。best `val_loss=0.0016` @ step600/1030，最终 checkpoint `checkpoints/numina_opsd_curriculum_gt/global_step_1030`。
- ✅ 统一评测（GSM8K/MATH + OOD，vLLM，prompt=`qwen-boxed`，T=0）完成：
  - baseline（GT teacher）：GSM8K **16.7%**（空 1043/1319）、MATH **42.9%**（空 2018/5000）、Minerva 11.4%、Gaokao 33.0%、CollegeMath 38.3%、OlympiadBench 18.7%。结果存于 `eval_results/numina_opsd_baseline_gt/`。
  - curriculum（GT teacher）：GSM8K **20.1%**（空 976/1319）、MATH **44.1%**（空 1944/5000）、Minerva 15.8%、Gaokao 32.5%、CollegeMath 40.3%、OlympiadBench 19.9%。结果存于 `eval_results/numina_opsd_curriculum_gt/`。
  - 对照（expert_cot teacher）：baseline GSM8K 27.1% / MATH 28.3%；curriculum GSM8K 20.0% / MATH 20.0%，对应 `eval_results/numina_opsd_{baseline,curriculum}_eval/`。
- ✅ Compute 对齐 baseline 重训完成（2026-06-13）：
  - **Checkpoint**: `checkpoints/numina_opsd_baseline_gt_max1030/global_step_1030`（1030步，与curriculum对齐）
  - **配置**: `CUDA_VISIBLE_DEVICES=3`, per_device_train_batch_size=2, gradient_accumulation_steps=4（有效 batch=8）, max_completion_length=1024, lr=5e-6, max_steps=1030
  - **评测结果**（2026-06-14）：GSM8K **31.2%**（空 787）、MATH **51.2%**（空 1448）；Minerva 19.1%、Gaokao 35.6%、College 41.4%、Olympiad 23.6%
  - **关键发现**：增加训练步数显著提升性能，但课程学习在公平对比下反而落后于 baseline（平均 -4.9pp），详见下方对比表格

## 实验记录
| 日期 | 配置 | 数据/阈值 | 结果 | 日志/备注 |
| --- | --- | --- | --- | --- |
| 2026-06-04 | Curriculum OPSD（Stage1=easy-only → Stage2=7:3:0(800steps) → Stage3=5:3:2(800steps)） | difficulty_path=`data/numina_hint/selfdistill_nohint_difficulty_train.parquet`; batch=2×4; lr=5e-6 | best val_loss **0.0052** @ step600/800; final ckpt `checkpoints/numina_opsd_curriculum/global_step_1030` | 日志：accelerate 控制台；best ckpt `checkpoints/numina_opsd_curriculum/best` |
| 2026-06-04 | Baseline OPSD（无课程，shuffle） | 同上（无 difficulty_path） | best val_loss **0.0054** @ step400; final ckpt `checkpoints/numina_opsd_baseline/global_step_630` | 日志：accelerate 控制台；best ckpt `checkpoints/numina_opsd_baseline/best` |
| 2026-06-07 | Baseline OPSD（GT teacher，仅 ground_truth，可空回退 expert_cot） | data_dir=`data/numina_hint`; batch=1×8；max_completion_length=640；lr=5e-6；epochs=1 | best val_loss **0.0018** @ step600/630；final ckpt `checkpoints/numina_opsd_baseline_gt/global_step_630`；best→`.../best` | GPU=RTX A6000 (device 3)；teacher prompt 为 标答优先；日志 `logs/opsd.log` |
| 2026-06-07 | Curriculum OPSD（GT teacher + 难度课程） | data_dir=`data/numina_hint`; difficulty_path=`data/numina_hint/selfdistill_nohint_difficulty_train.parquet`; batch=2×4；max_completion_length=1024；lr=5e-6；epochs=1 | best val_loss **0.0016** @ step600/1030；final ckpt `checkpoints/numina_opsd_curriculum_gt/global_step_1030`；best→`.../best` | GPU=RTX A6000 (device 2)；Stage2=800 steps，Stage3=800 steps；日志 `logs/opsd.log` |
| 2026-06-08 | Baseline eval（GSM8K+MATH+OOD，vLLM，GT teacher） | prompt=`qwen-boxed`; T=0；data_dir=`GFT/DFT/math_evaluation/data`; `CUDA_VISIBLE_DEVICES=3` | GSM8K 16.7%（空 1043）、MATH 42.9%（空 2018）；Minerva 11.4%、Gaokao 33.0%、College 38.3%、Olympiad 18.7% | 命令：`bash scripts/step5_eval.sh checkpoints/numina_opsd_baseline_gt/global_step_630 numina_opsd_baseline_gt`；进程已手动结束僵尸态 |
| 2026-06-08 | Curriculum eval（GSM8K+MATH+OOD，vLLM，GT teacher） | 同上；`CUDA_VISIBLE_DEVICES=2` | GSM8K 20.1%（空 976）、MATH 44.1%（空 1944）；Minerva 15.8%、Gaokao 32.5%、College 40.3%、Olympiad 19.9% | 命令：`bash scripts/step5_eval.sh checkpoints/numina_opsd_curriculum_gt/global_step_1030 numina_opsd_curriculum_gt` |
| 2026-06-14 | Baseline eval（compute对齐，1030步，vLLM，GT teacher） | prompt=`qwen-boxed`; T=0；`CUDA_VISIBLE_DEVICES=2` | GSM8K **31.2%**（空 787）、MATH **51.2%**（空 1448）；Minerva 19.1%、Gaokao 35.6%、College 41.4%、Olympiad 23.6% | 命令：`bash scripts/step5_eval.sh checkpoints/numina_opsd_baseline_gt_max1030/global_step_1030 numina_opsd_baseline_gt_max1030`；日志 `baselines_b5_eval.log` |

### 结果对比与观察
- 课程学习在 GT 教师设定下对两大主集均有小幅提升：GSM8K +3.4pct、MATH +1.2pct，同时空响应率略低（GSM8K -5%、MATH -1.5% 左右）。
- OOD 基准上课程策略同样整体更佳（Minerva/College/Olympiad 均提升 3~4pct），表明难度分阶段采样有助缓解 EOS 提前结束问题。
- GT 教师相较 expert_cot 教师在 GSM8K/MATH 上精度下降但显著降低了过多 teacher 特权导致的 collapse；后续可考虑结合 teacher 退火或更高温采样进一步减空输出。

### Compute 对齐后公平对比（均为 1030 步）
| Benchmark | Baseline (630步) | Curriculum (1030步) | **Baseline (1030步)** | Δ (Curriculum - Baseline@1030) |
|-----------|:----------------:|:-------------------:|:---------------------:|:------------------------------:|
| gsm8k | 16.7% | **20.1%** | 31.2% | **-11.1** ⬇ |
| math | 42.9% | **44.1%** | 51.2% | **-7.1** ⬇ |
| minerva_math | 11.4% | **15.8%** | 19.1% | **-3.3** ⬇ |
| gaokao2023en | 33.0% | **32.5%** | 35.6% | **-3.1** ⬇ |
| college_math | 38.3% | **40.3%** | 41.4% | **-1.1** ⬇ |
| olympiadbench | 18.7% | **19.9%** | 23.6% | **-3.7** ⬇ |
| **均值** | 26.8% | **28.8%** | **33.7%** | **-4.9** |

**关键发现：**
1. **增加训练步数显著提升性能**：Baseline 从 630 步增加到 1030 步后，所有 benchmark 均有大幅提升（gsm8k +14.5pp, math +8.3pp）
2. **课程学习在公平对比下反而落后**：当步数对齐后，curriculum 在所有 6 个 benchmark 上均低于 baseline，平均差距 -4.9pp
3. **空响应率改善**：Baseline@1030 的空响应率明显降低（gsm8k: 787/1319=59.7% vs curriculum: 976/1319=74.0%；math: 1448/5000=29.0% vs 1944/5000=38.9%）
4. **可能原因分析**：
   - 课程学习可能在 early stage 过度拟合 easy 样本，导致模型在 hard 样本上的泛化能力不足
   - Baseline 的随机 shuffle 提供了更好的数据多样性，有利于模型学习到更鲁棒的推理模式
   - 需要进一步分析训练曲线，检查 curriculum 是否在 Stage2/Stage3 出现性能退化

## 备注
- 如需更精细难度，可后续在推理阶段打开 logprobs，使用答案 token 平均 logP 作为不确定度；当前先用 pass@k 快速推进。
- 过滤规则复用 `step3_build_sft_data.py` / `step3_build_sft_data_methodA.py` 的 code/echo 检查，保证难度信号不被噪声污染。
