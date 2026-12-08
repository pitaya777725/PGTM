# Z-Guided SFT + RL Training

本地归档备份与恢复方法见 [backup/README.md](backup/README.md)。

基于拟合置信度指标 Z 的分样本 SFT+RL 训练流程。

## 项目结构

```
z_guided/
├── prepare_data.py          # Step 0: 原始jsonl → verl格式parquet
├── compute_z_scores.py      # Step 1: 计算每个样本的Z值
├── split_buckets.py         # Step 2: 按Z值分桶(Easy/Learnable/Hard)
├── reward_fn.py             # GRPO的reward函数(数学正确性)
├── scripts/
│   ├── step0_prepare_data.sh
│   ├── step1_compute_z.sh
│   ├── step2_split_buckets.sh
│   ├── step3_sft_learnable.sh    # Phase 1: SFT on Learnable
│   ├── step4_grpo_hard.sh        # Phase 2: GRPO on Hard
│   ├── step5_eval.sh             # 评测
│   ├── run_pipeline.sh           # 一键运行全流程
│   └── baselines/
│       ├── run_full_sft.sh           # Baseline: 全量SFT
│       ├── run_sft_then_grpo.sh      # Baseline: 全量SFT→全量GRPO
│       ├── run_only_grpo.sh          # Baseline: 仅GRPO
│       └── run_random_split_sft_rl.sh # Baseline: 随机分桶SFT+RL
├── data/                    # 数据目录(运行后自动生成)
├── checkpoints/             # 模型存档
└── eval_results/            # 评测结果
```

## 运行方式

### 环境激活
```bash
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
```

### 逐步运行
```bash
# 1. 准备数据
bash scripts/step0_prepare_data.sh

# 2. 计算Z值 (耗时较长，约数小时)
bash scripts/step1_compute_z.sh

# 3. 按Z值分桶
bash scripts/step2_split_buckets.sh

# 4. Phase 1: SFT on Learnable
bash scripts/step3_sft_learnable.sh

# 5. Phase 2: GRPO on Hard
bash scripts/step4_grpo_hard.sh

# 6. 评测
bash scripts/step5_eval.sh <model_path> <output_name>
```

### 一键运行
```bash
bash scripts/run_pipeline.sh
```

## 关键超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| tau_low | 0.3 | 低概率阈值，低于此为"难token" |
| tau_high | 0.9 | 高概率截断，排除trivial token |
| p_easy | 30 | Easy桶百分位 |
| p_hard | 70 | Hard桶百分位 |
| num_passes | 3 | Z计算的前向传播次数 |
| SFT lr | 5e-5 | SFT学习率 |
| GRPO lr | 1e-6 | GRPO学习率 |

## 基座模型
- Qwen2.5-Math-1.5B (`/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B`)

## 数据
- GSM8K + MATH train (from `/home/gwj_sdc/zyh/GFT/DFT/math_evaluation/data/`)
