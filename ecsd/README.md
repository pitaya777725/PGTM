# ECSD: Error-Conditioned Self-Distillation

> 基于错误感知的自适应在线自蒸馏框架

## Overview

ECSD 是一个三阶段自适应训练框架，根据模型在每道题上的通过率（pass rate）动态分配训练策略：

| 通过率 | 策略 | 说明 |
|---|---|---|
| pass@k = 0 | **EC-OPSD** | 基于错误轨迹的经验总结 → 教师上下文 → JSD 蒸馏 |
| 0 < pass@k < 1 | **GRPO** | 标准 on-policy RL，强化已有正确路径 |
| pass@k = 1 | **Skip** | 跳过（或轻量 OPSD 维持稳定性） |

**核心创新**：教师看到的不是参考答案本身，而是从学生错误中提炼的经验总结，迫使教师用模型自身的推理风格重新推导。

## Repository Structure

```
ECSD/
├── proposal.md                     # 项目构想文档
├── README.md                       # 本文件
├── environment.yml                 # 依赖环境
├── configs/
│   └── accelerate.yaml             # Accelerate/DeepSpeed 配置
│
├── ecsd/                           # 核心包
│   ├── utils/
│   │   ├── prompts.py              # 所有 prompt 模板（统一管理）
│   │   ├── reward.py               # 答案验证（数学等价性检查）
│   │   └── experience.py           # 经验总结生成与质量过滤
│   ├── data/
│   │   ├── dataset.py              # 数据集加载与预处理
│   │   ├── collator.py             # EC-OPSD / GRPO 数据整理器
│   │   └── pass_rate_tracker.py    # 通过率估计与动态跟踪
│   ├── losses/
│   │   ├── jsd_loss.py             # JSD 损失（从 OPSD 提取）
│   │   └── trsft_loss.py           # TrSFT 信任域加权 NLL 损失
│   └── trainers/
│       ├── trsft_trainer.py        # Phase 0: TrSFT 预热训练器
│       ├── ec_opsd_trainer.py      # EC-OPSD 训练器（核心创新）
│       └── ecsd_trainer.py         # ECSD 编排器（三路分流协调）
│
├── estimate_pass_rate.py           # 入口：通过率预估计
├── train_trsft.py                  # 入口：Phase 0 TrSFT 预热
├── train_ecsd.py                   # 入口：Phase 1 ECSD 主训练
│
├── scripts/
│   ├── run_estimate_pass_rate.sh   # 启动脚本：通过率估计
│   ├── run_trsft_warmup.sh         # 启动脚本：TrSFT 预热
│   └── run_ecsd.sh                 # 启动脚本：ECSD 主训练
│
└── eval/                           # 评估（待补充）
    ├── evaluate_math.py
    └── run_eval.sh
```

## Quick Start

### 1. 安装环境

```bash
conda env create -f environment.yml
conda activate ecsd
pip install flash-attn==2.8.3 --no-build-isolation
```

### 2. 估计通过率

训练前需先评估每道题的 pass@k：

```bash
bash scripts/run_estimate_pass_rate.sh
```

这会对每道题生成 k=8 条 rollout，验证答案正确性，输出 `pass_rates.json`。

### 3. Phase 0: TrSFT 预热（可选）

```bash
bash scripts/run_trsft_warmup.sh
```

- 仅训练 pass@k > 0 的题目
- 使用最短正确 rollout 作为 SFT 目标
- 信任域参数 α=0.2 避免 mode-covering

### 4. Phase 1: ECSD 主训练

```bash
bash scripts/run_ecsd.sh
```

自动完成：
1. 加载通过率 → 三路分流
2. EC-OPSD 训练（全错题）
3. GRPO 训练（部分对题）

## Key Hyperparameters

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--beta` | 0.5 | JSD 插值权重（0=Forward KL, 1=Reverse KL） |
| `--jsd_token_clip` | 0.05 | 防止风格 token 主导梯度 |
| `--alpha` | 0.2 | TrSFT 信任域参数 |
| `--rollout_k` | 8 | 通过率估计的采样数 |
| `--pass_rate_update_freq` | 50 | 动态课程调整频率（步数） |
| `--fixed_teacher` | True | 固定教师为初始策略（需 LoRA） |
| `--max_error_trajectory_tokens` | 512 | 错误轨迹截断长度 |
| `--max_experience_summary_tokens` | 1024 | 经验总结最大长度 |

## Module Design Principles

1. **Prompt 集中管理**：所有 prompt 模板在 `ecsd/utils/prompts.py`，修改方便
2. **损失函数可复用**：JSD、TrSFT 损失独立在 `ecsd/losses/`，可单独导入
3. **数据流清晰分离**：collator 负责构造输入，trainer 负责训练逻辑
4. **策略解耦**：EC-OPSD 和 GRPO 作为独立 trainer，由 orchestrator 协调
5. **离线/在线分离**：通过率估计可离线预计算，也支持训练中动态更新

## References

- **OPSD**: Zhao et al., *Self-Distilled Reasoner*, 2026
- **TRAPO/TrSFT**: Su et al., *Trust-Region Adaptive Policy Optimization*, 2024
- **GRPO**: Shao et al., *DeepSeekMath*, 2024
