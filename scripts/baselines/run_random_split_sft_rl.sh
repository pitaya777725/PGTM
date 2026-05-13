#!/bin/bash
# Baseline: Random split SFT+RL (same proportions as Z-guided, but random assignment)
# This verifies that Z-guided splitting is better than random splitting.
# Activate env first: conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
set -e

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/data/z_guided_checkpoints}

mkdir -p "$CHECKPOINT_ROOT"

echo "=========================================="
echo "Baseline: Random Split SFT+RL"
echo "=========================================="

# Step 1: Create random split (same proportions)
echo ">>> Creating random split..."
python3 -c "
import pandas as pd
import numpy as np
import json
from pathlib import Path

data_dir = Path('$PROJECT_DIR/data')
df = pd.read_parquet(data_dir / 'train_all.parquet')

# Read bucket info to get same proportions
with open(data_dir / 'bucket_info.json') as f:
    info = json.load(f)

n_easy = info['n_easy']
n_learnable = info['n_learnable']
n_hard = info['n_hard']

# Random shuffle and split with same proportions
rng = np.random.default_rng(seed=123)
indices = rng.permutation(len(df))

idx_easy = indices[:n_easy]
idx_learnable = indices[n_easy:n_easy+n_learnable]
idx_hard = indices[n_easy+n_learnable:n_easy+n_learnable+n_hard]

# Save
df.iloc[idx_learnable].to_parquet(data_dir / 'random_sft_train.parquet', index=False)
df.iloc[idx_hard].to_parquet(data_dir / 'random_grpo_train.parquet', index=False)

# Validation from learnable
n_val = max(1, int(len(idx_learnable) * 0.05))
df.iloc[idx_learnable[:n_val]].to_parquet(data_dir / 'random_sft_val.parquet', index=False)
n_val_h = max(1, int(len(idx_hard) * 0.05))
df.iloc[idx_hard[:n_val_h]].to_parquet(data_dir / 'random_grpo_val.parquet', index=False)

print(f'Random split: easy={len(idx_easy)}, learnable={len(idx_learnable)}, hard={len(idx_hard)}')
"

# Step 2: SFT on random "learnable"
echo ">>> SFT on random learnable split..."
VERL_DIR=/home/gwj_sdc/zyh/GFT/DFT/verl
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B
export CUDA_VISIBLE_DEVICES=0
nproc_per_node=1
experiment_name="baseline_random_sft"
save_path=$CHECKPOINT_ROOT/$experiment_name

cd $VERL_DIR

python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$PROJECT_DIR/data/random_sft_train.parquet \
    data.val_files=$PROJECT_DIR/data/random_sft_val.parquet \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys="['question']" \
    data.response_dict_keys="['answer']" \
    data.train_batch_size=64 \
    data.micro_batch_size_per_gpu=4 \
    data.max_length=2048 \
    data.truncation=right \
    model.partial_pretrain=$MODEL_PATH \
    model.use_liger=True \
    model.fsdp_config.model_dtype=bf16 \
    model.enable_gradient_checkpointing=True \
    optim.lr=5e-5 \
    optim.warmup_steps_ratio=0.1 \
    optim.lr_scheduler=cosine \
    trainer.default_local_dir=$save_path \
    trainer.project_name=z_guided_baselines \
    trainer.experiment_name="$experiment_name-$(date +%Y%m%d-%H%M%S)" \
    trainer.logger="['console','tensorboard']" \
    trainer.default_hdfs_dir=null \
    trainer.test_freq=50 \
    trainer.save_freq=50 \
    trainer.total_epochs=3 \
    trainer.n_gpus_per_node=$nproc_per_node \
    ulysses_sequence_parallel_size=1 \
    use_remove_padding=true

echo "[DONE] Random split SFT phase complete."

# Step 3: GRPO on random "hard"
echo ">>> GRPO on random hard split..."
set -x

export NVTE_FP8_GEMM=0
export NVTE_FP8_INTERNAL=0
export TRANSFORMER_ENGINE_FP8=0
export DISABLE_TRANSFORMER_ENGINE=1
export RAY_DISABLE_REMOTE_DEBUGGER=1
export HYDRA_FULL_ERROR=1

export CUDA_VISIBLE_DEVICES=0,1
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Find latest SFT checkpoint
RANDOM_SFT_CKPT=$save_path
if [ -d "$RANDOM_SFT_CKPT" ] && [ ! -f "$RANDOM_SFT_CKPT/config.json" ]; then
    LATEST=$(find $RANDOM_SFT_CKPT -maxdepth 2 -name "global_step_*" -type d | sort -t_ -k3 -n | tail -1)
    if [ -n "$LATEST" ]; then
        RANDOM_SFT_CKPT=$LATEST
        echo "[INFO] Using SFT checkpoint: $RANDOM_SFT_CKPT"
    else
        echo "[ERROR] No checkpoint found under $save_path"
        exit 1
    fi
fi

rollout_mode="sync"
train_path=$PROJECT_DIR/data/random_grpo_train.parquet
test_path=$PROJECT_DIR/data/random_grpo_val.parquet
train_files="['$train_path']"
test_files="['$test_path']"
experiment_name="baseline_random_grpo"

cd $VERL_DIR

python3 -m verl.trainer.main_ppo --config-path=config \
    --config-name='ppo_megatron_trainer.yaml' \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=640 \
    data.max_prompt_length=1024 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$RANDOM_SFT_CKPT \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=$rollout_mode \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=1 \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=2 \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path=$PROJECT_DIR/reward_fn.py \
    custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    trainer.logger="['console','tensorboard']" \
    trainer.project_name='z_guided_baselines' \
    trainer.experiment_name="$experiment_name-$(date +%Y%m%d-%H%M%S)" \
    trainer.default_local_dir=$CHECKPOINT_ROOT/$experiment_name \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@

echo "[DONE] Random split SFT+RL baseline complete."
