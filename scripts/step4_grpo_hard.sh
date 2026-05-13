#!/bin/bash
# Step 4 (Phase 2): GRPO on Hard bucket
# Uses the SFT checkpoint from Phase 1 as starting point
# Activate env first: conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
set -x
set -e

export NVTE_FP8_GEMM=0
export NVTE_FP8_INTERNAL=0
export TRANSFORMER_ENGINE_FP8=0
export DISABLE_TRANSFORMER_ENGINE=1
export RAY_DISABLE_REMOTE_DEBUGGER=1
export HYDRA_FULL_ERROR=1

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
VERL_DIR=/home/gwj_sdc/zyh/GFT/DFT/verl

export CUDA_VISIBLE_DEVICES=0,1
export CUDA_DEVICE_MAX_CONNECTIONS=1

# ========================================
# IMPORTANT: Set this to your Phase 1 SFT checkpoint
# After step3 completes, find the latest checkpoint path:
#   ls $PROJECT_DIR/checkpoints/z_guided_sft_learnable/*/global_step_*
# ========================================
SFT_CKPT=${SFT_CKPT:-"$PROJECT_DIR/checkpoints/z_guided_sft_learnable"}

# If a specific step is set, use it; otherwise find the latest
if [ -d "$SFT_CKPT" ] && [ ! -f "$SFT_CKPT/config.json" ]; then
    # Find the latest global_step dir
    LATEST=$(find $SFT_CKPT -maxdepth 2 -name "global_step_*" -type d | sort -t_ -k3 -n | tail -1)
    if [ -n "$LATEST" ]; then
        SFT_CKPT=$LATEST
        echo "[INFO] Using latest checkpoint: $SFT_CKPT"
    else
        echo "[ERROR] No global_step checkpoint found under $SFT_CKPT"
        exit 1
    fi
fi

rollout_mode="sync"

train_path=$PROJECT_DIR/data/grpo_hard_train.parquet
test_path=$PROJECT_DIR/data/grpo_hard_val.parquet

train_files="['$train_path']"
test_files="['$test_path']"

experiment_name="z_guided_grpo_hard"

echo "=========================================="
echo "Step 4: GRPO on Hard Bucket"
echo "Using SFT checkpoint: $SFT_CKPT"
echo "=========================================="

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
    actor_rollout_ref.model.path=$SFT_CKPT \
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
    trainer.project_name='z_guided' \
    trainer.experiment_name="$experiment_name-$(date +%Y%m%d-%H%M%S)" \
    trainer.default_local_dir=$PROJECT_DIR/checkpoints/$experiment_name \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@

echo "[DONE] Step 4 complete."
