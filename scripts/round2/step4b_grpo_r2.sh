#!/bin/bash
# Step 4b (Round 2): GRPO on Round-2 Hard bucket, starting from Round-2 SFT checkpoint.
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

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Starting point = latest checkpoint from Round-2 SFT
SFT_CKPT=${SFT_CKPT:-"$PROJECT_DIR/checkpoints/z_guided_sft_learnable_r2"}
if [ -d "$SFT_CKPT" ] && [ ! -f "$SFT_CKPT/config.json" ]; then
    LATEST=$(find $SFT_CKPT -maxdepth 2 -name "global_step_*" -type d | sort -t_ -k3 -n | tail -1)
    if [ -n "$LATEST" ]; then
        SFT_CKPT=$LATEST
        echo "[INFO] Using latest Round-2 SFT checkpoint: $SFT_CKPT"
    else
        echo "[ERROR] No global_step checkpoint found under $SFT_CKPT"
        exit 1
    fi
fi

DATA_DIR=$PROJECT_DIR/data/round2
train_files="['$DATA_DIR/grpo_hard_train.parquet']"
test_files="['$DATA_DIR/grpo_hard_val.parquet']"

experiment_name="z_guided_grpo_hard_r2"
rollout_mode="sync"

echo "=========================================="
echo "Step 4b (Round 2): GRPO on Round-2 Hard"
echo "Init model:  $SFT_CKPT"
echo "Train files: $train_files"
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
    trainer.default_local_dir=/data/z_guided_checkpoints/$experiment_name \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=40 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@

echo "[DONE] Step 4b complete."
