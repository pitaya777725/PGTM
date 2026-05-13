#!/bin/bash
# Ablation (Plan B): Z-Guided with WIDER data usage
#   SFT  phase: Easy + Learnable  (sft_combined_train.parquet, 9,958)
#   GRPO phase: Learnable + Hard  (grpo_wide_train.parquet,    10,481)
#
# Motivation: Round-1 Z-Guided lost to B2/B3 largely because:
#   (1) Easy (30%) was never used
#   (2) Learnable (40%, the true "boundary" data) was only used for SFT, never for RL
# This ablation keeps the Z bucketing but reuses Learnable across both stages.
#
# Activate env first: conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
set -e

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
VERL_DIR=/home/gwj_sdc/zyh/GFT/DFT/verl
CONDA_ENV=/home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
BASE_MODEL=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B

STAGE=${1:-all}      # all | prep | sft | grpo
DATA_DIR=$PROJECT_DIR/data

SFT_TRAIN=$DATA_DIR/sft_combined_train.parquet
SFT_VAL=$DATA_DIR/sft_learnable_val.parquet   # existing val, same distribution as SFT focus
GRPO_TRAIN=$DATA_DIR/grpo_wide_train.parquet
GRPO_VAL=$DATA_DIR/val_all.parquet

SFT_CKPT_DIR=$PROJECT_DIR/checkpoints/z_guided_sft_wide
GRPO_CKPT_DIR=$PROJECT_DIR/checkpoints/z_guided_grpo_wide

# ------------------------------------------------------------
# Stage 0: build GRPO-wide parquet (Learnable + Hard) if missing
# ------------------------------------------------------------
if [ "$STAGE" = "all" ] || [ "$STAGE" = "prep" ]; then
    if [ ! -f "$GRPO_TRAIN" ]; then
        echo "[prep] Building $GRPO_TRAIN from learnable + hard train parquet..."
        conda run -p $CONDA_ENV --no-capture-output python - <<PY
import pandas as pd
learn = pd.read_parquet("$DATA_DIR/sft_learnable_train.parquet")
hard  = pd.read_parquet("$DATA_DIR/grpo_hard_train.parquet")
wide  = pd.concat([learn, hard], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
wide.to_parquet("$GRPO_TRAIN", index=False)
print(f"[prep] Wrote $GRPO_TRAIN  rows={len(wide)}  (learnable={len(learn)}, hard={len(hard)})")
PY
    else
        echo "[prep] $GRPO_TRAIN already exists, skipping."
    fi
fi

# ------------------------------------------------------------
# Stage 1: SFT on Easy + Learnable
# ------------------------------------------------------------
if [ "$STAGE" = "all" ] || [ "$STAGE" = "sft" ]; then
    echo "=========================================="
    echo "Stage 1: SFT on Easy+Learnable ($SFT_TRAIN)"
    echo "Save: $SFT_CKPT_DIR"
    echo "=========================================="

    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    cd $VERL_DIR

    python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
        -m verl.trainer.fsdp_sft_trainer \
        data.train_files=$SFT_TRAIN \
        data.val_files=$SFT_VAL \
        data.prompt_key=extra_info \
        data.response_key=extra_info \
        data.prompt_dict_keys=['question'] \
        data.response_dict_keys=['answer'] \
        data.train_batch_size=256 \
        data.micro_batch_size_per_gpu=4 \
        data.max_length=2048 \
        data.truncation=right \
        model.partial_pretrain=$BASE_MODEL \
        model.use_liger=True \
        model.fsdp_config.model_dtype=bf16 \
        model.enable_gradient_checkpointing=True \
        optim.lr=5e-5 \
        optim.warmup_steps_ratio=0.1 \
        optim.lr_scheduler=cosine \
        trainer.default_local_dir=$SFT_CKPT_DIR \
        trainer.project_name=z_guided \
        trainer.experiment_name="z_guided_sft_wide-$(date +%Y%m%d-%H%M%S)" \
        trainer.logger=['console','tensorboard'] \
        trainer.default_hdfs_dir=null \
        trainer.test_freq=10 \
        trainer.save_freq=50 \
        trainer.total_epochs=3 \
        ulysses_sequence_parallel_size=1 \
        use_remove_padding=true
fi

# ------------------------------------------------------------
# Stage 2: GRPO on Learnable + Hard
# ------------------------------------------------------------
if [ "$STAGE" = "all" ] || [ "$STAGE" = "grpo" ]; then
    echo "=========================================="
    echo "Stage 2: GRPO on Learnable+Hard ($GRPO_TRAIN)"
    echo "Init: latest ckpt under $SFT_CKPT_DIR"
    echo "Save: $GRPO_CKPT_DIR"
    echo "=========================================="

    SFT_CKPT=${SFT_CKPT:-$SFT_CKPT_DIR}
    if [ -d "$SFT_CKPT" ] && [ ! -f "$SFT_CKPT/config.json" ]; then
        LATEST=$(find $SFT_CKPT -maxdepth 2 -name "global_step_*" -type d | sort -t_ -k3 -n | tail -1)
        if [ -n "$LATEST" ]; then
            SFT_CKPT=$LATEST
            echo "[INFO] Using latest SFT-wide checkpoint: $SFT_CKPT"
        else
            echo "[ERROR] No global_step checkpoint under $SFT_CKPT. Run SFT stage first."
            exit 1
        fi
    fi

    export NVTE_FP8_GEMM=0
    export NVTE_FP8_INTERNAL=0
    export TRANSFORMER_ENGINE_FP8=0
    export DISABLE_TRANSFORMER_ENGINE=1
    export RAY_DISABLE_REMOTE_DEBUGGER=1
    export HYDRA_FULL_ERROR=1
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
    export CUDA_DEVICE_MAX_CONNECTIONS=1

    cd $VERL_DIR

    python3 -m verl.trainer.main_ppo --config-path=config \
        --config-name='ppo_megatron_trainer.yaml' \
        algorithm.adv_estimator=grpo \
        data.train_files="['$GRPO_TRAIN']" \
        data.val_files="['$GRPO_VAL']" \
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
        actor_rollout_ref.rollout.mode=sync \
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
        trainer.experiment_name="z_guided_grpo_wide-$(date +%Y%m%d-%H%M%S)" \
        trainer.default_local_dir=$GRPO_CKPT_DIR \
        trainer.n_gpus_per_node=2 \
        trainer.nnodes=1 \
        trainer.save_freq=20 \
        trainer.test_freq=5 \
        trainer.total_epochs=15
fi

echo "[DONE] run_zguided_wide_grpo.sh stage=$STAGE"
