#!/bin/bash
# Step 3b (Round 2): SFT on Round-2 Learnable bucket, starting from Round-1 GRPO HF checkpoint.
# Activate env first: conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT
set -e

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
VERL_DIR=/home/gwj_sdc/zyh/GFT/DFT/verl

# Starting point for round-2 = Round-1 GRPO HF checkpoint (same one used to score Z_r2)
INIT_MODEL=${INIT_MODEL:-"$PROJECT_DIR/checkpoints/z_guided_grpo_hard_hf/global_step_90"}

DATA_DIR=$PROJECT_DIR/data/round2

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
nproc_per_node=1

experiment_name="z_guided_sft_learnable_r2"
save_path=$PROJECT_DIR/checkpoints/$experiment_name

echo "=========================================="
echo "Step 3b (Round 2): SFT on Round-2 Learnable"
echo "Init model: $INIT_MODEL"
echo "Train file: $DATA_DIR/sft_learnable_train.parquet"
echo "Save path:  $save_path"
echo "=========================================="

if [ ! -f "$INIT_MODEL/config.json" ]; then
    echo "[ERROR] Init HF model not found at $INIT_MODEL"
    exit 1
fi
if [ ! -f "$DATA_DIR/sft_learnable_train.parquet" ]; then
    echo "[ERROR] Round-2 SFT data not found at $DATA_DIR/sft_learnable_train.parquet"
    echo "        Run step1b + step2b first."
    exit 1
fi

cd $VERL_DIR

# Round-2 SFT uses lower lr and 1 epoch to avoid washing out RL gains from round-1.
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$DATA_DIR/sft_learnable_train.parquet \
    data.val_files=$DATA_DIR/sft_learnable_val.parquet \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys=['question'] \
    data.response_dict_keys=['answer'] \
    data.train_batch_size=256 \
    data.micro_batch_size_per_gpu=4 \
    data.max_length=2048 \
    data.truncation=right \
    model.partial_pretrain=$INIT_MODEL \
    model.use_liger=True \
    model.fsdp_config.model_dtype=bf16 \
    model.enable_gradient_checkpointing=True \
    optim.lr=1e-5 \
    optim.warmup_steps_ratio=0.1 \
    optim.lr_scheduler=cosine \
    trainer.default_local_dir=$save_path \
    trainer.project_name=z_guided \
    trainer.experiment_name="$experiment_name-$(date +%Y%m%d-%H%M%S)" \
    trainer.logger=['console','tensorboard'] \
    trainer.default_hdfs_dir=null \
    trainer.test_freq=10 \
    trainer.save_freq=50 \
    trainer.total_epochs=1 \
    ulysses_sequence_parallel_size=1 \
    use_remove_padding=true

echo "[DONE] Step 3b complete. Round-2 SFT checkpoint at $save_path"
