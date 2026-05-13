#!/bin/bash
# SFT training for EC validation experiment.
# Mirrors scripts/selfdistill/run_method_a_sd_sft.sh exactly.
#
# Args:
#   $1: experiment name prefix ("ec_partial", "sd_partial", "expert_partial", etc.)
#   $2: data dir (default: data/ec_validation)

set -e
cd /home/gwj_sdc/zyh
source /home/gwj_sdc/zyh/ENTER/etc/profile.d/conda.sh
conda activate /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT

EXP_NAME=${1:-"ec_partial"}
DATA_DIR=${2:-"z_guided/data/ec_validation"}
DATA_DIR=$(realpath "$DATA_DIR")
PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
VERL_DIR=/home/gwj_sdc/zyh/GFT/DFT/verl
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B
CKPT_DIR=$PROJECT_DIR/checkpoints/${EXP_NAME}_sft

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}

echo "=========================================="
echo "EC Validation SFT: $EXP_NAME"
echo "Train: $DATA_DIR/${EXP_NAME}_sft_train.parquet"
echo "Val:   $DATA_DIR/${EXP_NAME}_sft_val.parquet"
echo "Save:  $CKPT_DIR"
echo "=========================================="

cd $VERL_DIR

python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$DATA_DIR/${EXP_NAME}_sft_train.parquet \
    data.val_files=$DATA_DIR/${EXP_NAME}_sft_val.parquet \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys="['question']" \
    data.response_dict_keys="['answer']" \
    data.train_batch_size=256 \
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
    trainer.default_local_dir=$CKPT_DIR \
    trainer.project_name=ec_validation \
    trainer.experiment_name="${EXP_NAME}-$(date +%Y%m%d-%H%M%S)" \
    trainer.logger="['console','tensorboard']" \
    trainer.default_hdfs_dir=null \
    trainer.test_freq=10 \
    trainer.save_freq=50 \
    trainer.total_epochs=8 \
    ulysses_sequence_parallel_size=1 \
    use_remove_padding=true

echo "[$(date)] SFT complete. Checkpoint: $CKPT_DIR"
echo "Evaluate with: bash $PROJECT_DIR/scripts/step5_eval.sh $CKPT_DIR $EXP_NAME"
