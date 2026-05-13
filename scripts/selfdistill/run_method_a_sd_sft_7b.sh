#!/bin/bash
# Method A SD SFT (7B): SFT on hint-guided 7B solutions reproducible without hint.
# Uses LoRA (rank=32) for memory efficiency: 7B full fine-tune needs ~56GB but
# LoRA only needs ~20GB, fitting in a single 48GB GPU.
# Compare against run_method_a_expert_sft_7b.sh (same questions, expert CoT).
set -e

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
VERL_DIR=/home/gwj_sdc/zyh/GFT/DFT/verl
MODEL_PATH=/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-7B
DATA_DIR=$PROJECT_DIR/data/numina_hint

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
nproc_per_node=1

experiment_name="numina_method_a_7b_sd_sft"
save_path=$PROJECT_DIR/checkpoints/$experiment_name

echo "=========================================="
echo "Method A 7B Self-distill SFT (LoRA)"
echo "Train: $DATA_DIR/method_a_7b_sd_sft_train.parquet"
echo "Val:   $DATA_DIR/method_a_7b_sd_sft_val.parquet"
echo "Save:  $save_path"
echo "=========================================="

cd $VERL_DIR

python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$DATA_DIR/method_a_7b_sd_sft_train.parquet \
    data.val_files=$DATA_DIR/method_a_7b_sd_sft_val.parquet \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys="['question']" \
    data.response_dict_keys="['answer']" \
    data.train_batch_size=256 \
    data.micro_batch_size_per_gpu=2 \
    data.max_length=2048 \
    data.truncation=right \
    model.partial_pretrain=$MODEL_PATH \
    model.use_liger=True \
    model.fsdp_config.model_dtype=bf16 \
    model.enable_gradient_checkpointing=True \
    model.lora_rank=32 \
    model.lora_alpha=64 \
    model.target_modules=all-linear \
    model.strategy=fsdp \
    optim.lr=5e-5 \
    optim.warmup_steps_ratio=0.1 \
    optim.lr_scheduler=cosine \
    trainer.default_local_dir=$save_path \
    trainer.project_name=selfdistill_method_a_7b \
    trainer.experiment_name="$experiment_name-$(date +%Y%m%d-%H%M%S)" \
    trainer.logger="['console','tensorboard']" \
    trainer.default_hdfs_dir=null \
    trainer.test_freq=10 \
    trainer.save_freq=50 \
    trainer.total_epochs=8 \
    ulysses_sequence_parallel_size=1 \
    use_remove_padding=true

echo "[DONE] Method A 7B SD SFT complete. Checkpoint: $save_path"
echo "Evaluate with: bash scripts/step5_eval.sh $save_path numina_method_a_7b_sd_sft"
