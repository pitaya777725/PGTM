#!/bin/bash
# Two-stage Distillation - Stage 2 SFT
#
# Key difference from Method A SD SFT (run_method_a_sd_sft.sh):
#   - Init model: Stage 1 checkpoint (numina_hint_expert_sft/global_step_30)
#                 trained on 5035 expert samples, capable of solving medium-difficulty
#                 questions without hint → higher no-hint pass rate in Stage B
#   - Train data: method_a_s1_sd_sft_{train,val}.parquet
#                 filtered with Stage 1 model's Stage B results → larger, harder dataset
#   - Fewer epochs (3 vs 8): Stage 1 already provides strong initialization,
#                 over-fitting risk is higher on larger dataset
#
# Expected outcome: more medium-difficulty questions pass Stage B → ~1500-2500 samples
# vs 830 in Method A. SD data covers genuinely "learnable" (0 < pass@5 < 1) questions.
set -e

PROJECT_DIR=/home/gwj_sdc/zyh/z_guided
VERL_DIR=/home/gwj_sdc/zyh/GFT/DFT/verl
# Stage 1 checkpoint as init (stronger than base model)
MODEL_PATH=$PROJECT_DIR/checkpoints/numina_hint_expert_sft/global_step_30
DATA_DIR=$PROJECT_DIR/data/numina_hint

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
nproc_per_node=1

experiment_name="numina_two_stage_sd_sft"
save_path=$PROJECT_DIR/checkpoints/$experiment_name

echo "=========================================="
echo "Two-stage Distillation - Stage 2 SD SFT"
echo "Init:  $MODEL_PATH  (Stage 1: 5035 expert, stronger)"
echo "Train: $DATA_DIR/method_a_s1_sd_sft_train.parquet"
echo "Val:   $DATA_DIR/method_a_s1_sd_sft_val.parquet"
echo "Save:  $save_path"
echo "=========================================="

cd $VERL_DIR

python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$DATA_DIR/method_a_s1_sd_sft_train.parquet \
    data.val_files=$DATA_DIR/method_a_s1_sd_sft_val.parquet \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys="['question']" \
    data.response_dict_keys="['answer']" \
    data.train_batch_size=128 \
    data.micro_batch_size_per_gpu=2 \
    data.max_length=2048 \
    data.truncation=right \
    model.partial_pretrain=$MODEL_PATH \
    model.use_liger=True \
    model.fsdp_config.model_dtype=bf16 \
    model.enable_gradient_checkpointing=True \
    optim.lr=2e-5 \
    optim.warmup_steps_ratio=0.1 \
    optim.lr_scheduler=cosine \
    trainer.default_local_dir=$save_path \
    trainer.project_name=selfdistill_two_stage \
    trainer.experiment_name="$experiment_name-$(date +%Y%m%d-%H%M%S)" \
    trainer.logger="['console','tensorboard']" \
    trainer.default_hdfs_dir=null \
    trainer.test_freq=5 \
    trainer.save_freq=50 \
    trainer.total_epochs=3 \
    ulysses_sequence_parallel_size=1 \
    use_remove_padding=true

echo "[DONE] Two-stage SD SFT complete. Checkpoint: $save_path"
echo "Evaluate with: bash $PROJECT_DIR/scripts/step5_eval.sh $save_path numina_two_stage_sd_sft"
