"""
Entry point: Phase 0 - TrSFT Warm-up (§3 of ECSD proposal).

Trust-Region SFT that only trains on samples the model can partially solve
(pass@k > 0), using the shortest correct rollout as the target.

Usage:
    accelerate launch --config_file configs/accelerate.yaml \
        train_trsft.py \
        --model_name_or_path /path/to/model \
        --pass_rate_file pass_rates.json \
        --alpha 0.2 \
        --output_dir ./ecsd_output/trsft
"""

import os
from dataclasses import dataclass, field

import torch
import wandb
from datasets import load_dataset
from transformers import AutoTokenizer

from trl import (
    SFTConfig,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

from ecsd.trainers.trsft_trainer import TrSFTTrainer
from ecsd.data.pass_rate_tracker import PassRateTracker
from ecsd.data.dataset import load_math_dataset, prepare_trsft_dataset


@dataclass
class TrSFTScriptArguments(ScriptArguments):
    """Arguments for TrSFT warm-up."""

    alpha: float = field(
        default=0.2,
        metadata={"help": "Trust-region parameter α ∈ (0,1]. Smaller = stronger mode-seeking."},
    )
    pass_rate_file: str = field(
        default=None,
        metadata={"help": "Path to pre-computed pass rate file (from estimate_pass_rate.py)."},
    )
    run_config: str = field(
        default=None,
        metadata={"help": "Custom run name suffix for output dir and WandB."},
    )


if __name__ == "__main__":
    parser = TrlParser((TrSFTScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    ################
    # WandB Setup
    ################
    lr_str = f"{training_args.learning_rate:.0e}".replace("e-0", "e-")
    num_processes = int(os.environ.get("WORLD_SIZE", 1))
    effective_batch_size = (
        training_args.per_device_train_batch_size
        * training_args.gradient_accumulation_steps
        * num_processes
    )

    model_name = model_args.model_name_or_path.split("/")[-1]
    run_name = (
        f"TrSFT_{model_name}_alpha{script_args.alpha}_lr{lr_str}_bs{effective_batch_size}"
    )
    if script_args.run_config:
        run_name = f"{script_args.run_config}_{run_name}"
        training_args.output_dir = os.path.join(training_args.output_dir, script_args.run_config)

    if os.environ.get("LOCAL_RANK", "0") == "0":
        wandb.init(
            project="ECSD",
            name=run_name,
            config={
                "phase": "trsft_warmup",
                "alpha": script_args.alpha,
                "model_name": model_args.model_name_or_path,
                "learning_rate": training_args.learning_rate,
                "effective_batch_size": effective_batch_size,
            },
        )

    ################
    # Model & Tokenizer
    ################
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation or "flash_attention_2",
        torch_dtype=torch.bfloat16,
        use_cache=not training_args.gradient_checkpointing,
    )
    training_args.model_init_kwargs = model_kwargs

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ################
    # Dataset Preparation
    ################
    dataset = load_math_dataset()

    # Load pass rates to filter dataset
    if script_args.pass_rate_file is None:
        raise ValueError(
            "TrSFT requires pre-computed pass rates. "
            "Run estimate_pass_rate.py first, then pass --pass_rate_file."
        )

    tracker = PassRateTracker(num_samples=len(dataset))
    tracker.load(script_args.pass_rate_file)

    # Prepare TrSFT dataset: only pass@k > 0, shortest correct rollout
    train_dataset = prepare_trsft_dataset(
        dataset=dataset,
        pass_rates=tracker.pass_rates,
        rollout_data=tracker.rollout_data,
        tokenizer=tokenizer,
    )

    print(f"\nTrSFT dataset size: {len(train_dataset)} (from {len(dataset)} total)")
    print(f"Filtered out {len(dataset) - len(train_dataset)} all-wrong samples")

    ################
    # Training
    ################
    trainer = TrSFTTrainer(
        alpha=script_args.alpha,
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)
    print(f"\nTrSFT warm-up complete. Model saved to {training_args.output_dir}")
