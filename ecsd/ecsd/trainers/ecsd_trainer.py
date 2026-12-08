"""
ECSD Orchestrator (§2 of ECSD proposal).

Main training loop that coordinates:
  - EC-OPSD for all-wrong samples (pass@k = 0)
  - GRPO for partially-correct samples (0 < pass@k < 1)
  - Skip for all-correct samples (pass@k = 1)

Periodically re-estimates pass rates and dynamically adjusts strategy
assignment (§5.2: Adaptive Curriculum).
"""

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from accelerate import Accelerator
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from ecsd.data.pass_rate_tracker import (
    PassRateTracker,
    TrainingStrategy,
    estimate_pass_rates_vllm,
)
from ecsd.data.dataset import split_dataset_by_pass_rate
from ecsd.utils.experience import (
    select_error_trajectories,
    filter_experience_summary,
)
from ecsd.utils.prompts import (
    build_student_prompt,
    build_experience_summary_prompt,
    build_ec_teacher_prompt,
    build_standard_teacher_prompt,
)
from ecsd.utils.reward import verify_answer


@dataclass
class ECSDConfig:
    """Configuration for the ECSD orchestrator."""

    # Model
    model_name_or_path: str = ""
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "flash_attention_2"

    # LoRA / PEFT
    use_peft: bool = True
    lora_r: int = 64
    lora_alpha: int = 128
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    # Training
    learning_rate: float = 5e-6
    max_grad_norm: float = 0.1
    num_train_epochs: int = 30
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    gradient_checkpointing: bool = True
    warmup_steps: int = 10
    max_steps: int = -1  # -1 = use num_train_epochs

    # Generation
    max_completion_length: int = 1024
    max_length: int = 20000
    temperature: float = 1.1
    top_p: float = 0.95
    top_k: int = 20

    # EC-OPSD (§4.2)
    beta: float = 0.5
    jsd_token_clip: float = 0.05
    fixed_teacher: bool = True
    max_error_trajectory_tokens: int = 512
    max_experience_summary_tokens: int = 1024
    max_error_trajectories: int = 2

    # Experience summary quality filtering (§5.3)
    min_summary_tokens: int = 30
    max_bleu4_overlap: float = 0.5

    # Pass rate estimation (§4.1)
    rollout_k: int = 8
    pass_rate_update_freq: int = 50
    quick_estimate_k: int = 4

    # Strategy mixing
    ec_opsd_weight: float = 1.0
    grpo_weight: float = 1.0

    # GRPO specific
    grpo_clip_epsilon: float = 0.2
    grpo_kl_coef: float = 0.001

    # Output
    output_dir: str = "./ecsd_output"
    save_steps: int = 25
    logging_steps: int = 2

    # WandB
    wandb_project: str = "ECSD"
    wandb_entity: str | None = None
    run_config: str | None = None

    # vLLM
    use_vllm: bool = True
    vllm_gpu_memory_utilization: float = 0.6
    vllm_tensor_parallel_size: int = 1

    # Pass rate tracker file (pre-computed or to be saved)
    pass_rate_file: str | None = None


class ECSDOrchestrator:
    """
    Main ECSD training orchestrator.

    Coordinates the three training strategies based on pass rates:
      - EC-OPSD for all-wrong samples
      - GRPO for partially-correct samples
      - Skip for all-correct samples

    Training flow:
      1. Load model and tokenizer
      2. Estimate or load pass rates
      3. Split dataset by strategy
      4. Interleave EC-OPSD and GRPO training steps
      5. Periodically re-estimate pass rates and re-split
    """

    def __init__(self, config: ECSDConfig):
        self.config = config
        self.global_step = 0

    def run(self):
        """Execute the full ECSD training pipeline."""
        print(f"\n{'='*80}")
        print(f"ECSD ORCHESTRATOR - Starting Training")
        print(f"{'='*80}")
        print(f"Model: {self.config.model_name_or_path}")
        print(f"Output: {self.config.output_dir}")
        print(f"{'='*80}\n")

        # Step 1: Setup
        self._setup_wandb()
        tokenizer = self._load_tokenizer()
        dataset = self._load_dataset()

        # Step 2: Estimate or load pass rates
        tracker = self._get_pass_rate_tracker(dataset, tokenizer)
        stats = tracker.get_statistics()
        self._log_strategy_distribution(stats)

        # Step 3: Generate experience summaries for EC-OPSD samples
        ec_opsd_indices = tracker.get_indices_by_strategy().get(
            TrainingStrategy.EC_OPSD, []
        )
        grpo_indices = tracker.get_indices_by_strategy().get(
            TrainingStrategy.GRPO, []
        )

        print(f"\nEC-OPSD samples: {len(ec_opsd_indices)}")
        print(f"GRPO samples: {len(grpo_indices)}")

        # Step 4: Prepare EC-OPSD dataset with experience summaries
        ec_opsd_dataset = self._prepare_ec_opsd_dataset(
            dataset, tracker, ec_opsd_indices, tokenizer
        )

        # Step 5: Prepare GRPO dataset
        grpo_dataset = self._prepare_grpo_dataset(
            dataset, grpo_indices
        )

        # Step 6: Launch training
        self._train(
            ec_opsd_dataset=ec_opsd_dataset,
            grpo_dataset=grpo_dataset,
            full_dataset=dataset,
            tracker=tracker,
            tokenizer=tokenizer,
        )

    def _setup_wandb(self):
        """Initialize WandB logging."""
        if os.environ.get("LOCAL_RANK", "0") != "0":
            return
        try:
            import wandb
            wandb.init(
                entity=self.config.wandb_entity,
                project=self.config.wandb_project,
                name=self.config.run_config or "ecsd_run",
                config=vars(self.config),
            )
        except ImportError:
            print("WandB not available, skipping.")

    def _load_tokenizer(self) -> PreTrainedTokenizerBase:
        """Load tokenizer."""
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name_or_path,
            trust_remote_code=True,
            padding_side="left",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def _load_dataset(self) -> Dataset:
        """Load training dataset."""
        from ecsd.data.dataset import load_math_dataset
        return load_math_dataset()

    def _get_pass_rate_tracker(
        self, dataset: Dataset, tokenizer: PreTrainedTokenizerBase
    ) -> PassRateTracker:
        """Load or compute pass rate tracker."""
        if self.config.pass_rate_file and os.path.exists(self.config.pass_rate_file):
            print(f"Loading pass rates from {self.config.pass_rate_file}")
            tracker = PassRateTracker(num_samples=len(dataset))
            tracker.load(self.config.pass_rate_file)
            return tracker

        print("Estimating pass rates from scratch...")
        tracker = estimate_pass_rates_vllm(
            dataset=dataset,
            tokenizer=tokenizer,
            model_path=self.config.model_name_or_path,
            k=self.config.rollout_k,
            max_completion_length=self.config.max_completion_length * 4,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            tensor_parallel_size=self.config.vllm_tensor_parallel_size,
            gpu_memory_utilization=self.config.vllm_gpu_memory_utilization,
        )

        # Save for reuse
        save_path = os.path.join(self.config.output_dir, "pass_rates.json")
        tracker.save(save_path)
        print(f"Pass rates saved to {save_path}")

        return tracker

    def _prepare_ec_opsd_dataset(
        self,
        dataset: Dataset,
        tracker: PassRateTracker,
        indices: list[int],
        tokenizer: PreTrainedTokenizerBase,
    ) -> Dataset | None:
        """
        Prepare EC-OPSD dataset with experience summaries.

        For each all-wrong sample:
          1. Select representative error trajectories
          2. Generate experience summary (or mark for online generation)
          3. Apply quality filtering
        """
        if not indices:
            return None

        print(f"\nPreparing EC-OPSD dataset ({len(indices)} samples)...")

        problems = []
        solutions = []
        experience_summaries = []
        fallback_flags = []

        for idx in indices:
            sample = dataset[idx]
            problem = sample["problem"]
            solution = sample["solution"]

            # Select error trajectories (§5.1)
            error_texts = tracker.get_error_rollouts(idx)
            selected_errors = select_error_trajectories(
                rollout_texts=error_texts,
                max_trajectories=self.config.max_error_trajectories,
                max_tokens_per_trajectory=self.config.max_error_trajectory_tokens,
                tokenizer=tokenizer,
            )

            problems.append(problem)
            solutions.append(solution)

            if selected_errors:
                # Build experience summary prompt
                # Note: actual generation happens during training or can be pre-generated
                # For now, store the prompt for online generation
                exp_prompt = build_experience_summary_prompt(
                    problem=problem,
                    error_trajectories=selected_errors,
                    ground_truth=solution,
                )
                experience_summaries.append(exp_prompt)
                fallback_flags.append(False)
            else:
                # No usable error trajectories → fallback to standard OPSD
                experience_summaries.append("")
                fallback_flags.append(True)

        return Dataset.from_dict({
            "problem": problems,
            "solution": solutions,
            "experience_summary": experience_summaries,
            "fallback_to_standard": fallback_flags,
        })

    def _prepare_grpo_dataset(
        self, dataset: Dataset, indices: list[int]
    ) -> Dataset | None:
        """Prepare GRPO dataset (partial-correct samples)."""
        if not indices:
            return None

        problems = []
        solutions = []
        for idx in indices:
            sample = dataset[idx]
            problems.append(sample["problem"])
            solutions.append(sample["solution"])

        return Dataset.from_dict({
            "problem": problems,
            "solution": solutions,
        })

    def _train(
        self,
        ec_opsd_dataset: Dataset | None,
        grpo_dataset: Dataset | None,
        full_dataset: Dataset,
        tracker: PassRateTracker,
        tokenizer: PreTrainedTokenizerBase,
    ):
        """
        Main training loop.

        Interleaves EC-OPSD and GRPO training:
          - Each "super-step" processes one batch from each active strategy
          - Pass rates are re-estimated every `pass_rate_update_freq` steps
        """
        from ecsd.trainers.ec_opsd_trainer import ECOPSDTrainer
        from trl import GRPOTrainer, GRPOConfig
        from trl.experimental.gold.gold_config import GOLDConfig
        from peft import LoraConfig

        cfg = self.config

        # Setup PEFT config
        peft_config = None
        if cfg.use_peft:
            peft_config = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                target_modules=cfg.lora_target_modules,
                task_type="CAUSAL_LM",
            )

        # Model kwargs
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
        model_dtype = dtype_map.get(cfg.torch_dtype, torch.bfloat16)
        model_kwargs = {
            "trust_remote_code": True,
            "attn_implementation": cfg.attn_implementation,
            "torch_dtype": model_dtype,
            "use_cache": not cfg.gradient_checkpointing,
        }

        # ===== EC-OPSD Training =====
        if ec_opsd_dataset is not None and len(ec_opsd_dataset) > 0:
            print(f"\n{'='*80}")
            print(f"PHASE 1a: EC-OPSD Training ({len(ec_opsd_dataset)} samples)")
            print(f"{'='*80}\n")

            # Configure EC-OPSD trainer
            ec_opsd_args = GOLDConfig(
                output_dir=os.path.join(cfg.output_dir, "ec_opsd"),
                learning_rate=cfg.learning_rate,
                per_device_train_batch_size=cfg.per_device_train_batch_size,
                gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                num_train_epochs=cfg.num_train_epochs,
                max_completion_length=cfg.max_completion_length,
                max_length=cfg.max_length,
                beta=cfg.beta,
                temperature=cfg.temperature,
                save_steps=cfg.save_steps,
                logging_steps=cfg.logging_steps,
                gradient_checkpointing=cfg.gradient_checkpointing,
                max_grad_norm=cfg.max_grad_norm,
                bf16=True,
                report_to=["wandb"] if cfg.wandb_project else ["none"],
                disable_dropout=True,
            )
            ec_opsd_args.model_init_kwargs = model_kwargs

            ec_opsd_trainer = ECOPSDTrainer(
                model=cfg.model_name_or_path,
                args=ec_opsd_args,
                train_dataset=ec_opsd_dataset,
                processing_class=tokenizer,
                peft_config=peft_config,
                beta=cfg.beta,
                temperature=cfg.temperature,
                jsd_token_clip=cfg.jsd_token_clip,
                fixed_teacher=cfg.fixed_teacher,
            )

            ec_opsd_trainer.train()
            ec_opsd_trainer.save_model(os.path.join(cfg.output_dir, "ec_opsd", "final"))

        # ===== GRPO Training =====
        if grpo_dataset is not None and len(grpo_dataset) > 0:
            print(f"\n{'='*80}")
            print(f"PHASE 1b: GRPO Training ({len(grpo_dataset)} samples)")
            print(f"{'='*80}\n")

            from ecsd.utils.prompts import build_student_prompt

            # Format GRPO dataset
            def format_grpo(example):
                user_msg = build_student_prompt(example["problem"])
                messages = [{"role": "user", "content": user_msg}]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                return {"prompt": prompt, "Answer": example["solution"]}

            grpo_formatted = grpo_dataset.map(format_grpo)

            def reward_fn(completions, Answer, **kwargs):
                from ecsd.utils.reward import reward_correctness_batch
                return reward_correctness_batch(completions, Answer)

            # If EC-OPSD was trained, load the checkpoint as starting point
            ec_opsd_final = os.path.join(cfg.output_dir, "ec_opsd", "final")
            grpo_model_path = (
                ec_opsd_final if os.path.exists(ec_opsd_final)
                else cfg.model_name_or_path
            )

            grpo_args = GRPOConfig(
                output_dir=os.path.join(cfg.output_dir, "grpo"),
                learning_rate=cfg.learning_rate,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=cfg.gradient_accumulation_steps * 4,
                num_train_epochs=min(cfg.num_train_epochs, 2),
                max_completion_length=cfg.max_completion_length * 4,
                max_prompt_length=2048,
                num_generations=cfg.rollout_k,
                temperature=cfg.temperature,
                save_steps=cfg.save_steps,
                logging_steps=cfg.logging_steps,
                gradient_checkpointing=cfg.gradient_checkpointing,
                bf16=True,
                beta=cfg.grpo_kl_coef,
                loss_type="grpo",
                scale_rewards="group",
                report_to=["wandb"] if cfg.wandb_project else ["none"],
                use_vllm=cfg.use_vllm,
                vllm_mode="colocate" if cfg.use_vllm else None,
                vllm_gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
            )
            grpo_args.model_init_kwargs = model_kwargs

            grpo_trainer = GRPOTrainer(
                model=grpo_model_path,
                reward_funcs=reward_fn,
                args=grpo_args,
                train_dataset=grpo_formatted,
                processing_class=tokenizer,
                peft_config=peft_config,
            )

            grpo_trainer.train()
            grpo_trainer.save_model(os.path.join(cfg.output_dir, "grpo", "final"))

        print(f"\n{'='*80}")
        print(f"ECSD Training Complete!")
        print(f"Output saved to: {cfg.output_dir}")
        print(f"{'='*80}\n")

    def _log_strategy_distribution(self, stats: dict):
        """Log strategy distribution to console and WandB."""
        print(f"\n--- Strategy Distribution ---")
        print(f"  Total samples:          {stats['total_samples']}")
        print(f"  EC-OPSD (pass@k=0):     {stats['ec_opsd_count']} "
              f"({stats.get('ec_opsd_ratio', 0):.1%})")
        print(f"  GRPO (0<pass@k<1):      {stats['grpo_count']} "
              f"({stats.get('grpo_ratio', 0):.1%})")
        print(f"  Skip (pass@k=1):        {stats['skip_count']} "
              f"({stats.get('skip_ratio', 0):.1%})")
        print(f"  Mean pass rate:         {stats.get('mean_pass_rate', 0):.3f}")
        print()
