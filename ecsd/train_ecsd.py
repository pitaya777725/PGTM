"""
Entry point: Phase 1 - Full ECSD Training (§4 of ECSD proposal).

Orchestrates the three-way adaptive training:
  - EC-OPSD for all-wrong samples (pass@k = 0)
  - GRPO for partially-correct samples (0 < pass@k < 1)
  - Skip for all-correct samples (pass@k = 1)

Usage:
    python train_ecsd.py \
        --model_name_or_path /path/to/model \
        --pass_rate_file pass_rates.json \
        --output_dir ./ecsd_output
"""

import argparse
import os
import sys

from ecsd.trainers.ecsd_trainer import ECSDConfig, ECSDOrchestrator


def parse_args():
    parser = argparse.ArgumentParser(description="ECSD Phase 1 Training")

    # Model
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--torch_dtype", type=str, default="bfloat16")
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2")

    # LoRA
    parser.add_argument("--use_peft", action="store_true", default=True)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_target_modules", nargs="+",
                        default=["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"])

    # Training
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--max_grad_norm", type=float, default=0.1)
    parser.add_argument("--num_train_epochs", type=int, default=30)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--max_steps", type=int, default=-1)

    # Generation
    parser.add_argument("--max_completion_length", type=int, default=1024)
    parser.add_argument("--max_length", type=int, default=20000)
    parser.add_argument("--temperature", type=float, default=1.1)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)

    # EC-OPSD
    parser.add_argument("--beta", type=float, default=0.5,
                        help="JSD weight. 0=forward KL, 0.5=standard JSD, 1=reverse KL")
    parser.add_argument("--jsd_token_clip", type=float, default=0.05)
    parser.add_argument("--fixed_teacher", action="store_true", default=True)
    parser.add_argument("--max_error_trajectory_tokens", type=int, default=512)
    parser.add_argument("--max_experience_summary_tokens", type=int, default=1024)
    parser.add_argument("--max_error_trajectories", type=int, default=2)

    # Pass rate
    parser.add_argument("--pass_rate_file", type=str, default=None,
                        help="Pre-computed pass rate file. If not provided, will estimate.")
    parser.add_argument("--rollout_k", type=int, default=8)
    parser.add_argument("--pass_rate_update_freq", type=int, default=50)

    # GRPO
    parser.add_argument("--grpo_clip_epsilon", type=float, default=0.2)
    parser.add_argument("--grpo_kl_coef", type=float, default=0.001)

    # Output
    parser.add_argument("--output_dir", type=str, default="./ecsd_output")
    parser.add_argument("--save_steps", type=int, default=25)
    parser.add_argument("--logging_steps", type=int, default=2)

    # WandB
    parser.add_argument("--wandb_project", type=str, default="ECSD")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--run_config", type=str, default=None)

    # vLLM
    parser.add_argument("--use_vllm", action="store_true", default=True)
    parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.6)
    parser.add_argument("--vllm_tensor_parallel_size", type=int, default=1)

    return parser.parse_args()


def main():
    args = parse_args()

    # Build config from args
    config = ECSDConfig(
        model_name_or_path=args.model_name_or_path,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        use_peft=args.use_peft,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_target_modules=args.lora_target_modules,
        learning_rate=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        max_steps=args.max_steps,
        max_completion_length=args.max_completion_length,
        max_length=args.max_length,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        beta=args.beta,
        jsd_token_clip=args.jsd_token_clip,
        fixed_teacher=args.fixed_teacher,
        max_error_trajectory_tokens=args.max_error_trajectory_tokens,
        max_experience_summary_tokens=args.max_experience_summary_tokens,
        max_error_trajectories=args.max_error_trajectories,
        rollout_k=args.rollout_k,
        pass_rate_update_freq=args.pass_rate_update_freq,
        grpo_clip_epsilon=args.grpo_clip_epsilon,
        grpo_kl_coef=args.grpo_kl_coef,
        output_dir=args.output_dir,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        run_config=args.run_config,
        use_vllm=args.use_vllm,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
        pass_rate_file=args.pass_rate_file,
    )

    # Run orchestrator
    orchestrator = ECSDOrchestrator(config)
    orchestrator.run()


if __name__ == "__main__":
    main()
