"""
Entry point: Estimate pass rates for the training dataset.

This is a standalone script that generates k rollouts per sample,
verifies answers, and saves pass rates to disk for use by the ECSD trainer.

Usage:
    python estimate_pass_rate.py \
        --model_name_or_path /path/to/model \
        --output_file pass_rates.json \
        --k 8 \
        --temperature 1.0
"""

import argparse
import os

from transformers import AutoTokenizer

from ecsd.data.dataset import load_math_dataset
from ecsd.data.pass_rate_tracker import estimate_pass_rates_vllm


def parse_args():
    parser = argparse.ArgumentParser(description="Estimate pass rates for ECSD")
    parser.add_argument("--model_name_or_path", type=str, required=True,
                        help="Path to the model for rollout generation")
    parser.add_argument("--dataset_name", type=str,
                        default="siyanzhao/Openthoughts_math_30k_opsd",
                        help="HuggingFace dataset name or local path")
    parser.add_argument("--output_file", type=str, default="pass_rates.json",
                        help="Output path for pass rate data")
    parser.add_argument("--k", type=int, default=8,
                        help="Number of rollouts per sample")
    parser.add_argument("--max_completion_length", type=int, default=16000,
                        help="Max tokens per completion")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95,
                        help="Top-p sampling parameter")
    parser.add_argument("--tensor_parallel_size", type=int, default=1,
                        help="vLLM tensor parallelism")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85,
                        help="vLLM GPU memory fraction")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size for vLLM generation")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    dataset = load_math_dataset(dataset_name=args.dataset_name)

    # Estimate pass rates
    tracker = estimate_pass_rates_vllm(
        dataset=dataset,
        tokenizer=tokenizer,
        model_path=args.model_name_or_path,
        k=args.k,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        batch_size=args.batch_size,
    )

    # Save results
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    tracker.save(args.output_file)
    print(f"\nPass rates saved to: {args.output_file}")

    # Print summary
    stats = tracker.get_statistics()
    print(f"\n{'='*60}")
    print(f"PASS RATE ESTIMATION SUMMARY")
    print(f"{'='*60}")
    print(f"  Total samples:      {stats['total_samples']}")
    print(f"  EC-OPSD (pass=0):   {stats['ec_opsd_count']} ({stats.get('ec_opsd_ratio', 0):.1%})")
    print(f"  GRPO (0<pass<1):    {stats['grpo_count']} ({stats.get('grpo_ratio', 0):.1%})")
    print(f"  Skip (pass=1):      {stats['skip_count']} ({stats.get('skip_ratio', 0):.1%})")
    print(f"  Mean pass rate:     {stats.get('mean_pass_rate', 0):.3f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
