"""Generate experience summaries (纠错经验总结) for ECSD.

Input: parquet produced by generate_rollouts_and_split.py (all_wrong.parquet / partial.parquet)
Each row contains:
  - index, question, ground_truth
  - completions: list[str]
  - rewards: list[float]

This script:
  1) selects representative error trajectories from incorrect completions
  2) builds an experience summarization prompt
  3) uses vLLM to generate an experience_summary
  4) quality filters summaries
  5) saves parquet with summaries

Outputs are written under --out_dir.
"""

import argparse
import os
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecsd.utils.experience import select_error_trajectories, filter_experience_summary
from ecsd.utils.prompts import build_experience_summary_prompt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--input_parquet", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)

    p.add_argument("--gpus", type=int, default=1, help="vLLM tensor_parallel_size")
    p.add_argument("--batch_size", type=int, default=32)

    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_tokens", type=int, default=1024)

    p.add_argument("--max_error_trajectories", type=int, default=2)
    p.add_argument("--max_error_trajectory_tokens", type=int, default=512)

    p.add_argument("--min_summary_tokens", type=int, default=30)
    p.add_argument("--max_bleu4_overlap", type=float, default=0.5)

    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from vllm import LLM, SamplingParams

    table = pq.read_table(args.input_parquet)
    rows = table.to_pylist()

    llm = LLM(
        model=args.model_path,
        tokenizer=args.model_path,
        tensor_parallel_size=args.gpus,
        gpu_memory_utilization=0.9,
        max_model_len=max(4096, args.max_tokens + 1024),
        trust_remote_code=True,
    )

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        n=1,
    )

    # Build prompts
    prompts: list[str] = []
    metas: list[dict[str, Any]] = []

    for r in rows:
        # r: {index, question, ground_truth, completions, rewards, ...}
        question = r.get("question", "")
        ground_truth = r.get("ground_truth", "")
        completions = r.get("completions", []) or []
        rewards = r.get("rewards", []) or []

        error_rollouts = [c for c, rew in zip(completions, rewards) if float(rew) <= 0.0]
        selected_errors = select_error_trajectories(
            rollout_texts=error_rollouts,
            max_trajectories=args.max_error_trajectories,
            max_tokens_per_trajectory=args.max_error_trajectory_tokens,
            tokenizer=None,
        )

        prompt = build_experience_summary_prompt(
            problem=question,
            error_trajectories=selected_errors,
            ground_truth=ground_truth,
        )

        prompts.append(prompt)
        metas.append(
            {
                "index": r.get("index"),
                "question": question,
                "ground_truth": ground_truth,
                "selected_error_trajectories": selected_errors,
                "pass_rate": r.get("pass_rate"),
            }
        )

    # Generate summaries in batches
    out_rows: list[dict[str, Any]] = []

    for i in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[i : i + args.batch_size]
        outputs = llm.generate(batch_prompts, sampling)
        outputs = sorted(outputs, key=lambda x: int(x.request_id))
        texts = [o.outputs[0].text for o in outputs]

        for meta, summary in zip(metas[i : i + args.batch_size], texts):
            valid, reason = filter_experience_summary(
                summary=summary,
                ground_truth=meta["ground_truth"],
                tokenizer=None,
                min_tokens=args.min_summary_tokens,
                max_bleu4_overlap=args.max_bleu4_overlap,
            )
            out_rows.append(
                {
                    **meta,
                    "experience_summary": summary,
                    "summary_valid": bool(valid),
                    "summary_filter_reason": reason,
                }
            )

    out_path = os.path.join(args.out_dir, "experience_summaries.parquet")
    pq.write_table(pa.Table.from_pylist(out_rows), out_path)

    n_total = len(out_rows)
    n_valid = sum(1 for r in out_rows if r["summary_valid"])
    print("\n==== Done ====")
    print(f"input: {args.input_parquet}")
    print(f"output: {out_path}")
    print(f"total: {n_total}")
    print(f"valid: {n_valid} ({(n_valid / max(1, n_total)):.1%})")


if __name__ == "__main__":
    main()
