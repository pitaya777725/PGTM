"""
Generate k rollouts per NuminaMath question to identify all_wrong / partial / all_correct.

Uses transformers batch generation (left-padding) without vLLM.
Output: parquet with columns:
  idx, question, ground_truth, completions, rewards, pass_rate
Splits saved under --out_dir:
  all_wrong.parquet   (pass_rate == 0)
  partial.parquet     (0 < pass_rate < 1)
  all_correct.parquet (pass_rate == 1)
"""

import argparse
import json
import os
import re

import pandas as pd
from transformers import AutoTokenizer


# ── Prompt ────────────────────────────────────────────────────────────────────

def build_student_prompt(question: str, tokenizer) -> str:
    messages = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
        {"role": "user",   "content": question + "\nLet's think step by step and output the final answer within \\boxed{}."},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ── Answer verification ────────────────────────────────────────────────────────

def extract_boxed(text: str) -> str:
    pattern = r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"
    matches = re.findall(pattern, text)
    return matches[-1].strip() if matches else ""


def normalize(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.replace(",", "").replace(" ", "")
    try:
        return str(float(s))
    except ValueError:
        return s


def is_correct(pred: str, gt: str) -> bool:
    try:
        from math_verify import verify, parse
        return bool(verify(parse(gt), parse(pred)))
    except Exception:
        pass
    p, g = normalize(extract_boxed(pred)), normalize(gt)
    if not p:
        p = normalize(pred.split("\n")[-1])
    return p == normalize(g) or p == g


# ── Batched generation ────────────────────────────────────────────────────────

def generate_all_vllm(model_path, prompts, args):
    """Generate all completions in one vLLM call."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        max_model_len=4096,
        trust_remote_code=True,
        dtype="bfloat16",
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        n=1,
    )
    outputs = llm.generate(prompts, sampling)
    return [o.outputs[0].text for o in outputs]


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path",   type=str, required=True)
    p.add_argument("--data_path",    type=str, required=True,
                   help="NuminaMath JSONL with fields: question, ground_truth")
    p.add_argument("--out_dir",      type=str, required=True)
    p.add_argument("--k",            type=int, default=2, help="rollouts per question")
    p.add_argument("--batch_size",   type=int, default=8)
    p.add_argument("--max_prompt_length", type=int, default=2048)
    p.add_argument("--max_new_tokens",    type=int, default=512)
    p.add_argument("--temperature",  type=float, default=1.0)
    p.add_argument("--top_p",        type=float, default=0.95)
    p.add_argument("--start",        type=int, default=0)
    p.add_argument("--end",          type=int, default=-1)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading tokenizer from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load data
    with open(args.data_path) as f:
        records = [json.loads(l) for l in f]

    end = len(records) if args.end < 0 else args.end
    records = records[args.start:end]
    print(f"Processing {len(records)} questions (idx {args.start}-{end}), k={args.k}")

    # Build flat prompt list: each question repeated k times
    flat_prompts = []
    for r in records:
        prompt = build_student_prompt(r["question"], tokenizer)
        for _ in range(args.k):
            flat_prompts.append(prompt)

    total = len(flat_prompts)
    print(f"Generating {total} completions via vLLM...", flush=True)
    all_completions = generate_all_vllm(args.model_path, flat_prompts, args)
    print(f"Generation done ({len(all_completions)} completions)", flush=True)

    # Group by question
    idx = 0
    for r in records:
        completions = all_completions[idx:idx + args.k]
        idx += args.k

        gt = r.get("ground_truth", "")
        rewards = [1.0 if is_correct(c, gt) else 0.0 for c in completions]
        pass_rate = sum(rewards) / len(rewards)

        results.append({
            "idx":        r.get("idx", -1),
            "question":   r["question"],
            "ground_truth": gt,
            "completions": completions,
            "rewards":    rewards,
            "pass_rate":  pass_rate,
        })

    df = pd.DataFrame(results)
    out_path = os.path.join(args.out_dir, f"rollouts_{args.start}_{end}.parquet")
    df.to_parquet(out_path, index=False)
    print(f"\nSaved {len(df)} rows → {out_path}")

    # Split
    all_wrong   = df[df["pass_rate"] == 0.0]
    partial     = df[(df["pass_rate"] > 0.0) & (df["pass_rate"] < 1.0)]
    all_correct = df[df["pass_rate"] == 1.0]
    print(f"  all_wrong:   {len(all_wrong)} ({100*len(all_wrong)/len(df):.1f}%)")
    print(f"  partial:     {len(partial)} ({100*len(partial)/len(df):.1f}%)")
    print(f"  all_correct: {len(all_correct)} ({100*len(all_correct)/len(df):.1f}%)")

    all_wrong.to_parquet(  os.path.join(args.out_dir, "all_wrong.parquet"),   index=False)
    partial.to_parquet(    os.path.join(args.out_dir, "partial.parquet"),     index=False)
    all_correct.to_parquet(os.path.join(args.out_dir, "all_correct.parquet"), index=False)
    print("Done.")


if __name__ == "__main__":
    main()
