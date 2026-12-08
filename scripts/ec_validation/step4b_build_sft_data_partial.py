"""
Step 4b: Build three-way SFT comparison data for partial questions.

Creates three matched datasets from the same question set:
  1. ec_partial_sft     — EC teacher solutions (conditioned on error summary)
  2. sd_partial_sft     — Best correct Stage B response (standard self-distillation)
  3. expert_partial_sft — Expert CoT

All three use the same standard question prompt (no hint at train time).
Only questions with at least 1 correct EC solution are included.

Input:
  data/ec_validation/ec_solutions_partial_{train,val}.jsonl
  (output of step3 run on partial_questions input)

Output:
  data/ec_validation/ec_partial_sft_{train,val}.parquet
  data/ec_validation/sd_partial_sft_{train,val}.parquet
  data/ec_validation/expert_partial_sft_{train,val}.parquet
  data/ec_validation/ec_partial_stats.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd


MATH_USER_TEMPLATE = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)


def build_row(question: str, solution: str, ground_truth: str, source: str,
              split: str = "train") -> dict:
    prompt_text = MATH_USER_TEMPLATE.format(question=question)
    return {
        "data_source": source,
        "prompt": [{"role": "user", "content": prompt_text}],
        "ability": "math",
        "reward_model": {"ground_truth": str(ground_truth), "style": "rule"},
        "extra_info": {
            "question": prompt_text,
            "answer": solution,
            "split": split,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/ec_validation")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    stats = {}

    for split in ("train", "val"):
        inp = data_dir / f"ec_solutions_partial_{split}.jsonl"
        if not inp.exists():
            print(f"[WARN] {inp} not found, skipping.")
            continue

        items = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]
        print(f"\n[{split}] {len(items)} questions with EC solutions")

        ec_rows, sd_rows, expert_rows = [], [], []
        for it in items:
            q, gt, src = it["question"], it["ground_truth"], it["source"]
            ec_rows.append(build_row(q, it["best_ec_solution"], gt, src, split))
            sd_rows.append(build_row(q, it["best_sd_solution"], gt, src, split))
            expert_rows.append(build_row(q, it["expert_cot"], gt, src, split))

        for name, rows in [("ec_partial", ec_rows), ("sd_partial", sd_rows), ("expert_partial", expert_rows)]:
            df = pd.DataFrame(rows)
            out = data_dir / f"{name}_sft_{split}.parquet"
            df.to_parquet(out, index=False)
            print(f"  {name:20s} → {out}  ({len(df)} rows)")

        stats[split] = {
            "n_questions": len(items),
            "avg_ec_pass_rate": sum(it["ec_pass_rate"] for it in items) / len(items),
            "avg_sd_pass_rate": sum(it.get("pass_rate", 0) for it in items) / len(items),
        }

    out_stats = data_dir / "ec_partial_stats.json"
    with open(out_stats, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\nStats → {out_stats}")
    print(json.dumps(stats.get("train", {}), indent=2))


if __name__ == "__main__":
    main()
