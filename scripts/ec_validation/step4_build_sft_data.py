"""
Step 4: Build SFT parquet data for EC-SFT and Expert-Hard-SFT comparison.

Input:
  data/ec_validation/ec_solutions_{train,val}.jsonl

Output:
  data/ec_validation/ec_sft_{train,val}.parquet         — EC teacher solutions
  data/ec_validation/expert_hard_sft_{train,val}.parquet — matched expert CoT (same questions)
  data/ec_validation/ec_stats.json                       — dataset statistics

Both datasets use the SAME set of questions and the SAME standard prompt
(no hint), differing only in the SFT target (EC solution vs expert_cot).
"""

import argparse
import json
from pathlib import Path

import pandas as pd


MATH_USER_TEMPLATE = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)

SYSTEM_PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


def build_verl_row(question: str, solution: str, ground_truth: str, source: str) -> dict:
    """Build a row compatible with the verl SFT parquet format used in z_guided."""
    prompt_text = MATH_USER_TEMPLATE.format(question=question)
    messages = [
        {"role": "user", "content": prompt_text},
        {"role": "assistant", "content": solution},
    ]
    return {
        "data_source": source,
        "prompt": [{"role": "user", "content": prompt_text}],
        "messages": messages,
        "ground_truth": str(ground_truth),
        "extra_info": json.dumps({}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/ec_validation")
    parser.add_argument("--val_split_name", default="val",
                        help="Name of val split file (val or test)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    stats = {}

    for split in ("train", "val"):
        inp = data_dir / f"ec_solutions_{split}.jsonl"
        if not inp.exists():
            print(f"[WARN] {inp} not found, skipping {split}.")
            continue

        items = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]
        print(f"\n[{split}] {len(items)} questions with EC solutions")

        ec_rows = []
        expert_rows = []
        for it in items:
            q = it["question"]
            gt = it["ground_truth"]
            src = it["source"]

            ec_rows.append(build_verl_row(q, it["best_ec_solution"], gt, src))
            expert_rows.append(build_verl_row(q, it["expert_cot"], gt, src))

        df_ec = pd.DataFrame(ec_rows)
        df_expert = pd.DataFrame(expert_rows)

        out_ec = data_dir / f"ec_sft_{split}.parquet"
        out_expert = data_dir / f"expert_hard_sft_{split}.parquet"
        df_ec.to_parquet(out_ec, index=False)
        df_expert.to_parquet(out_expert, index=False)

        print(f"  EC SFT   → {out_ec}  ({len(df_ec)} rows)")
        print(f"  Expert   → {out_expert}  ({len(df_expert)} rows)")

        stats[split] = {
            "n_questions": len(items),
            "avg_ec_pass_rate": sum(it["ec_pass_rate"] for it in items) / len(items),
            "source_counts": {
                src: sum(1 for it in items if it["source"] == src)
                for src in set(it["source"] for it in items)
            },
        }

    stats_path = data_dir / "ec_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\nStats → {stats_path}")
    print(json.dumps(stats.get("train", {}), indent=2))


if __name__ == "__main__":
    main()
