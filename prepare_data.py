"""
Step 1: Convert raw jsonl (gsm8k, math) to verl-compatible parquet format.

Output columns:
  - data_source: str (used by reward function routing)
  - prompt: list[dict] (chat format)
  - ability: str
  - reward_model: dict with ground_truth & style
  - extra_info: dict with question & answer (for SFT)
"""

import json
import argparse
import pandas as pd
from pathlib import Path


SYSTEM_PROMPT = ""


def load_gsm8k(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            # extract final numeric answer after ####
            answer_text = item["answer"]
            final_answer = answer_text.split("####")[-1].strip() if "####" in answer_text else answer_text
            question = item["question"]

            rows.append({
                "data_source": "openai/gsm8k",
                "prompt": [{"role": "user", "content": question + " Let's think step by step and output the final answer within \\boxed{}."}],
                "ability": "math",
                "reward_model": {"ground_truth": final_answer, "style": "rule"},
                "extra_info": {
                    "question": question + " Let's think step by step and output the final answer within \\boxed{}.",
                    "answer": answer_text,
                    "split": "train",
                },
            })
    return rows


def load_math(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            question = item["problem"]
            solution = item.get("solution", "")
            answer = item.get("answer", "")

            rows.append({
                "data_source": "lighteval/MATH",
                "prompt": [{"role": "user", "content": question + " Let's think step by step and output the final answer within \\boxed{}."}],
                "ability": "math",
                "reward_model": {"ground_truth": answer, "style": "rule"},
                "extra_info": {
                    "question": question + " Let's think step by step and output the final answer within \\boxed{}.",
                    "answer": solution,
                    "split": "train",
                },
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/gwj_sdc/zyh/GFT/DFT/math_evaluation/data")
    parser.add_argument("--output_dir", type=str, default="/home/gwj_sdc/zyh/z_guided/data")
    parser.add_argument("--datasets", nargs="+", default=["gsm8k", "math"])
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for ds_name in args.datasets:
        ds_dir = Path(args.data_dir) / ds_name
        train_path = ds_dir / "train.jsonl"
        if not train_path.exists():
            print(f"[WARN] {train_path} not found, skip.")
            continue

        if ds_name == "gsm8k":
            rows = load_gsm8k(str(train_path))
        elif ds_name == "math":
            rows = load_math(str(train_path))
        else:
            print(f"[WARN] Unknown dataset {ds_name}, skip.")
            continue

        print(f"[INFO] Loaded {len(rows)} samples from {ds_name}")
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    print(f"[INFO] Total samples: {len(df)}")
    print(f"[INFO] Columns: {df.columns.tolist()}")
    print(f"[INFO] data_source distribution:\n{df['data_source'].value_counts()}")

    # Save combined
    out_path = out_dir / "train_all.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[INFO] Saved to {out_path}")

    # Also save per-dataset for reference
    for ds_name in df["data_source"].unique():
        sub = df[df["data_source"] == ds_name]
        safe_name = ds_name.replace("/", "_")
        sub.to_parquet(out_dir / f"train_{safe_name}.parquet", index=False)
        print(f"[INFO] Saved {len(sub)} samples to train_{safe_name}.parquet")


if __name__ == "__main__":
    main()
