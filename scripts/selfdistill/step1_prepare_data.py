"""
Step 1: Sample NuminaMath-Cot-Distillation-100K and prepare:
  (A) Expert SFT data: (question, teacher_model_answer) pairs
  (B) Self-distill inference prompts: each prompt = question + teacher CoT hint,
      asking 1.5B model to retell in its own words.

Data source distribution in 100K:
  cn_k12: 34514  (Chinese HS, easier)
  orca_math: 20210 (applied, easier)
  synthetic_math: 20072 (mixed)
  olympiads: 15813 (hard)
  synthetic_amc: 5358 (competition, medium)
  aops_forum: 3181 (hard)
  math: 1012
  gsm8k: 1008
  amc_aime: 457 (hardest)

Output:
  data/numina/sampled_raw.parquet      - sampled subset with metadata
  data/numina/expert_sft_train.parquet - Expert SFT training set
  data/numina/expert_sft_val.parquet   - Expert SFT validation set
  data/numina/selfdistill_prompts.jsonl - prompts for vLLM inference
"""

import argparse
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path


# Pure rejection-sampling: no expert CoT hint at all.
# Model is asked in the exact same format as SFT training and evaluation,
# so there is zero distribution mismatch between inference, training, and test.
SELFDISTILL_USER_TEMPLATE = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)

MATH_SYSTEM = ""

MATH_USER_TEMPLATE = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)

TARGET_PER_SOURCE = {
    "cn_k12":       1200,
    "orca_math":    700,
    "synthetic_math": 700,
    "olympiads":    1000,
    "synthetic_amc": 500,
    "aops_forum":   500,
    "math":         300,
    "gsm8k":        300,
    "amc_aime":     200,
}


def pick_teacher_cot(model_answers, rng: random.Random) -> str:
    """Randomly pick one of the 8 teacher-distilled responses."""
    if isinstance(model_answers, np.ndarray):
        answers = model_answers.tolist()
    elif isinstance(model_answers, list):
        answers = model_answers
    else:
        answers = [str(model_answers)]
    valid = [a for a in answers if a and len(a.strip()) > 50]
    if not valid:
        return ""
    return rng.choice(valid)


def build_verl_row(question: str, answer_cot: str, ground_truth: str, data_source: str) -> dict:
    """Build a verl-compatible parquet row for SFT."""
    prompt_text = MATH_USER_TEMPLATE.format(question=question)
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": prompt_text}],
        "ability": "math",
        "reward_model": {"ground_truth": ground_truth, "style": "rule"},
        "extra_info": {
            "question": prompt_text,
            "answer": answer_cot,
            "split": "train",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_parquet", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/Numinamath/NuminaMath-Cot-Distillation-100K.parquet")
    parser.add_argument("--output_dir", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/numina")
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading {args.input_parquet} ...")
    df = pd.read_parquet(args.input_parquet)
    print(f"[INFO] Total rows: {len(df)}")
    print(f"[INFO] Source distribution:\n{df['source'].value_counts().to_string()}")

    sampled_rows = []
    for source, target_n in TARGET_PER_SOURCE.items():
        sub = df[df["source"] == source]
        actual_n = min(target_n, len(sub))
        sampled = sub.sample(n=actual_n, random_state=args.seed)
        sampled_rows.append(sampled)
        print(f"  {source}: sampled {actual_n} / {len(sub)}")

    df_sampled = pd.concat(sampled_rows, ignore_index=True)
    df_sampled = df_sampled.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    print(f"\n[INFO] Total sampled: {len(df_sampled)}")

    df_sampled.to_parquet(out_dir / "sampled_raw.parquet", index=False)
    print(f"[INFO] Saved sampled_raw.parquet")

    expert_rows = []
    selfdistill_prompts = []

    skipped = 0
    for idx, row in df_sampled.iterrows():
        ei = row["extra_info"]
        question = ei.get("question", "")
        ground_truth = row["reward_model"].get("ground_truth", "") if isinstance(row["reward_model"], dict) else ""
        model_answers = ei.get("model_answer", None)

        if not question or model_answers is None:
            skipped += 1
            continue

        teacher_cot = pick_teacher_cot(model_answers, rng)
        if not teacher_cot:
            skipped += 1
            continue

        expert_rows.append(build_verl_row(question, teacher_cot, ground_truth, row["source"]))

        selfdistill_user = SELFDISTILL_USER_TEMPLATE.format(question=question)
        selfdistill_prompts.append({
            "idx": int(idx),
            "question": question,
            "ground_truth": ground_truth,
            "source": row["source"],
            "messages": [
                {"role": "user", "content": selfdistill_user},
            ],
        })

    print(f"[INFO] Skipped {skipped} rows (missing question or model_answer)")
    print(f"[INFO] Expert rows: {len(expert_rows)}, Self-distill prompts: {len(selfdistill_prompts)}")

    n_val = max(1, int(len(expert_rows) * args.val_ratio))
    shuffle_idx = list(range(len(expert_rows)))
    rng.shuffle(shuffle_idx)
    val_idx_set = set(shuffle_idx[:n_val])
    train_idx_set = set(shuffle_idx[n_val:])

    expert_train = [expert_rows[i] for i in sorted(train_idx_set)]
    expert_val = [expert_rows[i] for i in sorted(val_idx_set)]

    pd.DataFrame(expert_train).to_parquet(out_dir / "expert_sft_train.parquet", index=False)
    pd.DataFrame(expert_val).to_parquet(out_dir / "expert_sft_val.parquet", index=False)
    print(f"[INFO] Expert SFT: train={len(expert_train)}, val={len(expert_val)}")

    # Self-distill prompts: use same val split indices (by original idx)
    val_orig_idxs = {expert_rows[i]["extra_info"]["question"][:50] for i in sorted(val_idx_set)}
    sd_train = [p for p in selfdistill_prompts
                if p["question"][:50] not in val_orig_idxs]
    sd_val = [p for p in selfdistill_prompts
              if p["question"][:50] in val_orig_idxs]

    sd_train_path = out_dir / "selfdistill_prompts_train.jsonl"
    sd_val_path = out_dir / "selfdistill_prompts_val.jsonl"
    with open(sd_train_path, "w") as f:
        for item in sd_train:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(sd_val_path, "w") as f:
        for item in sd_val:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[INFO] Self-distill prompts: train={len(sd_train)}, val={len(sd_val)}")
    print(f"[INFO] Saved to {out_dir}")
    print("[DONE] Step 1 complete.")
    print(f"\nNext: run step2_run_inference.py to generate self-distilled responses.")


if __name__ == "__main__":
    main()
