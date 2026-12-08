"""
Step 1 (Hint variant): Sample NuminaMath and prepare hint-based self-distillation prompts.

Key difference from step1_prepare_data.py:
  - Each self-distillation prompt includes the expert CoT as a reference in the user message,
    asking the model to generate its OWN step-by-step solution (not copy the expert).
  - Sampling is biased toward medium difficulty (more cn_k12/orca_math, less amc_aime)
    to maximize the number of successful (correct) self-distilled responses.
  - Each prompt item stores 'expert_cot' so step3 can build a matched expert SFT set
    without needing to look up sampled_raw.parquet.

Hypothesis being tested:
  SFT on model's own guided solution > SFT on expert CoT directly,
  because the self-generated solution is on-policy w.r.t. the model's distribution.

Output (in --output_dir, default data/numina_hint/):
  sampled_raw.parquet                     - raw sampled rows (reference)
  expert_hint_sft_train.parquet           - full expert SFT (all sampled questions)
  expert_hint_sft_val.parquet
  selfdistill_hint_prompts_train.jsonl    - hint prompts for step2 inference
  selfdistill_hint_prompts_val.jsonl
"""

import argparse
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path


# Hint prompt uses pure ICL (in-context learning) format:
#   1. Show the problem + expert solution as a worked example
#   2. Repeat the problem with the standard math-eval suffix
#   3. Model continues by generating its own solution in the same style
#
# Why ICL instead of instruction-following format:
#   - Base model doesn't understand chat roles / instructions like
#     "Solve the following..." or "A reference solution is provided..."
#   - These instruction strings get echoed verbatim as the response
#   - ICL format (Q → A → Q →) is natural for base models; they extend the pattern
#   - Stage 1 model (Expert SFT) also handles ICL well and won't echo
SELFDISTILL_HINT_USER_TEMPLATE = (
    "{question}\n\n"
    "{expert_cot}\n\n"
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."  
)

MATH_USER_TEMPLATE = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)

# Biased toward medium difficulty to maximise correct-response yield:
#   - cn_k12, orca_math, synthetic_math: easy-medium → high success rate with hint
#   - olympiads, synthetic_amc: medium-hard → still manageable with hint
#   - aops_forum, math: harder, keep moderate count
#   - amc_aime: very hard, minimal (model unlikely to succeed even with hint)
TARGET_PER_SOURCE = {
    "cn_k12":         1500,
    "orca_math":       900,
    "synthetic_math":  800,
    "olympiads":       500,
    "synthetic_amc":   500,
    "math":            400,
    "aops_forum":      300,
    "gsm8k":           300,
    "amc_aime":        100,
}


def pick_teacher_cot(model_answers, rng: random.Random) -> str:
    """Randomly pick one of the teacher-distilled responses."""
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
                        default="/home/gwj_sdc/zyh/z_guided/data/numina_hint")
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
        ground_truth = (
            row["reward_model"].get("ground_truth", "")
            if isinstance(row["reward_model"], dict) else ""
        )
        model_answers = ei.get("model_answer", None)

        if not question or model_answers is None:
            skipped += 1
            continue

        teacher_cot = pick_teacher_cot(model_answers, rng)
        if not teacher_cot:
            skipped += 1
            continue

        expert_rows.append(build_verl_row(question, teacher_cot, ground_truth, row["source"]))

        hint_user = SELFDISTILL_HINT_USER_TEMPLATE.format(
            question=question,
            expert_cot=teacher_cot,
        )
        selfdistill_prompts.append({
            "idx": int(idx),
            "question": question,
            "ground_truth": ground_truth,
            "source": row["source"],
            "expert_cot": teacher_cot,      # stored for matched expert alignment in step3
            "messages": [{"role": "user", "content": hint_user}],
        })

    print(f"[INFO] Skipped {skipped} rows (missing question or model_answer)")
    print(f"[INFO] Expert rows: {len(expert_rows)}, Self-distill prompts: {len(selfdistill_prompts)}")

    # expert_rows[i] and selfdistill_prompts[i] always correspond to the same sample
    # (both added or both skipped in the same loop iteration)
    n_total = len(expert_rows)
    n_val = max(1, int(n_total * args.val_ratio))
    shuffle_idx = list(range(n_total))
    rng.shuffle(shuffle_idx)
    val_set = set(shuffle_idx[:n_val])
    train_set = set(shuffle_idx[n_val:])

    expert_train = [expert_rows[i] for i in sorted(train_set)]
    expert_val = [expert_rows[i] for i in sorted(val_set)]
    sd_train = [selfdistill_prompts[i] for i in sorted(train_set)]
    sd_val = [selfdistill_prompts[i] for i in sorted(val_set)]

    pd.DataFrame(expert_train).to_parquet(out_dir / "expert_hint_sft_train.parquet", index=False)
    pd.DataFrame(expert_val).to_parquet(out_dir / "expert_hint_sft_val.parquet", index=False)
    print(f"[INFO] Expert SFT (full set): train={len(expert_train)}, val={len(expert_val)}")

    for split, prompts in [("train", sd_train), ("val", sd_val)]:
        path = out_dir / f"selfdistill_hint_prompts_{split}.jsonl"
        with open(path, "w") as f:
            for item in prompts:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[INFO] Self-distill hint prompts ({split}): {len(prompts)} -> {path}")

    print("\n[DONE] Step 1 (hint variant) complete.")
    print(f"Total questions: {n_total}  (train={len(sd_train)}, val={len(sd_val)})")
    print(f"\nNext: bash scripts/selfdistill/run_hint_sd_pipeline.sh step2")


if __name__ == "__main__":
    main()
