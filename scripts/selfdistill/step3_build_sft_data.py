"""
Step 3: Filter self-distilled responses and build final SFT parquets.

Filtering criteria:
  1. Response must contain \\boxed{} (valid format)
  2. Optional (--strict): extracted answer must match ground_truth

Rejection-sampling mode (--rs):
  Input:  selfdistill_responses_rs_{split}.jsonl  (each item has 'responses' list)
  For each question, tries all responses; keeps questions that have at least
  one correct answer, picks one correct response at random.
  Also outputs a matched expert SFT file (same question set).

Output:
  Vanilla:  selfdistill_sft_{split}.parquet
  RS mode:  selfdistill_rs_sft_{split}.parquet
            expert_matched_sft_{split}.parquet
  Stats:    filter_stats.json
"""

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd


MATH_USER_TEMPLATE = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed")
    if idx < 0:
        return ""
    i = idx
    depth = 0
    right = None
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                right = i
                break
        i += 1
    if right is None:
        return ""
    inner = text[idx + len("\\boxed{"):right]
    return inner.strip()


def answers_match(pred: str, gt: str) -> bool:
    """Check if predicted answer matches ground truth.
    Tries math_verify first (handles symbolic equivalence), falls back to
    string/numeric comparison.
    """
    pred = pred.strip()
    gt = gt.strip()
    # Try math_verify (handles symbolic equivalence like 4\pi == 4 \pi)
    try:
        from math_verify import verify, parse
        if verify(parse(gt), parse(pred)):
            return True
    except Exception:
        pass
    # Fallback: normalised string match
    p = pred.replace(" ", "").replace("\\,", "").replace("\\;", "").lower()
    g = gt.replace(" ", "").replace("\\,", "").replace("\\;", "").lower()
    if p == g:
        return True
    try:
        if abs(float(p) - float(g)) < 1e-6:
            return True
    except (ValueError, TypeError):
        pass
    return False


def is_code_response(text: str) -> bool:
    """Return True if the response contains Python code blocks or common code patterns.
    Such responses cause empty eval outputs since code is never executed at test time.
    """
    return (
        "```" in text
        or "print(" in text
        or "def " in text
        or "import " in text
        or "for " in text and "range(" in text
    )


def load_responses(path: str) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def build_verl_row(question: str, response: str, ground_truth: str, source: str) -> dict:
    prompt_text = MATH_USER_TEMPLATE.format(question=question)
    return {
        "data_source": source,
        "prompt": [{"role": "user", "content": prompt_text}],
        "ability": "math",
        "reward_model": {"ground_truth": ground_truth, "style": "rule"},
        "extra_info": {
            "question": prompt_text,
            "answer": response,
            "split": "train",
        },
    }


def process_split(responses: list[dict], strict: bool) -> tuple[list[dict], dict]:
    """Single-response mode (original pipeline)."""
    rows = []
    stats = {"total": len(responses), "no_boxed": 0, "wrong_answer": 0, "kept": 0}

    for item in responses:
        resp = item["response"]
        gt = item.get("ground_truth") or ""
        question = item["question"]
        source = item.get("source", "numina")

        pred = extract_boxed(resp)
        if not pred:
            stats["no_boxed"] += 1
            continue

        if strict and gt:
            if not answers_match(pred, gt):
                stats["wrong_answer"] += 1
                continue

        rows.append(build_verl_row(question, resp, gt, source))
        stats["kept"] += 1

    return rows, stats


def process_split_rs(
    responses: list[dict],
    rng: random.Random,
    no_code: bool = True,
    raw_df: pd.DataFrame = None,
) -> tuple[list[dict], list[dict], dict]:
    """Rejection-sampling mode: multiple responses per question.

    Returns:
        sd_rows      - self-distill SFT rows (one correct response per question)
        expert_rows  - matched expert SFT rows (same question set)
        stats

    Expert CoT source (in priority order):
      1. item['expert_cot'] stored in the response file (hint pipeline)
      2. raw_df lookup via item['idx']  (original pipeline fallback)
    """
    stats = {
        "total_questions": len(responses),
        "no_correct": 0,
        "kept": 0,
        "total_responses": 0,
        "correct_responses": 0,
    }
    sd_rows = []
    expert_rows = []

    idx_to_raw = {i: row for i, row in raw_df.iterrows()} if raw_df is not None else {}

    for item in responses:
        resps = item.get("responses") or [item.get("response", "")]
        gt = item.get("ground_truth") or ""
        question = item["question"]
        source = item.get("source", "numina")
        idx = item.get("idx")
        stats["total_responses"] += len(resps)

        correct = []
        for resp in resps:
            if no_code and is_code_response(resp):
                continue
            pred = extract_boxed(resp)
            if pred and (not gt or answers_match(pred, gt)):
                correct.append(resp)

        stats["correct_responses"] += len(correct)

        if not correct:
            stats["no_correct"] += 1
            continue

        chosen = rng.choice(correct)
        sd_rows.append(build_verl_row(question, chosen, gt, source))

        # Prefer expert_cot stored in response item (hint pipeline),
        # fall back to sampled_raw lookup (original pipeline).
        expert_cot = item.get("expert_cot")
        if not expert_cot and idx in idx_to_raw:
            raw_row = idx_to_raw[idx]
            expert_cot = raw_row["extra_info"].get("answer", "")
        if expert_cot:
            expert_rows.append(build_verl_row(question, expert_cot, gt, source))

        stats["kept"] += 1

    return sd_rows, expert_rows, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/numina")
    parser.add_argument("--output_dir", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/numina")
    parser.add_argument("--strict", action="store_true",
                        help="Also require correct final answer (default: only require \\boxed{})")
    parser.add_argument("--rs", action="store_true",
                        help="Rejection-sampling mode: input has 'responses' list per question")
    parser.add_argument("--no_code", action="store_true", default=True,
                        help="In RS mode, reject responses containing Python code (default: True)")
    parser.add_argument("--input_prefix", type=str, default="selfdistill_responses",
                        help="Prefix for response input files. "
                             "e.g. 'selfdistill_responses' or 'selfdistill_hint_responses'")
    parser.add_argument("--output_prefix", type=str, default="",
                        help="String inserted in output filenames after 'selfdistill_' / 'expert_'. "
                             "e.g. 'hint_' produces selfdistill_hint_rs_sft_*.parquet")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    raw_df = None
    if args.rs:
        raw_path = in_dir / "sampled_raw.parquet"
        if raw_path.exists():
            raw_df = pd.read_parquet(raw_path)
            print(f"[INFO] Rejection-sampling mode. sampled_raw: {len(raw_df)} rows.")
        else:
            print(f"[INFO] Rejection-sampling mode. sampled_raw.parquet not found; "
                  f"will use stored expert_cot from response items.")

    all_stats = {}
    for split in ["train", "val"]:
        suffix = "_rs" if args.rs else ""
        resp_file = in_dir / f"{args.input_prefix}{suffix}_{split}.jsonl"
        if not resp_file.exists():
            print(f"[WARN] {resp_file} not found, skipping.")
            continue

        responses = load_responses(str(resp_file))

        if args.rs:
            sd_rows, expert_rows, stats = process_split_rs(
                responses, rng, no_code=args.no_code, raw_df=raw_df)
            all_stats[split] = stats

            sd_path = out_dir / f"selfdistill_{args.output_prefix}rs_sft_{split}.parquet"
            pd.DataFrame(sd_rows).to_parquet(sd_path, index=False)

            ex_path = out_dir / f"expert_{args.output_prefix}matched_sft_{split}.parquet"
            pd.DataFrame(expert_rows).to_parquet(ex_path, index=False)

            total_q = stats["total_questions"]
            kept = stats["kept"]
            cr = stats["correct_responses"]
            tr = stats["total_responses"]
            print(f"[{split}] questions={total_q}  kept={kept} ({100*kept/max(1,total_q):.1f}%)  "
                  f"responses_correct={cr}/{tr} ({100*cr/max(1,tr):.1f}%)")
            print(f"  -> SD:     {len(sd_rows)} rows to {sd_path}")
            print(f"  -> Expert: {len(expert_rows)} rows to {ex_path}")
        else:
            rows, stats = process_split(responses, strict=args.strict)
            all_stats[split] = stats

            out_path = out_dir / f"selfdistill_sft_{split}.parquet"
            pd.DataFrame(rows).to_parquet(out_path, index=False)

            print(f"[{split}] total={stats['total']}  "
                  f"no_boxed={stats['no_boxed']}  "
                  f"wrong_answer={stats['wrong_answer']}  "
                  f"kept={stats['kept']}  "
                  f"keep_rate={stats['kept']/max(1,stats['total'])*100:.1f}%")
            print(f"  -> Saved {len(rows)} rows to {out_path}")

    stats_path = out_dir / ("filter_stats_rs.json" if args.rs else "filter_stats.json")
    with open(stats_path, "w") as f:
        json.dump(all_stats, f, indent=2, default=str)
    print(f"\n[INFO] Filter stats saved to {stats_path}")
    print("[DONE] Step 3 complete.")
    if args.rs:
        print("\nNext: run matched SFT:")
        print("  bash scripts/selfdistill/run_matched_expert_sft.sh")
        print("  bash scripts/selfdistill/run_selfdistill_rs_sft.sh")
    else:
        print("\nNext: run SFT training scripts.")
        print("  Expert SFT:     bash scripts/selfdistill/run_expert_sft.sh")
        print("  Self-distill SFT: bash scripts/selfdistill/run_selfdistill_sft.sh")


if __name__ == "__main__":
    main()
