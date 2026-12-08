#!/usr/bin/env python3
"""Compute per-question difficulty buckets from self-distillation responses."""

import argparse
import json
from pathlib import Path

import pandas as pd


EASY_DEFAULT = 0.6
MEDIUM_DEFAULT = 0.2
_ECHO_MARKERS = (
    "Solve the following math problem",
    "A reference solution is provided",
)


def load_responses(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed")
    if idx < 0:
        return ""
    depth = 0
    right = None
    for pos in range(idx, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                right = pos
                break
    if right is None:
        return ""
    return text[idx + len("\\boxed{"):right].strip()


def answers_match(pred: str, gt: str) -> bool:
    pred = pred.strip()
    gt = gt.strip()
    if not pred or not gt:
        return False
    try:
        from math_verify import parse, verify

        if verify(parse(gt), parse(pred)):
            return True
    except Exception:
        pass
    norm_pred = pred.replace(" ", "").replace("\\,", "").replace("\\;", "").lower()
    norm_gt = gt.replace(" ", "").replace("\\,", "").replace("\\;", "").lower()
    if norm_pred == norm_gt:
        return True
    try:
        if abs(float(norm_pred) - float(norm_gt)) < 1e-6:
            return True
    except (ValueError, TypeError):
        pass
    return False


def is_code_response(text: str) -> bool:
    lowered = text.lower()
    return (
        "```" in text
        or "print(" in lowered
        or "def " in lowered
        or "import " in lowered
        or ("for " in lowered and "range(" in lowered)
    )


def is_echo_response(text: str, expert_cot: str = "") -> bool:
    head = text.strip()[:120]
    if any(marker in head for marker in _ECHO_MARKERS):
        return True
    if expert_cot:
        prefix = expert_cot.strip()[:60]
        if len(prefix) >= 40 and prefix in head:
            return True
    return False


def bucket_pass_rate(pass_rate: float, easy_thr: float, medium_thr: float) -> str:
    if pass_rate >= easy_thr:
        return "easy"
    if pass_rate >= medium_thr:
        return "medium"
    return "hard"


def process_item(
    item: dict,
    easy_thr: float,
    medium_thr: float,
    filter_code: bool,
    filter_echo: bool,
) -> dict:
    responses = item.get("responses") or [item.get("response", "")]
    total = len(responses)
    gt = item.get("ground_truth", "")
    expert_cot = item.get("expert_cot", "")
    valid = []
    for resp in responses:
        if filter_code and is_code_response(resp):
            continue
        if filter_echo and is_echo_response(resp, expert_cot=expert_cot):
            continue
        valid.append(resp)
    correct = []
    for resp in valid:
        pred = extract_boxed(resp)
        if pred and (not gt or answers_match(pred, gt)):
            correct.append(resp)
    n_valid = len(valid)
    n_correct = len(correct)
    pass_rate = n_correct / n_valid if n_valid else 0.0
    bucket = bucket_pass_rate(pass_rate, easy_thr, medium_thr)
    if n_valid == 0:
        bucket = "hard"
    return {
        "idx": item.get("idx"),
        "question": item.get("question"),
        "ground_truth": gt,
        "source": item.get("source", ""),
        "n_total": total,
        "n_valid": n_valid,
        "n_correct": n_correct,
        "pass_rate": pass_rate,
        "difficulty_bucket": bucket,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/home/gwj_sdc/zyh/z_guided/data/numina_hint",
    )
    parser.add_argument(
        "--input_prefix",
        type=str,
        default="selfdistill_nohint_responses_rs",
    )
    parser.add_argument(
        "--output_prefix",
        type=str,
        default="selfdistill_nohint_difficulty",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--easy_threshold", type=float, default=EASY_DEFAULT)
    parser.add_argument("--medium_threshold", type=float, default=MEDIUM_DEFAULT)
    parser.add_argument("--keep_code", action="store_true")
    parser.add_argument("--keep_echo", action="store_true")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.input_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "easy_threshold": args.easy_threshold,
        "medium_threshold": args.medium_threshold,
        "splits": {},
    }

    for split in args.splits:
        in_path = in_dir / f"{args.input_prefix}_{split}.jsonl"
        if not in_path.exists():
            print(f"[WARN] {in_path} not found, skipping")
            continue
        items = load_responses(in_path)
        records = []
        bucket_counts = {"easy": 0, "medium": 0, "hard": 0}
        total_questions = len(items)
        no_valid = 0
        total_pass = 0.0
        for item in items:
            rec = process_item(
                item,
                args.easy_threshold,
                args.medium_threshold,
                filter_code=not args.keep_code,
                filter_echo=not args.keep_echo,
            )
            if rec["n_valid"] == 0:
                no_valid += 1
            bucket_counts[rec["difficulty_bucket"]] += 1
            total_pass += rec["pass_rate"]
            records.append(rec)
        if not records:
            print(f"[INFO] No records kept for {split}")
            continue
        df = pd.DataFrame(records)
        parquet_path = out_dir / f"{args.output_prefix}_{split}.parquet"
        df.to_parquet(parquet_path, index=False)
        jsonl_path = out_dir / f"{args.output_prefix}_{split}.jsonl"
        with jsonl_path.open("w") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        avg_pass = total_pass / max(1, len(records))
        stats["splits"][split] = {
            "total_questions": total_questions,
            "bucket_counts": bucket_counts,
            "no_valid": no_valid,
            "average_pass_rate": avg_pass,
            "output_parquet": str(parquet_path),
            "output_jsonl": str(jsonl_path),
        }
        print(
            f"[INFO] {split}: total={total_questions} easy={bucket_counts['easy']} "
            f"medium={bucket_counts['medium']} hard={bucket_counts['hard']}"
        )
    stats_path = out_dir / f"{args.output_prefix}_stats.json"
    with stats_path.open("w") as f:
        json.dump(stats, f, indent=2)
    print(f"[INFO] Stats written to {stats_path}")


if __name__ == "__main__":
    main()
