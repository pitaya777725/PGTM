"""Compute parser-conditioned accuracy from saved math-evaluation outputs.

Each run must contain a ``*_final_results.json`` file and the matching
``*_paired_labels.json`` file generated with the evaluation harness.  This
avoids estimating correct counts from a rounded aggregate accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def final_prediction(sample: dict) -> str:
    """Return the evaluator's final parsed prediction, if any."""
    pred = sample.get("pred", "")
    if isinstance(pred, list):
        pred = pred[-1] if pred else ""
    return pred if isinstance(pred, str) else ""


def analyze_benchmark(results_path: Path) -> dict:
    data_name = results_path.name.removesuffix("_final_results.json")
    labels_path = results_path.with_name(f"{data_name}_paired_labels.json")
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing evaluator labels: {labels_path}")

    samples = json.loads(results_path.read_text(encoding="utf-8"))
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    score_by_idx = {int(row["idx"]): int(bool(row["score"])) for row in labels}

    correct = parsed_wrong = unparseable = 0
    for sample in samples:
        idx = int(sample["idx"])
        if idx not in score_by_idx:
            raise ValueError(f"No evaluator label for idx={idx} in {results_path}")
        if not final_prediction(sample).strip():
            unparseable += 1
        elif score_by_idx[idx]:
            correct += 1
        else:
            parsed_wrong += 1

    total = len(samples)
    if total != len(score_by_idx):
        raise ValueError(
            f"Sample/label mismatch for {results_path}: {total} samples, "
            f"{len(score_by_idx)} labels"
        )
    parseable = correct + parsed_wrong
    return {
        "benchmark": data_name,
        "total": total,
        "correct": correct,
        "parsed_wrong": parsed_wrong,
        "unparseable": unparseable,
        "parseable": parseable,
        "overall_accuracy": 100.0 * correct / total if total else 0.0,
        "parseable_rate": 100.0 * parseable / total if total else 0.0,
        "parseable_conditional_accuracy": 100.0 * correct / parseable if parseable else 0.0,
    }


def summarize_run(rows: list[dict]) -> dict:
    total = sum(row["total"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    parsed_wrong = sum(row["parsed_wrong"] for row in rows)
    unparseable = sum(row["unparseable"] for row in rows)
    parseable = correct + parsed_wrong
    return {
        "benchmark": "pooled",
        "total": total,
        "correct": correct,
        "parsed_wrong": parsed_wrong,
        "unparseable": unparseable,
        "parseable": parseable,
        "overall_accuracy": 100.0 * correct / total if total else 0.0,
        "parseable_rate": 100.0 * parseable / total if total else 0.0,
        "parseable_conditional_accuracy": 100.0 * correct / parseable if parseable else 0.0,
        "macro_overall_accuracy": sum(row["overall_accuracy"] for row in rows) / len(rows) if rows else 0.0,
        "macro_parseable_conditional_accuracy": (
            sum(row["parseable_conditional_accuracy"] for row in rows) / len(rows) if rows else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    results = {}
    for run in args.runs:
        run_dir = args.results_root / run
        if not run_dir.exists():
            raise FileNotFoundError(f"Missing evaluation directory: {run_dir}")
        rows = [analyze_benchmark(path) for path in sorted(run_dir.glob("*_final_results.json"))]
        if not rows:
            raise FileNotFoundError(f"No final results found in: {run_dir}")
        results[run] = {"benchmarks": rows, "summary": summarize_run(rows)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(results), "output": str(args.output)}))


if __name__ == "__main__":
    main()
