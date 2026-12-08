#!/usr/bin/env python3
"""Summarize multi-seed math evaluation metrics."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


BENCHMARKS = [
    "gsm8k",
    "math",
    "minerva_math",
    "gaokao2023en",
    "college_math",
    "olympiadbench",
]


def load_metrics(eval_root: Path, run_name: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for bench in BENCHMARKS:
        path = eval_root / run_name / f"{bench}_metrics.json"
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as f:
            out[bench] = json.load(f)
    return out


def mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)


def stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_root", type=Path, default=Path("eval_results"))
    p.add_argument("--run_prefix", default="ablation_pgtm_weighted_seed")
    p.add_argument("--run_template", default=None, help="Optional format string such as 'run_seed{seed}_suffix'. Overrides --run_prefix.")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--output_json", type=Path, default=None)
    p.add_argument("--output_md", type=Path, default=None)
    args = p.parse_args()

    per_seed = {}
    for seed in args.seeds:
        run_name = args.run_template.format(seed=seed) if args.run_template else f"{args.run_prefix}{seed}"
        metrics = load_metrics(args.eval_root, run_name)
        accs = [float(metrics[b].get("acc", metrics[b].get("mean_acc"))) for b in BENCHMARKS]
        empties = [int(metrics[b].get("empty_samples", 0)) for b in BENCHMARKS]
        per_seed[str(seed)] = {
            "run_name": run_name,
            "accuracy": dict(zip(BENCHMARKS, accs)),
            "empty": dict(zip(BENCHMARKS, empties)),
            "mean_accuracy": mean(accs),
            "total_empty": sum(empties),
            "total_samples": sum(int(metrics[b].get("num_samples", 0)) for b in BENCHMARKS),
        }

    bench_summary = {}
    for bench in BENCHMARKS:
        vals = [per_seed[str(seed)]["accuracy"][bench] for seed in args.seeds]
        empties = [per_seed[str(seed)]["empty"][bench] for seed in args.seeds]
        bench_summary[bench] = {
            "mean_accuracy": mean(vals),
            "std_accuracy": stdev(vals),
            "min_accuracy": min(vals),
            "max_accuracy": max(vals),
            "mean_empty": mean(empties),
            "std_empty": stdev(empties),
            "min_empty": min(empties),
            "max_empty": max(empties),
        }

    mean_accs = [per_seed[str(seed)]["mean_accuracy"] for seed in args.seeds]
    total_empties = [per_seed[str(seed)]["total_empty"] for seed in args.seeds]
    summary = {
        "seeds": args.seeds,
        "benchmarks": BENCHMARKS,
        "per_seed": per_seed,
        "per_benchmark": bench_summary,
        "aggregate": {
            "mean_accuracy": mean(mean_accs),
            "std_accuracy": stdev(mean_accs),
            "min_accuracy": min(mean_accs),
            "max_accuracy": max(mean_accs),
            "mean_total_empty": mean(total_empties),
            "std_total_empty": stdev(total_empties),
            "min_total_empty": min(total_empties),
            "max_total_empty": max(total_empties),
        },
    }

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Multi-seed evaluation summary",
        "",
        "| Seed | GSM8K | MATH | Minerva | Gaokao | College | Olympiad | Mean | Empty |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in args.seeds:
        row = per_seed[str(seed)]
        acc = row["accuracy"]
        lines.append(
            f"| {seed} | {acc['gsm8k']:.2f} | {acc['math']:.2f} | "
            f"{acc['minerva_math']:.2f} | {acc['gaokao2023en']:.2f} | "
            f"{acc['college_math']:.2f} | {acc['olympiadbench']:.2f} | "
            f"{row['mean_accuracy']:.2f} | {row['total_empty']} |"
        )
    agg = summary["aggregate"]
    lines.extend(
        [
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| mean accuracy | {agg['mean_accuracy']:.3f} |",
            f"| std accuracy | {agg['std_accuracy']:.3f} |",
            f"| min accuracy | {agg['min_accuracy']:.3f} |",
            f"| max accuracy | {agg['max_accuracy']:.3f} |",
            f"| mean total empty | {agg['mean_total_empty']:.1f} |",
            f"| std total empty | {agg['std_total_empty']:.1f} |",
            f"| min total empty | {agg['min_total_empty']} |",
            f"| max total empty | {agg['max_total_empty']} |",
            "",
        ]
    )
    text = "\n".join(lines)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
