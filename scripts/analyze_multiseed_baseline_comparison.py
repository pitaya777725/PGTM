#!/usr/bin/env python3
"""Aggregate the 200-step matched-budget method comparison over seeds 43-45.

Reads the per-benchmark *_metrics.json files that the evaluation harness writes
into data/remote_eval_results/<run_name>/ and reports, for every method and seed:

  * per-benchmark accuracy
  * macro accuracy
  * metric-empty/unparseable count and rate
  * timeout count
  * accuracy delta against the same-seed Dense JSD run
  * cross-seed mean/std, both macro-level and per benchmark

The script is deliberately read-only: it never rewrites any evaluation output.
"""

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

DEFAULT_SEEDS = [43, 44, 45]

# run-name templates; {seed} is substituted for each seed.
METHOD_RUNS = {
    "Dense JSD": "ablation_baseline_jsd_seed{seed}",
    "PGTM weighted": "ablation_pgtm_weighted_seed{seed}",
    "FiRe-OPD-style": "baseline_fire_opd_seed{seed}_matched200",
    "Purified OPSD": "purified_opsd_seed{seed}_matched200",
    "PACED": "paced_seed{seed}_matched200",
}

REFERENCE_METHOD = "Dense JSD"


def read_metrics(results_root, run_name, benchmark):
    path = results_root / run_name / (benchmark + "_metrics.json")
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def summarize_seed(results_root, method, seed):
    run_name = METHOD_RUNS[method].format(seed=seed)
    per_benchmark = {}
    for benchmark in BENCHMARKS:
        metrics = read_metrics(results_root, run_name, benchmark)
        if metrics is None:
            continue
        num_samples = int(metrics.get("num_samples", 0))
        empty = int(metrics.get("empty_samples", 0))
        per_benchmark[benchmark] = {
            "acc": float(metrics.get("acc", 0.0)),
            "num_samples": num_samples,
            "empty": empty,
            "empty_rate": (empty / num_samples) if num_samples else float("nan"),
            "timeout": int(metrics.get("timeout_samples", 0)),
        }
    if len(per_benchmark) < len(BENCHMARKS):
        return None

    total_samples = sum(v["num_samples"] for v in per_benchmark.values())
    total_empty = sum(v["empty"] for v in per_benchmark.values())
    total_timeout = sum(v["timeout"] for v in per_benchmark.values())
    macro = statistics.fmean(v["acc"] for v in per_benchmark.values())
    return {
        "method": method,
        "seed": seed,
        "run_name": run_name,
        "macro_acc": macro,
        "per_benchmark": per_benchmark,
        "total_samples": total_samples,
        "total_empty": total_empty,
        "empty_rate": (total_empty / total_samples) if total_samples else float("nan"),
        "total_timeout": total_timeout,
    }


def collect(results_root, methods, seeds):
    data = {}
    for method in methods:
        data[method] = {}
        for seed in seeds:
            summary = summarize_seed(results_root, method, seed)
            if summary is not None:
                data[method][seed] = summary
    return data


def fmt(value, digits=2):
    return format(value, "." + str(digits) + "f")


def mean_std(values):
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.fmean(values), statistics.stdev(values)


def render(data, methods, reference):
    lines = []
    available_seeds = sorted({s for m in methods for s in data.get(m, {})})

    lines.append("## Macro accuracy per seed")
    lines.append("")
    lines.append("| Method | " + " | ".join("seed" + str(s) for s in available_seeds) + " | Mean | Std |")
    lines.append("|---" * (len(available_seeds) + 3) + "|")
    for method in methods:
        row = data.get(method, {})
        cells = []
        values = []
        for seed in available_seeds:
            entry = row.get(seed)
            if entry is None:
                cells.append("n/a")
                continue
            cells.append(fmt(entry["macro_acc"]))
            values.append(entry["macro_acc"])
        mean, std = mean_std(values)
        lines.append("| " + method + " | " + " | ".join(cells) + " | " + fmt(mean) + " | " + fmt(std) + " |")
    lines.append("")

    lines.append("## Delta vs. same-seed Dense JSD (pp)")
    lines.append("")
    lines.append("| Method | " + " | ".join("seed" + str(s) for s in available_seeds) + " | Mean | Std |")
    lines.append("|---" * (len(available_seeds) + 3) + "|")
    for method in methods:
        row = data.get(method, {})
        ref_row = data.get(reference, {})
        cells = []
        values = []
        for seed in available_seeds:
            entry = row.get(seed)
            ref = ref_row.get(seed)
            if entry is None or ref is None:
                cells.append("n/a")
                continue
            delta = entry["macro_acc"] - ref["macro_acc"]
            cells.append(format(delta, "+.2f"))
            values.append(delta)
        mean, std = mean_std(values)
        lines.append("| " + method + " | " + " | ".join(cells) + " | " + format(mean, "+.2f") + " | " + fmt(std) + " |")
    lines.append("")

    lines.append("## Metric-empty/unparseable count and rate, timeout")
    lines.append("")
    lines.append("| Method | Seed | Empty | Samples | Empty rate | Timeout | Macro acc |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for method in methods:
        for seed in available_seeds:
            entry = data.get(method, {}).get(seed)
            if entry is None:
                continue
            lines.append(
                "| " + method + " | " + str(seed) + " | " + str(entry["total_empty"])
                + " | " + str(entry["total_samples"])
                + " | " + format(100 * entry["empty_rate"], ".2f") + "%"
                + " | " + str(entry["total_timeout"])
                + " | " + fmt(entry["macro_acc"]) + " |"
            )
    lines.append("")

    lines.append("## Cross-seed accuracy per benchmark (mean +/- std)")
    lines.append("")
    lines.append("| Benchmark | " + " | ".join(methods) + " |")
    lines.append("|---" * (len(methods) + 1) + "|")
    for benchmark in BENCHMARKS:
        cells = []
        for method in methods:
            values = [
                data[method][seed]["per_benchmark"][benchmark]["acc"]
                for seed in available_seeds
                if seed in data.get(method, {})
            ]
            if not values:
                cells.append("n/a")
                continue
            mean, std = mean_std(values)
            cells.append(fmt(mean) + " +/- " + fmt(std))
        lines.append("| " + benchmark + " | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Raw per-benchmark accuracy")
    lines.append("")
    lines.append("| Method | Seed | Benchmark | Acc | Empty | Empty rate | Timeout |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    for method in methods:
        for seed in available_seeds:
            entry = data.get(method, {}).get(seed)
            if entry is None:
                continue
            for benchmark in BENCHMARKS:
                stats = entry["per_benchmark"][benchmark]
                lines.append(
                    "| " + method + " | " + str(seed) + " | " + benchmark
                    + " | " + fmt(stats["acc"])
                    + " | " + str(stats["empty"])
                    + " | " + format(100 * stats["empty_rate"], ".2f") + "%"
                    + " | " + str(stats["timeout"]) + " |"
                )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="data/remote_eval_results")
    parser.add_argument("--seeds", default="43,44,45")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--md-out", default=None)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    results_root = Path(args.results_root)
    methods = list(METHOD_RUNS)
    data = collect(results_root, methods, seeds)

    report = render(data, methods, REFERENCE_METHOD)
    print(report)

    if args.md_out:
        Path(args.md_out).write_text(report, encoding="utf-8")
    if args.json_out:
        serializable = {
            method: {str(seed): data[method][seed] for seed in data[method]}
            for method in data
        }
        Path(args.json_out).write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
