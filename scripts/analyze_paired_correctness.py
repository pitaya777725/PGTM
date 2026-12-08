#!/usr/bin/env python3
"""Per-sample paired correctness analysis for the 200-step method comparison.

Reads <benchmark>_paired_labels.json files (written on the GPU server by
scripts/export_paired_labels_remote.py and synced into
data/remote_eval_results/<run_name>/) and reports paired statistics for:

  * each method against the same-seed Dense JSD run
  * FiRe-OPD-style / Purified OPSD / PACED against same-seed PGTM weighted

Every comparison reports the accuracy difference, discordant-pair counts, an
exact McNemar test, and a 95 percent Wald interval for the paired difference.

Two aggregation levels are produced:

  * per-benchmark rows (samples paired inside one benchmark)
  * pooled rows (all six benchmarks concatenated; sample-weighted, so the
    headline macro accuracy of the paper, which weights benchmarks equally,
    is not identical to the pooled accuracy printed here)

Use --by-benchmark to include the per-benchmark table in the output.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

BENCHMARKS = [
    "gsm8k",
    "math",
    "minerva_math",
    "gaokao2023en",
    "college_math",
    "olympiadbench",
]

METHOD_RUNS = {
    "Dense JSD": "ablation_baseline_jsd_seed{seed}",
    "PGTM weighted": "ablation_pgtm_weighted_seed{seed}",
    "FiRe-OPD-style": "baseline_fire_opd_seed{seed}_matched200",
    "Purified OPSD": "purified_opsd_seed{seed}_matched200",
    "PACED": "paced_seed{seed}_matched200",
}

COMPARISONS = [
    ("PGTM weighted", "Dense JSD"),
    ("FiRe-OPD-style", "Dense JSD"),
    ("Purified OPSD", "Dense JSD"),
    ("PACED", "Dense JSD"),
    ("FiRe-OPD-style", "PGTM weighted"),
    ("Purified OPSD", "PGTM weighted"),
    ("PACED", "PGTM weighted"),
]

Z_95 = 1.959963984540054
HEADER = (
    "| Comparison | Seed | Benchmark | n | Acc first | Acc second | Delta (pp) |"
    " 95% CI | Both | Only first | Only second | McNemar p |"
)
SEPARATOR = "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"


def load_run(root, method, seed):
    run_name = METHOD_RUNS[method].format(seed=seed)
    merged = {}
    for benchmark in BENCHMARKS:
        path = root / run_name / (benchmark + "_paired_labels.json")
        if not path.is_file():
            return None
        records = json.loads(path.read_text(encoding="utf-8"))
        for record in records:
            merged[(benchmark, int(record["idx"]))] = int(record["score"])
    return merged


def mcnemar_exact(only_first, only_second):
    total = only_first + only_second
    if total == 0:
        return 1.0
    k = min(only_first, only_second)
    tail = sum(math.comb(total, i) for i in range(0, k + 1)) / (2 ** total)
    return min(1.0, 2.0 * tail)


def paired_wald_ci(only_first, only_second, total, z=Z_95):
    if total == 0:
        return float("nan"), float("nan")
    delta = (only_first - only_second) / total
    variance = (
        only_first + only_second - (only_first - only_second) ** 2 / total
    ) / total ** 2
    half = z * math.sqrt(max(variance, 0.0))
    return delta - half, delta + half


def compare(first, second):
    shared = sorted(set(first) & set(second))
    total = len(shared)
    both = only_first = only_second = neither = 0
    for key in shared:
        a = first[key]
        b = second[key]
        if a and b:
            both += 1
        elif a and not b:
            only_first += 1
        elif b and not a:
            only_second += 1
        else:
            neither += 1
    acc_first = (both + only_first) / total if total else float("nan")
    acc_second = (both + only_second) / total if total else float("nan")
    low, high = paired_wald_ci(only_first, only_second, total)
    return {
        "n": total,
        "acc_first": acc_first,
        "acc_second": acc_second,
        "delta_pp": 100 * (acc_first - acc_second),
        "ci_low_pp": 100 * low,
        "ci_high_pp": 100 * high,
        "both_correct": both,
        "only_first": only_first,
        "only_second": only_second,
        "neither": neither,
        "mcnemar_p": mcnemar_exact(only_first, only_second),
    }


def fmt_p(value):
    if value < 1e-4:
        return "<1e-4"
    return format(value, ".4f")


def render_row(stats, benchmark):
    ci = "[%+.2f, %+.2f]" % (stats["ci_low_pp"], stats["ci_high_pp"])
    return (
        "| " + stats["first"] + " vs " + stats["second"]
        + " | " + str(stats["seed"])
        + " | " + str(benchmark)
        + " | " + str(stats["n"])
        + " | " + format(100 * stats["acc_first"], ".2f")
        + " | " + format(100 * stats["acc_second"], ".2f")
        + " | " + format(stats["delta_pp"], "+.2f")
        + " | " + ci
        + " | " + str(stats["both_correct"])
        + " | " + str(stats["only_first"])
        + " | " + str(stats["only_second"])
        + " | " + fmt_p(stats["mcnemar_p"])
        + " |"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="data/remote_eval_results")
    parser.add_argument("--seeds", default="43,44,45")
    parser.add_argument("--by-benchmark", action="store_true")
    parser.add_argument("--md-out", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    root = Path(args.results_root)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    cache = {}
    for method in METHOD_RUNS:
        for seed in seeds:
            cache[(method, seed)] = load_run(root, method, seed)

    pooled_rows = []
    benchmark_rows = []
    missing = []
    for first, second in COMPARISONS:
        pooled_first = {}
        pooled_second = {}
        for seed in seeds:
            a = cache.get((first, seed))
            b = cache.get((second, seed))
            if a is None or b is None:
                missing.append((first, second, seed))
                continue
            stats = compare(a, b)
            stats.update({"first": first, "second": second, "seed": seed})
            pooled_rows.append(stats)
            for key, value in a.items():
                pooled_first[(seed,) + key] = value
            for key, value in b.items():
                pooled_second[(seed,) + key] = value
            if args.by_benchmark:
                for benchmark in BENCHMARKS:
                    sub_first = {
                        k[1]: v for k, v in a.items() if k[0] == benchmark
                    }
                    sub_second = {
                        k[1]: v for k, v in b.items() if k[0] == benchmark
                    }
                    if not sub_first or not sub_second:
                        continue
                    bench_stats = compare(sub_first, sub_second)
                    bench_stats.update(
                        {"first": first, "second": second, "seed": seed}
                    )
                    bench_stats["benchmark"] = benchmark
                    benchmark_rows.append(bench_stats)
        if pooled_first and pooled_second:
            stats = compare(pooled_first, pooled_second)
            stats.update({"first": first, "second": second, "seed": "pooled"})
            pooled_rows.append(stats)

    lines = []
    lines.append("## Paired per-sample comparison, pooled across benchmarks")
    lines.append("")
    lines.append("Positive delta favours the first method. Pooled accuracy is sample-weighted.")
    lines.append("")
    lines.append(HEADER)
    lines.append(SEPARATOR)
    for stats in pooled_rows:
        lines.append(render_row(stats, "all"))

    if args.by_benchmark and benchmark_rows:
        lines.append("")
        lines.append("## Paired per-sample comparison, per benchmark")
        lines.append("")
        lines.append(HEADER)
        lines.append(SEPARATOR)
        for stats in benchmark_rows:
            lines.append(render_row(stats, stats["benchmark"]))

    report = "\n".join(lines) + "\n"
    print(report)
    if missing:
        print("Missing label files:")
        for item in sorted(set(missing)):
            print("  ", item)

    if args.md_out:
        Path(args.md_out).write_text(report, encoding="utf-8")
    if args.json_out:
        payload = {
            "pooled": pooled_rows,
            "per_benchmark": benchmark_rows,
            "missing": [list(item) for item in sorted(set(missing))],
        }
        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
