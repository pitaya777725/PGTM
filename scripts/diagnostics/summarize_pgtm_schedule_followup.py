#!/usr/bin/env python3
"""Summarize PGTM schedule/floor follow-up experiments."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


BENCHMARKS = [
    "gsm8k",
    "math",
    "minerva_math",
    "gaokao2023en",
    "college_math",
    "olympiadbench",
]


def load_run(eval_root: Path, run: str) -> dict[str, Any] | None:
    run_dir = eval_root / run
    if not run_dir.exists():
        return None
    metrics: dict[str, dict[str, Any]] = {}
    for bench in BENCHMARKS:
        path = run_dir / f"{bench}_metrics.json"
        if not path.exists():
            return None
        obj = json.loads(path.read_text(encoding="utf-8"))
        metrics[bench] = obj
    acc = [float(metrics[b].get("acc", metrics[b].get("mean_acc"))) for b in BENCHMARKS]
    empty = [int(metrics[b].get("empty_samples", 0)) for b in BENCHMARKS]
    samples = [int(metrics[b].get("num_samples", 0)) for b in BENCHMARKS]
    timeout = [int(metrics[b].get("timeout_samples", 0)) for b in BENCHMARKS]
    return {
        "run": run,
        "accuracy": dict(zip(BENCHMARKS, acc)),
        "empty": dict(zip(BENCHMARKS, empty)),
        "samples": dict(zip(BENCHMARKS, samples)),
        "timeout": dict(zip(BENCHMARKS, timeout)),
        "mean_accuracy": sum(acc) / len(acc),
        "total_empty": sum(empty),
        "total_samples": sum(samples),
        "total_timeout": sum(timeout),
    }


def mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)


def stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    means = [float(r["mean_accuracy"]) for r in rows]
    empties = [int(r["total_empty"]) for r in rows]
    return {
        "n": len(rows),
        "mean_accuracy": mean(means),
        "std_accuracy": stdev(means),
        "mean_total_empty": mean([float(x) for x in empties]),
        "std_total_empty": stdev([float(x) for x in empties]),
        "min_accuracy": min(means),
        "max_accuracy": max(means),
        "min_empty": min(empties),
        "max_empty": max(empties),
    }


def pct(num: float, den: float) -> str:
    if den <= 0:
        return "NA"
    return f"{100 * num / den:.2f}%"


def fmt(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "NA"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_root", type=Path, default=Path("data/remote_eval_results"))
    p.add_argument("--phase_a_seeds", nargs="+", type=int, default=[43, 44, 45])
    p.add_argument("--grid_seed", type=int, default=42)
    p.add_argument("--grid_steps", type=int, default=300)
    p.add_argument("--floors", nargs="+", default=["0.05", "0.10", "0.15"])
    p.add_argument("--schedules", nargs="+", default=["linear_decay", "cosine_decay", "early_then_off"])
    p.add_argument("--output_json", type=Path, default=Path("data/diagnostics/pgtm_schedule_followup_summary.json"))
    p.add_argument("--output_md", type=Path, default=Path("to_human/pgtm_schedule_followup_summary.md"))
    args = p.parse_args()

    phase_a: dict[str, list[dict[str, Any]]] = {"dense_jsd": [], "floor10_decay": []}
    missing: list[str] = []
    for seed in args.phase_a_seeds:
        specs = [
            ("dense_jsd", f"baseline_jsd_seed{seed}_matched600"),
            ("floor10_decay", f"pgtm_floor10_to_jsd_decay_seed{seed}_matched600"),
        ]
        for group, run in specs:
            row = load_run(args.eval_root, run)
            if row is None:
                missing.append(run)
            else:
                row["seed"] = seed
                phase_a[group].append(row)

    phase_b: list[dict[str, Any]] = []
    for floor in args.floors:
        tag = floor.replace("0.", "").replace(".", "")
        for schedule in args.schedules:
            run = f"pgtm_schedgrid_floor{tag}_{schedule}_seed{args.grid_seed}_step{args.grid_steps}"
            row = load_run(args.eval_root, run)
            if row is None:
                missing.append(run)
                continue
            row["floor"] = floor
            row["schedule"] = schedule
            phase_b.append(row)

    dense_agg = aggregate(phase_a["dense_jsd"])
    decay_agg = aggregate(phase_a["floor10_decay"])
    best_grid = sorted(phase_b, key=lambda r: (float(r["mean_accuracy"]), -int(r["total_empty"])), reverse=True)

    summary = {
        "eval_root": str(args.eval_root),
        "phase_a": {
            "dense_jsd": phase_a["dense_jsd"],
            "floor10_decay": phase_a["floor10_decay"],
            "dense_jsd_aggregate": dense_agg,
            "floor10_decay_aggregate": decay_agg,
        },
        "phase_b": phase_b,
        "missing": missing,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines: list[str] = [
        "# PGTM Schedule Follow-up Summary",
        "",
        f"- eval_root: `{args.eval_root}`",
        f"- missing complete runs: {len(missing)}",
        "",
        "## Phase A: 600-step Multi-seed",
        "",
        "| Method | Seeds | Mean Acc | Acc Std | Mean Empty | Empty Std | Empty Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, agg in [("Dense JSD matched600", dense_agg), ("Floor10 -> JSD decay matched600", decay_agg)]:
        if agg is None:
            lines.append(f"| {label} | 0 | NA | NA | NA | NA | NA |")
        else:
            total_samples = phase_a["dense_jsd"][0]["total_samples"] if phase_a["dense_jsd"] else phase_a["floor10_decay"][0]["total_samples"]
            lines.append(
                f"| {label} | {agg['n']} | {agg['mean_accuracy']:.2f} | {agg['std_accuracy']:.2f} | "
                f"{agg['mean_total_empty']:.1f} | {agg['std_total_empty']:.1f} | "
                f"{pct(float(agg['mean_total_empty']), float(total_samples))} |"
            )

    if dense_agg and decay_agg:
        lines.extend([
            "",
            "| Contrast | Delta Mean Acc | Delta Empty |",
            "|---|---:|---:|",
            (
                "| Decay - Dense | "
                f"{decay_agg['mean_accuracy'] - dense_agg['mean_accuracy']:+.2f} | "
                f"{decay_agg['mean_total_empty'] - dense_agg['mean_total_empty']:+.1f} |"
            ),
        ])

    lines.extend([
        "",
        "### Phase A Per Seed",
        "",
        "| Seed | Dense Mean | Dense Empty | Decay Mean | Decay Empty | Delta Mean | Delta Empty |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    dense_by_seed = {int(r["seed"]): r for r in phase_a["dense_jsd"]}
    decay_by_seed = {int(r["seed"]): r for r in phase_a["floor10_decay"]}
    for seed in args.phase_a_seeds:
        d = dense_by_seed.get(seed)
        s = decay_by_seed.get(seed)
        lines.append(
            f"| {seed} | {fmt(d['mean_accuracy'] if d else None)} | {fmt(d['total_empty'] if d else None)} | "
            f"{fmt(s['mean_accuracy'] if s else None)} | {fmt(s['total_empty'] if s else None)} | "
            f"{fmt((s['mean_accuracy'] - d['mean_accuracy']) if s and d else None)} | "
            f"{fmt((s['total_empty'] - d['total_empty']) if s and d else None)} |"
        )

    lines.extend([
        "",
        "## Phase B: 300-step Schedule/Floor Grid",
        "",
        "| Rank | Floor | Schedule | Mean Acc | Empty | Empty Rate | Timeout |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ])
    for rank, row in enumerate(best_grid, start=1):
        lines.append(
            f"| {rank} | {row['floor']} | `{row['schedule']}` | "
            f"{row['mean_accuracy']:.2f} | {row['total_empty']} | "
            f"{pct(float(row['total_empty']), float(row['total_samples']))} | {row['total_timeout']} |"
        )

    lines.extend([
        "",
        "## Missing Runs",
        "",
    ])
    if missing:
        lines.extend(f"- `{run}`" for run in missing)
    else:
        lines.append("- None.")
    lines.append("")

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
