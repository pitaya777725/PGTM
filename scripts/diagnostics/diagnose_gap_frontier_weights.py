#!/usr/bin/env python3
"""Diagnose Gap-Frontier PGTM sample weights from token-gap JSONL files.

This is an offline approximation of the training-time Gap-Frontier rule:

  w_token,t = 1 - exp(-gap_t / tau)
  m_i = mean_t(w_token,t)
  w_sample,i = min_w + (1 - min_w) * exp(-0.5 * ((m_i - center) / width)^2)

The script uses existing token-level diagnostic JSONL files, so it does not
require model forward passes. It is intended to answer whether the current
center/width values select a sensible part of the observed gap-mass
distribution before launching more training runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_GRID_CENTERS = [0.25, 0.35, 0.45]
DEFAULT_GRID_WIDTHS = [0.20, 0.30, 0.40]


def parse_floats(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {k: float("nan") for k in ["mean", "std", "min", "p05", "p25", "p50", "p75", "p95", "max"]}
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "p05": percentile(values, 0.05),
        "p25": percentile(values, 0.25),
        "p50": percentile(values, 0.50),
        "p75": percentile(values, 0.75),
        "p95": percentile(values, 0.95),
        "max": max(values),
    }


def read_gap_masses(path: Path, metric: str, tau: float) -> list[dict[str, Any]]:
    by_sample: dict[int, list[float]] = defaultdict(list)
    token_counts: dict[int, int] = defaultdict(int)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if metric not in row:
                continue
            sample_idx = int(row["sample_idx"])
            gap = max(0.0, float(row[metric]))
            weight = 1.0 - math.exp(-gap / tau)
            by_sample[sample_idx].append(weight)
            token_counts[sample_idx] += 1
    out = []
    for sample_idx, weights in sorted(by_sample.items()):
        if not weights:
            continue
        out.append({
            "sample_idx": sample_idx,
            "token_count": token_counts[sample_idx],
            "gap_mass": statistics.fmean(weights),
        })
    return out


def sample_weights(gap_masses: list[float], center: float, width: float, min_weight: float, norm: str) -> list[float]:
    raw = [
        min_weight + (1.0 - min_weight) * math.exp(-0.5 * ((m - center) / max(width, 1e-6)) ** 2)
        for m in gap_masses
    ]
    if norm == "batch_mean":
        mean = statistics.fmean(raw) if raw else 1.0
        return [w / max(mean, 1e-6) for w in raw]
    if norm == "none":
        return raw
    raise ValueError(f"Unknown norm: {norm}")


def effective_sample_size(weights: list[float]) -> float:
    denom = sum(w * w for w in weights)
    if denom <= 0:
        return 0.0
    return (sum(weights) ** 2) / denom


def grid_rows(dataset: str, metric: str, masses: list[float], args) -> list[dict[str, Any]]:
    rows = []
    for center in args.centers:
        for width in args.widths:
            weights = sample_weights(masses, center, width, args.min_weight, args.norm)
            s = summarize(weights)
            rows.append({
                "dataset": dataset,
                "metric": metric,
                "center": center,
                "width": width,
                "min_weight": args.min_weight,
                "norm": args.norm,
                "samples": len(weights),
                "weight_mean": s["mean"],
                "weight_std": s["std"],
                "weight_min": s["min"],
                "weight_p25": s["p25"],
                "weight_p50": s["p50"],
                "weight_p75": s["p75"],
                "weight_max": s["max"],
                "ess": effective_sample_size(weights),
                "ess_ratio": effective_sample_size(weights) / len(weights) if weights else float("nan"),
                "share_weight_lt_0_75": sum(w < 0.75 for w in weights) / len(weights) if weights else float("nan"),
                "share_weight_gt_1_25": sum(w > 1.25 for w in weights) / len(weights) if weights else float("nan"),
                "center_minus_mass_mean": center - statistics.fmean(masses) if masses else float("nan"),
                "center_minus_mass_p50": center - percentile(masses, 0.50) if masses else float("nan"),
            })
    return rows


def fmt(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "NA"
    return f"{value:.3f}"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, mass_rows: list[dict[str, Any]], grid: list[dict[str, Any]], args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Gap-Frontier Parameter Diagnostic",
        "",
        f"- tau: `{args.tau}`",
        f"- min_weight: `{args.min_weight}`",
        f"- norm: `{args.norm}`",
        f"- centers: `{', '.join(str(x) for x in args.centers)}`",
        f"- widths: `{', '.join(str(x) for x in args.widths)}`",
        "",
        "## Gap-Mass Distribution",
        "",
        "| dataset | metric | samples | tokens avg | mean | std | p05 | p25 | p50 | p75 | p95 | min | max |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in mass_rows:
        grouped[(row["dataset"], row["metric"])].append(row)
    for (dataset, metric), rows in sorted(grouped.items()):
        masses = [float(r["gap_mass"]) for r in rows]
        counts = [float(r["token_count"]) for r in rows]
        s = summarize(masses)
        lines.append(
            f"| {dataset} | `{metric}` | {len(rows)} | {statistics.fmean(counts):.1f} | "
            f"{fmt(s['mean'])} | {fmt(s['std'])} | {fmt(s['p05'])} | {fmt(s['p25'])} | "
            f"{fmt(s['p50'])} | {fmt(s['p75'])} | {fmt(s['p95'])} | {fmt(s['min'])} | {fmt(s['max'])} |"
        )

    lines.extend([
        "",
        "## Parameter Grid",
        "",
        "| dataset | metric | center | width | weight std | ESS ratio | share w<0.75 | share w>1.25 | center-mean | center-p50 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in sorted(grid, key=lambda r: (r["dataset"], r["metric"], r["center"], r["width"])):
        lines.append(
            f"| {row['dataset']} | `{row['metric']}` | {row['center']:.2f} | {row['width']:.2f} | "
            f"{fmt(row['weight_std'])} | {fmt(row['ess_ratio'])} | "
            f"{fmt(row['share_weight_lt_0_75'])} | {fmt(row['share_weight_gt_1_25'])} | "
            f"{fmt(row['center_minus_mass_mean'])} | {fmt(row['center_minus_mass_p50'])} |"
        )

    current = [
        row for row in grid
        if abs(row["center"] - 0.35) < 1e-9 and abs(row["width"] - 0.20) < 1e-9
    ]
    lines.extend([
        "",
        "## Current Setting Focus",
        "",
        "| dataset | metric | mass mean | mass p50 | weight std | ESS ratio | share w<0.75 | share w>1.25 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    mass_lookup = {
        (dataset, metric): summarize([float(r["gap_mass"]) for r in rows])
        for (dataset, metric), rows in grouped.items()
    }
    for row in sorted(current, key=lambda r: (r["dataset"], r["metric"])):
        s = mass_lookup[(row["dataset"], row["metric"])]
        lines.append(
            f"| {row['dataset']} | `{row['metric']}` | {fmt(s['mean'])} | {fmt(s['p50'])} | "
            f"{fmt(row['weight_std'])} | {fmt(row['ess_ratio'])} | "
            f"{fmt(row['share_weight_lt_0_75'])} | {fmt(row['share_weight_gt_1_25'])} |"
        )

    lines.extend([
        "",
        "## Reading Guide",
        "",
        "- `gap_mass` is the per-sample mean of mapped PGTM token weights, not raw gap.",
        "- `ESS ratio` near 1 means sample weights are broad and mild; much lower values mean the frontier is highly selective.",
        "- If `center-mean` and `center-p50` are strongly positive, the center is to the right of most observed samples and may overweight only high-gap tails.",
        "- This is an offline diagnostic over existing token-gap records; it should guide, not replace, short training sweeps.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", required=True, help="NAME=PATH:METRIC[,METRIC2] entries")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--min_weight", type=float, default=0.25)
    p.add_argument("--norm", choices=["batch_mean", "none"], default="batch_mean")
    p.add_argument("--centers", type=parse_floats, default=DEFAULT_GRID_CENTERS)
    p.add_argument("--widths", type=parse_floats, default=DEFAULT_GRID_WIDTHS)
    p.add_argument("--output_mass_csv", type=Path, default=Path("data/diagnostics/gap_frontier_mass_by_sample.csv"))
    p.add_argument("--output_grid_csv", type=Path, default=Path("data/diagnostics/gap_frontier_parameter_grid.csv"))
    p.add_argument("--output_md", type=Path, default=Path("to_human/gap_frontier_parameter_diagnostic.md"))
    return p


def main() -> None:
    args = build_argparser().parse_args()
    mass_rows: list[dict[str, Any]] = []
    grid: list[dict[str, Any]] = []
    for spec in args.inputs:
        name, rest = spec.split("=", 1)
        path_text, metrics_text = rest.split(":", 1)
        path = Path(path_text)
        for metric in [m.strip() for m in metrics_text.split(",") if m.strip()]:
            rows = read_gap_masses(path, metric, args.tau)
            for row in rows:
                row["dataset"] = name
                row["metric"] = metric
            mass_rows.extend(rows)
            masses = [float(row["gap_mass"]) for row in rows]
            grid.extend(grid_rows(name, metric, masses, args))

    write_csv(args.output_mass_csv, mass_rows)
    write_csv(args.output_grid_csv, grid)
    write_md(args.output_md, mass_rows, grid, args)
    print(f"Wrote {args.output_md}")
    print(f"Wrote {args.output_mass_csv}")
    print(f"Wrote {args.output_grid_csv}")


if __name__ == "__main__":
    main()
