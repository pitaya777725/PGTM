#!/usr/bin/env python3
"""Plot PGTM checkpoint trajectories for thesis follow-up experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


BENCHMARKS = [
    "gsm8k",
    "math",
    "minerva_math",
    "gaokao2023en",
    "college_math",
    "olympiadbench",
]

SERIES = [
    (
        "floor10",
        [
            (50, "pgtm_floor10_logging_seed42_step50", "logging seed42"),
            (100, "pgtm_floor10_logging_seed42_step100", "logging seed42"),
            (200, "pgtm_jsd_floor10_seed42_matched600_step200", "matched600 ckpt"),
            (400, "pgtm_jsd_floor10_seed42_matched600_step400", "matched600 ckpt"),
            (600, "pgtm_jsd_floor10_seed42_matched600", "matched600 final"),
        ],
    ),
    (
        "floor10_to_jsd_decay",
        [
            (200, "pgtm_floor10_to_jsd_decay_seed42_matched600_step200", "decay ckpt"),
            (400, "pgtm_floor10_to_jsd_decay_seed42_matched600_step400", "decay ckpt"),
            (600, "pgtm_floor10_to_jsd_decay_seed42_matched600", "decay final"),
        ],
    ),
]


def load_run(eval_root: Path, run: str) -> dict | None:
    run_dir = eval_root / run
    if not run_dir.exists():
        return None
    metrics = []
    for bench in BENCHMARKS:
        path = run_dir / f"{bench}_metrics.json"
        if not path.exists():
            return None
        metrics.append(json.loads(path.read_text(encoding="utf-8")))
    acc = [float(m.get("acc", m.get("mean_acc"))) for m in metrics]
    empty = [int(m.get("empty_samples", 0)) for m in metrics]
    samples = [int(m.get("num_samples", 0)) for m in metrics]
    return {
        "mean_accuracy": sum(acc) / len(acc),
        "total_empty": sum(empty),
        "total_samples": sum(samples),
        "empty_rate": sum(empty) / max(sum(samples), 1) * 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_root", type=Path, default=Path("data/remote_eval_results"))
    parser.add_argument("--output_md", type=Path, default=Path("to_human/pgtm_checkpoint_trajectory_followup.md"))
    parser.add_argument("--output_json", type=Path, default=Path("data/diagnostics/pgtm_checkpoint_trajectory_followup.json"))
    parser.add_argument("--output_prefix", type=Path, default=Path("to_human/figures/pgtm_checkpoint_trajectory_followup"))
    args = parser.parse_args()

    rows = []
    missing = []
    for series, points in SERIES:
        for step, run, source in points:
            metrics = load_run(args.eval_root, run)
            if metrics is None:
                missing.append(run)
                continue
            rows.append({"series": series, "step": step, "run": run, "source": source, **metrics})

    payload = {"rows": rows, "missing": missing}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    figure_status = "generated"
    if rows and plt is not None:
        colors = {"floor10": "#1f77b4", "floor10_to_jsd_decay": "#d62728"}
        labels = {"floor10": "floor10", "floor10_to_jsd_decay": "floor10 -> JSD decay"}
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
        for series in sorted({row["series"] for row in rows}):
            sub = sorted([row for row in rows if row["series"] == series], key=lambda x: x["step"])
            xs = [row["step"] for row in sub]
            axes[0].plot(xs, [row["mean_accuracy"] for row in sub], marker="o", linewidth=1.8, color=colors.get(series), label=labels.get(series, series))
            axes[1].plot(xs, [row["empty_rate"] for row in sub], marker="o", linewidth=1.8, color=colors.get(series), label=labels.get(series, series))
        axes[0].set_title("(A) Accuracy", loc="left", fontweight="bold")
        axes[0].set_xlabel("Training step")
        axes[0].set_ylabel("Mean accuracy")
        axes[1].set_title("(B) Empty/unparseable", loc="left", fontweight="bold")
        axes[1].set_xlabel("Training step")
        axes[1].set_ylabel("Empty rate (%)")
        for ax in axes:
            ax.grid(True, linewidth=0.4, alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        for suffix in [".pdf", ".svg", ".png"]:
            fig.savefig(args.output_prefix.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
        plt.close(fig)
    elif rows:
        figure_status = "skipped: matplotlib is not available"

    lines = [
        "# PGTM Checkpoint Trajectory Follow-up",
        "",
        f"- eval_root: `{args.eval_root}`",
        f"- figure: `{args.output_prefix.with_suffix('.pdf')}` / `{args.output_prefix.with_suffix('.svg')}` / `{args.output_prefix.with_suffix('.png')}`",
        f"- figure_status: {figure_status}",
        f"- missing runs: {len(missing)}",
        "",
        "| Series | Step | Run | Mean Acc | Empty | Empty Rate | Source |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for row in sorted(rows, key=lambda x: (x["series"], x["step"])):
        lines.append(
            f"| {row['series']} | {row['step']} | `{row['run']}` | "
            f"{row['mean_accuracy']:.2f} | {row['total_empty']} | {row['empty_rate']:.2f}% | {row['source']} |"
        )
    lines.extend(["", "## Missing", ""])
    lines.extend(f"- `{run}`" for run in missing) if missing else lines.append("- None.")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
