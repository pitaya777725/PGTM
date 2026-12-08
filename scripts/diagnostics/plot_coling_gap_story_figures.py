#!/usr/bin/env python3
"""Generate COLING-story PGTM diagnostic figures.

The figures focus on the two evidence gaps called out in the COLING outline:
  1. How different privileged-gap definitions change top-token taxonomy.
  2. Why signed reversal is risky compared with unsigned weighting.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "to_human" / "figures"
TAXONOMY_CSV = ROOT / "data" / "diagnostics" / "high_weight_token_taxonomy.csv"
H1_JSONL = ROOT / "data" / "diagnostics" / "pgtm_gap_h1_64.jsonl"

TYPE_ORDER = ["word", "other", "numeric", "math_symbol", "connector", "answer_template", "eos"]
TYPE_LABELS = {
    "word": "word",
    "other": "other",
    "numeric": "numeric",
    "math_symbol": "math",
    "connector": "connector",
    "answer_template": "template",
    "eos": "EOS",
}
METRIC_ORDER = [
    "original_gap",
    "purified_subtract_gap",
    "question_conditioned_gap",
    "reference_only_gap",
]
METRIC_LABELS = {
    "original_gap": "Original",
    "purified_subtract_gap": "Purified",
    "question_conditioned_gap": "Question-conditioned",
    "reference_only_gap": "Reference-only",
}
PALETTE = {
    "word": "#4E79A7",
    "other": "#BAB0AC",
    "numeric": "#F28E2B",
    "math_symbol": "#59A14F",
    "connector": "#E15759",
    "answer_template": "#B07AA1",
    "eos": "#9C755F",
    "useful": "#0072B2",
    "artifact": "#D55E00",
    "neutral": "#999999",
    "unsigned": "#009E73",
    "positive": "#E69F00",
    "negative": "#56B4E9",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.labelsize": 8.6,
            "axes.titlesize": 9.4,
            "axes.titleweight": "bold",
            "legend.fontsize": 7.1,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.45,
        }
    )


def save_all(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".svg", ".png"):
        fig.savefig(FIG_DIR / f"{name}{suffix}")
    plt.close(fig)


def load_taxonomy_rows() -> list[dict]:
    with TAXONOMY_CSV.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_h1_records() -> list[dict]:
    records = []
    with H1_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def percent(count: int | float, total: int | float) -> float:
    return 0.0 if not total else 100.0 * float(count) / float(total)


def topk_by_sample(records: list[dict], key: str, k: int = 10, reverse: bool = True) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[str(rec.get("sample_idx", rec.get("sample_pos", "unknown")))].append(rec)

    selected = []
    for rows in grouped.values():
        ranked = sorted(rows, key=lambda rec: float(rec.get(key, 0.0) or 0.0), reverse=reverse)
        if key == "signed_gap" and reverse:
            ranked = [rec for rec in ranked if float(rec.get(key, 0.0) or 0.0) > 0]
        if key == "signed_gap" and not reverse:
            ranked = [rec for rec in ranked if float(rec.get(key, 0.0) or 0.0) < 0]
        selected.extend(ranked[: min(k, len(ranked))])
    return selected


def type_counts(rows: list[dict]) -> Counter:
    counts = Counter()
    for rec in rows:
        counts[str(rec.get("token_type") or "unknown")] += 1
    return counts


def plot_gap_definition_taxonomy() -> None:
    rows = [r for r in load_taxonomy_rows() if r["dataset"] == "H1 Numina"]
    share = {
        (r["metric"], r["token_type"]): float(r["share"])
        for r in rows
        if r["metric"] in METRIC_ORDER
    }
    compact = {}
    for r in rows:
        if r["metric"] in METRIC_ORDER and r["metric"] not in compact:
            compact[r["metric"]] = {
                "reasoning": float(r["reasoning_share"]),
                "artifact": float(r["artifact_share"]),
                "neutral": float(r["neutral_share"]),
            }

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.35, 3.2),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.25, 1.08]},
    )

    ax = axes[0]
    x = np.arange(len(METRIC_ORDER))
    bottom = np.zeros(len(METRIC_ORDER))
    for token_type in TYPE_ORDER:
        vals = np.array([share.get((metric, token_type), 0.0) for metric in METRIC_ORDER])
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.68,
            color=PALETTE[token_type],
            edgecolor="white",
            linewidth=0.35,
            label=TYPE_LABELS[token_type],
        )
        bottom += vals
    ax.set_title("(a) Top-token taxonomy by gap definition", loc="left")
    ax.set_ylabel("Share among top-10 tokens per sample (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS[m] for m in METRIC_ORDER], rotation=17, ha="right")
    ax.set_ylim(0, 100)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.23))

    ax = axes[1]
    categories = ["reasoning", "artifact"]
    y = np.arange(len(METRIC_ORDER))
    left = np.zeros(len(METRIC_ORDER))
    colors = [PALETTE["useful"], PALETTE["artifact"]]
    labels = ["reasoning-like", "artifact"]
    for cat, color, label in zip(categories, colors, labels):
        vals = np.array([compact[metric][cat] for metric in METRIC_ORDER])
        ax.barh(y, vals, left=left, color=color, edgecolor="white", linewidth=0.35, label=label)
        for yi, val, start in zip(y, vals, left):
            if val >= 3.0:
                ax.text(start + val + 0.35, yi, f"{val:.1f}", va="center", fontsize=7.1)
        left += vals
    ax.set_title("(b) Reasoning signal remains sparse", loc="left")
    ax.set_xlabel("Share (%)")
    ax.set_yticks(y)
    ax.set_yticklabels([METRIC_LABELS[m] for m in METRIC_ORDER])
    ax.invert_yaxis()
    ax.set_xlim(0, 19)
    ax.legend(frameon=False, loc="upper right")

    save_all(fig, "coling_gap_definition_taxonomy")


def plot_signed_unsigned_risk() -> None:
    records = load_h1_records()
    buckets = {
        "Unsigned top": topk_by_sample(records, "original_gap", k=10, reverse=True),
        "Positive signed top": topk_by_sample(records, "signed_gap", k=10, reverse=True),
        "Negative signed top": topk_by_sample(records, "signed_gap", k=10, reverse=False),
    }
    counts = {name: type_counts(items) for name, items in buckets.items()}
    totals = {name: sum(cnt.values()) for name, cnt in counts.items()}

    useful_types = {"word", "numeric", "math_symbol", "connector"}
    artifact_types = {"answer_template", "eos"}

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.5, 3.25),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.0, 1.28]},
    )

    ax = axes[0]
    x = np.arange(len(buckets))
    bottom = np.zeros(len(buckets))
    for token_type in TYPE_ORDER:
        vals = np.array([percent(counts[name][token_type], totals[name]) for name in buckets])
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.66,
            color=PALETTE[token_type],
            edgecolor="white",
            linewidth=0.35,
            label=TYPE_LABELS[token_type],
        )
        bottom += vals
    ax.set_title("(a) Signed buckets are not mostly artifacts", loc="left")
    ax.set_ylabel("Share among top-10 tokens per sample (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(list(buckets.keys()), rotation=15, ha="right")
    ax.set_ylim(0, 100)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25))

    ax = axes[1]
    summary_names = list(buckets.keys())
    useful_vals = [
        percent(sum(counts[name][typ] for typ in useful_types), totals[name])
        for name in summary_names
    ]
    artifact_vals = [
        percent(sum(counts[name][typ] for typ in artifact_types), totals[name])
        for name in summary_names
    ]
    neutral_vals = [100.0 - u - a for u, a in zip(useful_vals, artifact_vals)]
    y = np.arange(len(summary_names))
    ax.barh(y, useful_vals, color=PALETTE["useful"], label="useful-type")
    ax.barh(y, neutral_vals, left=useful_vals, color=PALETTE["neutral"], label="other")
    ax.barh(
        y,
        artifact_vals,
        left=np.array(useful_vals) + np.array(neutral_vals),
        color=PALETTE["artifact"],
        label="artifact",
    )
    for yi, val in zip(y, useful_vals):
        ax.text(val - 2.0, yi, f"{val:.1f}%", va="center", ha="right", color="white", fontsize=7.4)
    ax.set_title("(b) AntiSD reversal can repel useful tokens", loc="left")
    ax.set_xlabel("Share (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(summary_names)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    ax.text(
        0.0,
        -0.42,
        "Positive signed top overlaps 39.2% with unsigned top;\nnegative signed top covers the remaining 60.8%.",
        transform=ax.transAxes,
        fontsize=7.2,
        color="#333333",
    )

    save_all(fig, "coling_signed_unsigned_risk")


def main() -> None:
    set_style()
    plot_gap_definition_taxonomy()
    plot_signed_unsigned_risk()
    print("Generated COLING diagnostic figures:")
    for name in ("coling_gap_definition_taxonomy", "coling_signed_unsigned_risk"):
        print(f"  {FIG_DIR / name}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
