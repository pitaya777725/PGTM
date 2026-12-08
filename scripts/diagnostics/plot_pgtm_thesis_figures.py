#!/usr/bin/env python3
"""Generate thesis-ready PGTM figures from summarized experiment records.

The numeric values are copied from:
  - to_human/pgtm_schedule_followup_summary.md
  - to_human/generation_artifact_summary_thesis_followup.md
  - to_human/generation_artifact_summary_artifactgate_multiseed.md
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


FIG_DIR = Path("to_human/figures")

COLORS = {
    "ink": "#263238",
    "muted": "#607D8B",
    "dense": "#8FA6B2",
    "ours": "#D55E00",
    "accent": "#0072B2",
    "green": "#009E73",
    "gold": "#E69F00",
    "panel": "#F7F8FA",
    "panel2": "#FFF7ED",
    "panel3": "#EEF7F2",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.45,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.0,
        }
    )


def save_all(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in [".pdf", ".png", ".svg"]:
        fig.savefig(FIG_DIR / f"{name}{suffix}")
    plt.close(fig)


def rounded_box(ax, xy, width, height, text, fc, ec="#CFD8DC", lw=1.1, fontsize=9):
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        color=COLORS["ink"],
        fontsize=fontsize,
    )
    return box


def arrow(ax, start, end, color=None, lw=1.4, style="-", rad=0.0, mutation_scale=11):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=style,
        color=color or COLORS["muted"],
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=6,
        shrinkB=6,
    )
    ax.add_patch(patch)
    return patch


def plot_method_framework() -> None:
    """Draw the COLING method overview with routed arrows and safe formula boxes."""
    fig, ax = plt.subplots(figsize=(7.35, 3.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(Rectangle((0.02, 0.12), 0.27, 0.76, facecolor=COLORS["panel"], edgecolor="none"))
    ax.add_patch(Rectangle((0.36, 0.12), 0.26, 0.76, facecolor=COLORS["panel2"], edgecolor="none"))
    ax.add_patch(Rectangle((0.69, 0.12), 0.29, 0.76, facecolor=COLORS["panel3"], edgecolor="none"))

    ax.text(0.04, 0.91, "(A) On-policy trajectory", weight="bold", color=COLORS["ink"])
    ax.text(0.38, 0.91, "(B) Privileged gap", weight="bold", color=COLORS["ink"])
    ax.text(0.71, 0.91, "(C) Selective distillation", weight="bold", color=COLORS["ink"])

    rounded_box(ax, (0.055, 0.62), 0.20, 0.13, "Problem $x$", "#FFFFFF", fontsize=10)
    rounded_box(ax, (0.055, 0.39), 0.20, 0.13, "Student rollout\n$\\hat{y}_{1:T}$", "#E3F2FD", ec="#90CAF9", fontsize=9.5)
    rounded_box(ax, (0.385, 0.67), 0.20, 0.12, "Privileged teacher\n$q^c_t$", "#FFE8CC", ec="#F4A261", fontsize=9.0)
    rounded_box(ax, (0.385, 0.42), 0.20, 0.12, "Blind teacher\n$q^0_t$", "#FFFFFF", fontsize=9.0)
    rounded_box(ax, (0.39, 0.19), 0.20, 0.11, "$g_t = |\\log q^c_t(y_t)$\n$- \\log q^0_t(y_t)|$", "#FFF3E0", ec="#E69F00", fontsize=8.0)
    rounded_box(ax, (0.725, 0.59), 0.21, 0.12, "Gap-to-weight\n$w_t = 1-e^{-g_t/\\tau}$", "#E8F5E9", ec="#66BB6A", fontsize=8.4)
    rounded_box(ax, (0.725, 0.34), 0.21, 0.13, "Weighted JSD\n$\\sum_t w_t\\,\\mathrm{JSD}_t$", "#FFFFFF", ec="#80CBC4", fontsize=8.8)
    rounded_box(ax, (0.725, 0.17), 0.21, 0.09, "Dense anchor / schedule", "#F1F8E9", ec="#9CCC65", fontsize=8.3)

    arrow(ax, (0.155, 0.62), (0.155, 0.52), color=COLORS["accent"])
    arrow(ax, (0.255, 0.46), (0.385, 0.72), color=COLORS["muted"], rad=0.12)
    arrow(ax, (0.255, 0.43), (0.385, 0.48), color=COLORS["muted"], rad=-0.05)
    arrow(ax, (0.485, 0.67), (0.485, 0.31), color=COLORS["gold"])
    arrow(ax, (0.485, 0.42), (0.485, 0.31), color=COLORS["gold"])
    arrow(ax, (0.59, 0.245), (0.725, 0.65), color=COLORS["green"], rad=0.10)
    arrow(ax, (0.255, 0.43), (0.725, 0.405), color=COLORS["muted"], style="--", rad=-0.08)
    arrow(ax, (0.83, 0.59), (0.83, 0.47), color=COLORS["green"])
    arrow(ax, (0.83, 0.34), (0.83, 0.26), color=COLORS["green"])

    label_kw = dict(fontsize=7.4, color=COLORS["muted"], ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9))
    ax.text(0.315, 0.63, "same tokens", rotation=24, **label_kw)
    ax.text(0.64, 0.53, "soft token weights", rotation=25,
            fontsize=7.2, color=COLORS["green"], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc=COLORS["panel3"], ec="none", alpha=0.95))
    ax.text(0.50, 0.08, "PGTM reweights OPSD within each generated solution; no sample-bucket switching.",
            ha="center", fontsize=7.8, color=COLORS["muted"])

    save_all(fig, "pgtm_method_framework")


def plot_schedule_multiseed() -> None:
    seeds = np.array([43, 44, 45])
    dense_acc = np.array([26.10, 21.02, 29.97])
    decay_acc = np.array([27.73, 28.08, 28.53])
    dense_empty = np.array([4514, 5753, 3654])
    decay_empty = np.array([4163, 4033, 3992])
    total_samples = 10469.0

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    ax = axes[0]
    for x, y0, y1 in zip(seeds, dense_acc, decay_acc):
        ax.plot([x - 0.10, x + 0.10], [y0, y1], color="#B0BEC5", linewidth=1.5, zorder=1)
    ax.scatter(seeds - 0.10, dense_acc, s=45, color=COLORS["dense"], label="Dense JSD @600", zorder=3)
    ax.scatter(seeds + 0.10, decay_acc, s=48, color=COLORS["ours"], label="Floor10 -> JSD decay @600", zorder=3)
    ax.axhline(dense_acc.mean(), color=COLORS["dense"], linestyle="--", linewidth=1.2)
    ax.axhline(decay_acc.mean(), color=COLORS["ours"], linestyle="--", linewidth=1.2)
    ax.text(44.1, decay_acc.mean() + 0.55, "+2.42 pp mean", color=COLORS["ours"], fontsize=8.3)
    ax.set_title("(A) Matched-seed accuracy", loc="left")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Mean accuracy (%)")
    ax.set_xticks(seeds)
    ax.set_ylim(19, 31.5)
    ax.legend(loc="lower right")

    ax = axes[1]
    width = 0.34
    x = np.arange(len(seeds))
    ax.bar(x - width / 2, dense_empty / total_samples * 100, width=width, color=COLORS["dense"], label="Dense JSD")
    ax.bar(x + width / 2, decay_empty / total_samples * 100, width=width, color=COLORS["ours"], label="Floor10 -> decay")
    ax.axhline(dense_empty.sum() / (3 * total_samples) * 100, color=COLORS["dense"], linestyle="--", linewidth=1.2)
    ax.axhline(decay_empty.sum() / (3 * total_samples) * 100, color=COLORS["ours"], linestyle="--", linewidth=1.2)
    ax.text(
        0.05,
        41.0,
        "-5.51 pp mean",
        color=COLORS["ours"],
        fontsize=8.3,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.8},
    )
    ax.set_title("(B) Empty / unparseable rate", loc="left")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_ylim(30, 58)
    ax.legend(loc="upper right")

    save_all(fig, "pgtm_schedule_multiseed_600")


def plot_artifact_quality() -> None:
    metrics = ["Empty", "Missing marker", "Code block", "Too short", "Repeated ngram"]
    schedule_dense = np.array([44.32, 37.3, 12.2, 4.2, 0.4])
    schedule_decay = np.array([38.81, 32.0, 13.0, 2.7, 0.3])
    floor10_200 = np.array([33.8, 29.6, 15.2, 1.1, 1.1])
    artifact_gate = np.array([28.27, 25.4, 18.37, 1.0, 1.13])

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.05),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    ax = axes[0]
    x = np.arange(len(metrics))
    width = 0.28
    ax.bar(x - width, schedule_dense, width=width, color=COLORS["dense"], label="Dense JSD @600")
    ax.bar(x, schedule_decay, width=width, color=COLORS["ours"], label="Floor10 -> decay @600")
    ax.bar(x + width, artifact_gate, width=width, color=COLORS["green"], label="Template gate @200")
    ax.set_title("(A) Output-quality indicators", loc="left")
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=22, ha="right")
    ax.set_ylim(0, 50)
    ax.legend(loc="upper right", fontsize=7.3)

    ax = axes[1]
    methods = ["Floor10\n@200", "Template gate\n@200", "Dense JSD\n@600", "Decay\n@600"]
    acc = np.array([29.5, 32.55, 25.69, 28.12])
    empty = np.array([33.8, 28.27, 44.32, 38.81])
    ax.scatter(empty, acc, s=[60, 72, 62, 72], color=[COLORS["gold"], COLORS["green"], COLORS["dense"], COLORS["ours"]])
    for label, ex, ay in zip(methods, empty, acc):
        ax.annotate(label, (ex, ay), xytext=(5, 4), textcoords="offset points", fontsize=7.8)
    ax.set_title("(B) Accuracy vs. empty rate", loc="left")
    ax.set_xlabel("Empty / unparseable rate (%)")
    ax.set_ylabel("Mean accuracy (%)")
    ax.set_xlim(22, 47)
    ax.set_ylim(24, 34.5)
    ax.grid(True, alpha=0.22)

    save_all(fig, "pgtm_artifact_quality_followup")


def main() -> None:
    set_style()
    plot_method_framework()
    plot_schedule_multiseed()
    plot_artifact_quality()
    print("Generated:")
    for name in [
        "pgtm_method_framework",
        "pgtm_schedule_multiseed_600",
        "pgtm_artifact_quality_followup",
    ]:
        print(f"  {FIG_DIR / name}.pdf/.png/.svg")


if __name__ == "__main__":
    main()
