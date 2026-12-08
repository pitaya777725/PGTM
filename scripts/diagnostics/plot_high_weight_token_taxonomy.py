"""Create high-weight token taxonomy tables and publication-style figures.

The script reads token-level diagnostic JSONL files produced by the PGTM H1/H4
diagnostics. For each metric, it selects top-k high-gap tokens per sample,
summarizes token-type shares, and writes Markdown/CSV plus PDF/SVG/PNG figures.

Example:
  python scripts/diagnostics/plot_high_weight_token_taxonomy.py
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DEFAULT_INPUTS = [
    (
        "H1 Numina",
        "data/diagnostics/pgtm_gap_h1_64.jsonl",
        [
            "original_gap",
            "purified_subtract_gap",
            "question_conditioned_gap",
            "reference_only_gap",
        ],
    ),
    (
        "H4 all-wrong",
        "data/diagnostics/h4_error_gap_all_wrong_64.jsonl",
        ["reference_gap", "error_gap", "error_over_reference"],
    ),
    (
        "H4 partial",
        "data/diagnostics/h4_error_gap_partial_64.jsonl",
        ["reference_gap", "error_gap", "error_over_reference"],
    ),
]

TYPE_ORDER = [
    "word",
    "other",
    "numeric",
    "math_symbol",
    "connector",
    "answer_template",
    "deliberation",
    "eos",
    "whitespace",
    "unknown",
]

ARTIFACT_TYPES = {"answer_template", "eos", "whitespace"}
REASONING_TYPES = {"numeric", "math_symbol", "connector", "deliberation"}
NEUTRAL_TYPES = {"word", "other"}


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def group_by_sample(records: Iterable[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[str(rec.get("sample_idx", rec.get("sample_pos", "unknown")))].append(rec)
    return grouped


def topk_rows(rows: list[dict], metric: str, k: int) -> list[dict]:
    return sorted(
        rows,
        key=lambda r: float(r.get(metric, 0.0) or 0.0),
        reverse=True,
    )[: min(k, len(rows))]


def pct(part: int | float, total: int | float) -> float:
    if not total:
        return 0.0
    return 100.0 * float(part) / float(total)


def summarize_file(label: str, path: Path, metrics: list[str], top_k: int) -> tuple[list[dict], dict[str, list[dict]]]:
    records = load_jsonl(path)
    grouped = group_by_sample(records)
    rows = []
    top_examples: dict[str, list[dict]] = {}

    for metric in metrics:
        counts = Counter()
        metric_values = []
        selected = []
        for sample_idx, sample_rows in grouped.items():
            picked = topk_rows(sample_rows, metric, top_k)
            selected.extend(picked)
            for rec in picked:
                token_type = str(rec.get("token_type") or "unknown")
                counts[token_type] += 1
                metric_values.append(float(rec.get(metric, 0.0) or 0.0))

        total = sum(counts.values())
        reasoning = sum(counts[t] for t in REASONING_TYPES)
        artifact = sum(counts[t] for t in ARTIFACT_TYPES)
        neutral = sum(counts[t] for t in NEUTRAL_TYPES)

        for token_type in TYPE_ORDER:
            if counts[token_type] or token_type in {"word", "other", "numeric", "math_symbol", "connector", "answer_template"}:
                rows.append(
                    {
                        "dataset": label,
                        "metric": metric,
                        "token_type": token_type,
                        "count": counts[token_type],
                        "share": pct(counts[token_type], total),
                        "top_k": top_k,
                        "samples": len(grouped),
                        "total_top_tokens": total,
                        "reasoning_share": pct(reasoning, total),
                        "artifact_share": pct(artifact, total),
                        "neutral_share": pct(neutral, total),
                        "mean_metric": sum(metric_values) / len(metric_values) if metric_values else 0.0,
                    }
                )

        top_examples[f"{label}::{metric}"] = sorted(
            selected,
            key=lambda r: float(r.get(metric, 0.0) or 0.0),
            reverse=True,
        )[:12]

    return rows, top_examples


def compact_summary(rows: list[dict]) -> list[dict]:
    seen = {}
    for row in rows:
        key = (row["dataset"], row["metric"])
        if key not in seen:
            seen[key] = {
                "dataset": row["dataset"],
                "metric": row["metric"],
                "reasoning_share": row["reasoning_share"],
                "artifact_share": row["artifact_share"],
                "neutral_share": row["neutral_share"],
                "mean_metric": row["mean_metric"],
                "total_top_tokens": row["total_top_tokens"],
                "samples": row["samples"],
                "top_k": row["top_k"],
            }
    return list(seen.values())


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "metric",
        "token_type",
        "count",
        "share",
        "top_k",
        "samples",
        "total_top_tokens",
        "reasoning_share",
        "artifact_share",
        "neutral_share",
        "mean_metric",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_taxonomy(rows: list[dict], output_prefix: Path) -> None:
    df = pd.DataFrame(rows)
    core = df[df["dataset"].eq("H1 Numina")].copy()
    core = core[core["token_type"].isin(["word", "other", "numeric", "math_symbol", "connector", "answer_template"])]
    metric_order = [
        "original_gap",
        "purified_subtract_gap",
        "question_conditioned_gap",
        "reference_only_gap",
    ]
    core["metric"] = pd.Categorical(core["metric"], categories=metric_order, ordered=True)
    core["token_type"] = pd.Categorical(core["token_type"], categories=TYPE_ORDER, ordered=True)
    core = core.sort_values(["metric", "token_type"])
    metric_labels = {
        "original_gap": "original",
        "purified_subtract_gap": "purified",
        "question_conditioned_gap": "q-conditioned",
        "reference_only_gap": "ref-only",
        "reference_gap": "reference",
        "error_gap": "error",
        "error_over_reference": "error-ref",
    }
    core["metric_display"] = core["metric"].map(metric_labels)

    summary = pd.DataFrame(compact_summary(rows))
    summary["metric_label"] = summary["dataset"] + "\n" + summary["metric"].map(metric_labels).fillna(summary["metric"])

    sns.set_theme(style="white", context="paper", font_scale=1.0)
    palette = sns.color_palette("colorblind", n_colors=6)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.0, 3.8),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    ax = axes[0]
    pivot = core.pivot(index="metric_display", columns="token_type", values="share").fillna(0.0)
    pivot = pivot[[c for c in TYPE_ORDER if c in pivot.columns]]
    pivot.plot(kind="bar", stacked=True, ax=ax, color=palette, width=0.78, edgecolor="white", linewidth=0.4)
    ax.set_title("(A) H1 top-token taxonomy", loc="left", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Top-k token share (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(
        title="",
        frameon=False,
        fontsize=7,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    selected = summary[
        summary["metric"].isin(["original_gap", "question_conditioned_gap", "reference_only_gap", "error_gap"])
    ].copy()
    selected = selected[selected["dataset"].isin(["H1 Numina", "H4 all-wrong", "H4 partial"])]
    selected = selected.sort_values(["dataset", "metric"])
    y = range(len(selected))
    ax.barh(y, selected["reasoning_share"], color=palette[2], label="reasoning")
    ax.barh(
        y,
        selected["artifact_share"],
        left=selected["reasoning_share"],
        color=palette[3],
        label="artifact",
    )
    ax.set_yticks(list(y))
    ax.set_yticklabels(selected["metric_label"], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Share among top-k tokens (%)")
    ax.set_title("(B) Reasoning vs artifact", loc="left", fontweight="bold")
    ax.set_xlim(0, max(30, float((selected["reasoning_share"] + selected["artifact_share"]).max()) + 5))
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".pdf", ".svg", ".png"]:
        dpi = 300 if suffix == ".png" else None
        fig.savefig(output_prefix.with_suffix(suffix), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_markdown(path: Path, rows: list[dict], examples: dict[str, list[dict]], figure_prefix: Path) -> None:
    summary = compact_summary(rows)
    summary = sorted(summary, key=lambda r: (r["dataset"], r["metric"]))

    lines = [
        "# High-Weight Token Taxonomy",
        "",
        "本文档汇总已有 PGTM token-level 诊断 JSONL 中每个样本 top-k high-gap token 的类型分布，供论文解释性分析和作图使用。",
        "",
        f"- top_k per sample: {summary[0]['top_k'] if summary else 'NA'}",
        f"- figure: `{figure_prefix.with_suffix('.pdf')}` / `{figure_prefix.with_suffix('.svg')}` / `{figure_prefix.with_suffix('.png')}`",
        "",
        "## Compact Shares",
        "",
        "| dataset | metric | reasoning share | artifact share | neutral share | mean metric | top tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['dataset']} | `{row['metric']}` | "
            f"{row['reasoning_share']:.1f}% | {row['artifact_share']:.1f}% | "
            f"{row['neutral_share']:.1f}% | {row['mean_metric']:.4f} | {row['total_top_tokens']} |"
        )

    lines.extend(
        [
            "",
            "## Token-Type Details",
            "",
            "| dataset | metric | token type | count | share |",
            "|---|---|---|---:|---:|",
        ]
    )
    detail_rows = sorted(rows, key=lambda r: (r["dataset"], r["metric"], TYPE_ORDER.index(r["token_type"]) if r["token_type"] in TYPE_ORDER else 999))
    for row in detail_rows:
        if row["count"] == 0:
            continue
        lines.append(
            f"| {row['dataset']} | `{row['metric']}` | {row['token_type']} | "
            f"{row['count']} | {row['share']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Representative Highest-Gap Tokens",
            "",
            "以下是按全局 gap 值排序的最高 token 示例。它们用于辅助人工判断 high-weight token 是否真的像推理决策点，而不是普通词或格式模板。",
            "",
        ]
    )
    for key, items in sorted(examples.items()):
        dataset, metric = key.split("::", 1)
        lines.extend([f"### {dataset} / `{metric}`", ""])
        lines.append("| sample | token | type | value |")
        lines.append("|---:|---|---|---:|")
        for rec in items:
            token = str(rec.get("token", "")).replace("|", "\\|").replace("\n", "\\n")
            value = float(rec.get(metric, 0.0) or 0.0)
            lines.append(
                f"| {rec.get('sample_idx', 'NA')} | `{token}` | {rec.get('token_type', 'unknown')} | {value:.4f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Paper-Ready Takeaway",
            "",
            "- 原始 PGTM high-gap top tokens 主要由 ordinary word / other 构成，reasoning-token share 偏低；这支持“privileged gap 不是天然关键推理 token 定位器”的谨慎表述。",
            "- question-conditioned / reference-only gap 的 reasoning share 更高，但仍没有达到强 promotion 标准，需要 qualitative heatmap 或更强 taxonomy 才能支撑训练主线。",
            "- H4 error-conditioned gap 在 all-wrong/partial 子集上没有明显超过 reference gap，说明 raw error context 暂时不能作为 ECSD+PGTM 的直接证据。",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_input_spec(spec: str) -> tuple[str, str, list[str]]:
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError("Input spec must be label:path:metric1,metric2")
    label, path, metrics = parts
    return label, path, [m.strip() for m in metrics.split(",") if m.strip()]


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        action="append",
        help="Custom input spec: label:path:metric1,metric2. May be repeated.",
    )
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--output_md", default="to_human/high_weight_token_taxonomy.md")
    p.add_argument("--output_csv", default="data/diagnostics/high_weight_token_taxonomy.csv")
    p.add_argument("--figure_prefix", default="to_human/figures/high_weight_token_taxonomy")
    return p


def run(args: argparse.Namespace) -> None:
    specs = [parse_input_spec(item) for item in args.input] if args.input else DEFAULT_INPUTS
    rows: list[dict] = []
    examples: dict[str, list[dict]] = {}
    for label, path_str, metrics in specs:
        path = Path(path_str)
        if not path.exists():
            print(f"[skip] missing input: {path}")
            continue
        file_rows, file_examples = summarize_file(label, path, metrics, args.top_k)
        rows.extend(file_rows)
        examples.update(file_examples)

    if not rows:
        raise ValueError("No input records were summarized")

    write_csv(Path(args.output_csv), rows)
    plot_taxonomy(rows, Path(args.figure_prefix))
    write_markdown(Path(args.output_md), rows, examples, Path(args.figure_prefix))

    print(f"Wrote CSV: {args.output_csv}")
    print(f"Wrote Markdown: {args.output_md}")
    print(f"Wrote figures: {args.figure_prefix}.pdf/.svg/.png")


if __name__ == "__main__":
    run(build_argparser().parse_args())
