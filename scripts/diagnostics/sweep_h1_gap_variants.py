#!/usr/bin/env python
"""Compare H1 gap variants from an existing token-level JSONL.

This is a cheap post-processor: it does not load a model. It recomputes
purified-subtract gaps for multiple lambdas from original/reference-only gaps
already written by analyze_pgtm_gap.py, and compares them with
question-conditioned gap.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ARTIFACT_TYPES = {"answer_template", "eos", "whitespace"}
REASONING_TYPES = {"numeric", "math_symbol", "connector", "deliberation"}
USEFUL_TYPES = {"word", "numeric", "math_symbol", "connector", "deliberation"}


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def grouped_by_sample(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["sample_idx"])].append(rec)
    return grouped


def metric_value(rec: dict, metric: str) -> float:
    if metric.startswith("purified_lambda_"):
        lam = float(metric.rsplit("_", 1)[-1])
        return max(
            0.0,
            float(rec.get("original_gap", 0.0))
            - lam * float(rec.get("reference_only_gap", 0.0)),
        )
    return float(rec.get(metric, 0.0))


def topk_indices(rows: list[dict], metric: str, k: int) -> list[int]:
    return sorted(
        range(len(rows)),
        key=lambda i: metric_value(rows[i], metric),
        reverse=True,
    )[: min(k, len(rows))]


def share(counts: Counter, types: set[str]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return sum(counts[t] for t in types) / total


def summarize_metric(grouped: dict[str, list[dict]], metric: str, top_k: int) -> dict:
    counts = Counter()
    nonzero_top = 0
    total_top = 0
    for rows in grouped.values():
        for idx in topk_indices(rows, metric, top_k):
            rec = rows[idx]
            counts[rec.get("token_type", "unknown")] += 1
            total_top += 1
            if metric_value(rec, metric) > 0:
                nonzero_top += 1
    artifact = share(counts, ARTIFACT_TYPES)
    reasoning = share(counts, REASONING_TYPES)
    useful = share(counts, USEFUL_TYPES)
    score = reasoning - artifact
    return {
        "artifact": artifact,
        "reasoning": reasoning,
        "useful": useful,
        "score": score,
        "nonzero_top": (nonzero_top / total_top) if total_top else 0.0,
        "counts": counts,
    }


def examples(grouped: dict[str, list[dict]], metric: str, top_k: int, limit: int) -> list[str]:
    lines: list[str] = []
    for sample_idx, rows in list(grouped.items())[:limit]:
        idxs = topk_indices(rows, metric, top_k)
        toks = " ".join(str(rows[i]["token"]) for i in idxs)
        types = ", ".join(str(rows[i]["token_type"]) for i in idxs)
        lines.append(f"- sample `{sample_idx}`: `{toks}`")
        lines.append(f"  types: {types}")
    return lines


def run(args: argparse.Namespace) -> None:
    records = load_records(Path(args.input_jsonl))
    grouped = grouped_by_sample(records)
    metrics = ["original_gap", "question_conditioned_gap", "reference_only_gap"]
    metrics += [f"purified_lambda_{lam:g}" for lam in args.lambdas]

    summaries = {metric: summarize_metric(grouped, metric, args.top_k) for metric in metrics}
    ranked = sorted(metrics, key=lambda m: summaries[m]["score"], reverse=True)

    lines = [
        "# H1 Gap Variant Sweep",
        "",
        f"- input: `{args.input_jsonl}`",
        f"- samples: {len(grouped)}",
        f"- token rows: {len(records)}",
        f"- top_k per sample: {args.top_k}",
        "",
        "## Ranked Summary",
        "",
        "| rank | metric | artifact | reasoning | useful | nonzero top-k | score(reasoning-artifact) | top token types |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for rank, metric in enumerate(ranked, 1):
        summary = summaries[metric]
        top_types = ", ".join(f"{k}:{v}" for k, v in summary["counts"].most_common(7))
        lines.append(
            f"| {rank} | {metric} | {summary['artifact']:.1%} | "
            f"{summary['reasoning']:.1%} | {summary['useful']:.1%} | "
            f"{summary['nonzero_top']:.1%} | {summary['score']:.1%} | {top_types} |"
        )

    best = ranked[0]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- best by reasoning-artifact score: `{best}`",
            "- Use this as a diagnostic ranking only; promotion still requires qualitative inspection.",
            "- If all variants have low reasoning share, do not launch Phase B training.",
            "",
            f"## Representative Top Tokens: {best}",
            "",
            *examples(grouped, best, args.top_k, args.examples),
            "",
        ]
    )

    output = Path(args.output_md)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote H1 variant sweep to {output}")
    print(f"Best metric: {best}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_md", default="to_human/pgtm_gap_h1_variant_sweep.md")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 1.0, 1.5, 2.0],
    )
    return parser


if __name__ == "__main__":
    run(build_argparser().parse_args())
