"""Summarize H1 PGTM gap diagnostic JSONL.

This post-processor reads token-level output from analyze_pgtm_gap.py and
produces a decision-oriented Markdown summary for the H1 promotion rule.

Example:
  python scripts/diagnostics/summarize_h1_gap.py \
    --input_jsonl data/diagnostics/pgtm_gap_h1_64.jsonl \
    --output_md to_human/pgtm_gap_h1_decision.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


METRICS = [
    "original_gap",
    "purified_subtract_gap",
    "question_conditioned_gap",
    "reference_only_gap",
]

ARTIFACT_TYPES = {"answer_template", "eos", "whitespace"}
REASONING_TYPES = {"numeric", "math_symbol", "connector", "deliberation"}


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No token records found in {path}")
    return records


def grouped_by_sample(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["sample_idx"])].append(rec)
    return grouped


def topk_indices(rows: list[dict], metric: str, k: int) -> list[int]:
    return sorted(
        range(len(rows)),
        key=lambda i: float(rows[i].get(metric, 0.0)),
        reverse=True,
    )[: min(k, len(rows))]


def metric_counts(grouped: dict[str, list[dict]], metric: str, k: int) -> Counter:
    counts = Counter()
    for rows in grouped.values():
        for i in topk_indices(rows, metric, k):
            counts[rows[i].get("token_type", "unknown")] += 1
    return counts


def share(counts: Counter, types: set[str]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return sum(counts[t] for t in types) / total


def signed_counts(records: list[dict]) -> Counter:
    counts = Counter()
    for rec in records:
        gap = float(rec.get("signed_gap", 0.0))
        if gap > 0:
            counts["positive"] += 1
        elif gap < 0:
            counts["negative"] += 1
        else:
            counts["zero"] += 1
    return counts


def representative_examples(
    grouped: dict[str, list[dict]],
    metric: str,
    k: int,
    n_examples: int,
) -> list[str]:
    lines = []
    for sample_idx, rows in list(grouped.items())[:n_examples]:
        idxs = topk_indices(rows, metric, k)
        toks = " ".join(str(rows[i]["token"]) for i in idxs)
        types = ", ".join(str(rows[i]["token_type"]) for i in idxs)
        lines.append(f"- sample `{sample_idx}`: `{toks}`")
        lines.append(f"  types: {types}")
    return lines


def decision(original_artifact: float, purified_artifact: float, purified_reasoning: float, args) -> tuple[str, list[str]]:
    reasons = []
    artifact_drop = original_artifact - purified_artifact
    if artifact_drop >= args.min_artifact_drop:
        reasons.append(
            f"artifact share drops by {artifact_drop:.1%}, meeting threshold {args.min_artifact_drop:.1%}"
        )
    else:
        reasons.append(
            f"artifact share drops by only {artifact_drop:.1%}, below threshold {args.min_artifact_drop:.1%}"
        )

    if purified_reasoning >= args.min_reasoning_share:
        reasons.append(
            f"purified reasoning-token share is {purified_reasoning:.1%}, meeting threshold {args.min_reasoning_share:.1%}"
        )
    else:
        reasons.append(
            f"purified reasoning-token share is {purified_reasoning:.1%}, below threshold {args.min_reasoning_share:.1%}"
        )

    if artifact_drop >= args.min_artifact_drop and purified_reasoning >= args.min_reasoning_share:
        return "PROMOTE_TO_200_STEP_ABLATION", reasons
    return "DO_NOT_PROMOTE_YET", reasons


def run(args) -> None:
    records = load_records(Path(args.input_jsonl))
    grouped = grouped_by_sample(records)

    counts_by_metric = {
        metric: metric_counts(grouped, metric, args.top_k)
        for metric in METRICS
    }
    shares = {
        metric: {
            "artifact": share(counts, ARTIFACT_TYPES),
            "reasoning": share(counts, REASONING_TYPES),
        }
        for metric, counts in counts_by_metric.items()
    }
    polarity = signed_counts(records)

    verdict, reasons = decision(
        shares["original_gap"]["artifact"],
        shares["purified_subtract_gap"]["artifact"],
        shares["purified_subtract_gap"]["reasoning"],
        args,
    )

    lines = [
        "# H1 Gap Diagnostic Decision Summary",
        "",
        f"- input: `{args.input_jsonl}`",
        f"- samples: {len(grouped)}",
        f"- token rows: {len(records)}",
        f"- top_k per sample: {args.top_k}",
        f"- verdict: **{verdict}**",
        "",
        "## Decision Reasons",
        "",
    ]
    lines.extend(f"- {reason}" for reason in reasons)
    lines.extend([
        "",
        "## Top-K Shares",
        "",
        "| metric | artifact share | reasoning share | top token types |",
        "|---|---:|---:|---|",
    ])
    for metric in METRICS:
        counts = counts_by_metric[metric]
        top_types = ", ".join(f"{k}:{v}" for k, v in counts.most_common(6))
        lines.append(
            f"| {metric} | {shares[metric]['artifact']:.1%} | "
            f"{shares[metric]['reasoning']:.1%} | {top_types} |"
        )

    total_signed = sum(polarity.values()) or 1
    lines.extend([
        "",
        "## Signed Gap Polarity",
        "",
        f"- positive: {polarity['positive']} ({polarity['positive'] / total_signed:.1%})",
        f"- negative: {polarity['negative']} ({polarity['negative'] / total_signed:.1%})",
        f"- zero: {polarity['zero']} ({polarity['zero'] / total_signed:.1%})",
        "",
        "## Representative Original Top Tokens",
        "",
        *representative_examples(grouped, "original_gap", args.top_k, args.examples),
        "",
        "## Representative Purified Top Tokens",
        "",
        *representative_examples(grouped, "purified_subtract_gap", args.top_k, args.examples),
        "",
        "## Next Step",
        "",
    ])
    if verdict == "PROMOTE_TO_200_STEP_ABLATION":
        lines.append(
            "Run a 200-step PGTM-purified ablation, but keep baseline JSD, PGTM-original, and AntiSD in the same evaluation batch."
        )
    else:
        lines.append(
            "Inspect qualitative examples first. Adjust purification lambda or test question-conditioned gap before training."
        )

    output = Path(args.output_md)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote H1 decision summary to {output}")
    print(f"Verdict: {verdict}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_md", default="to_human/pgtm_gap_h1_decision.md")
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--examples", type=int, default=8)
    p.add_argument("--min_artifact_drop", type=float, default=0.10)
    p.add_argument("--min_reasoning_share", type=float, default=0.25)
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
