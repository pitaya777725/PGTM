#!/usr/bin/env python
"""Render per-sample H1 PGTM gap examples for qualitative inspection.

The aggregate H1/H2 summaries decide whether the diagnostic is promising, but
the promotion rule still requires checking that high-gap tokens look like real
reasoning decisions rather than templates, EOS, or reference-only leakage.
This script turns token-level JSONL into a compact Markdown review sheet.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_METRICS = [
    "original_gap",
    "purified_subtract_gap",
    "question_conditioned_gap",
    "reference_only_gap",
]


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
    for rows in grouped.values():
        rows.sort(key=lambda r: int(r.get("token_pos", 0)))
    return grouped


def top_rows(rows: list[dict], metric: str, k: int) -> list[dict]:
    return sorted(rows, key=lambda r: float(r.get(metric, 0.0)), reverse=True)[: min(k, len(rows))]


def escape_cell(value: object) -> str:
    text = str(value).replace("\n", "\\n").replace("\r", "\\r")
    text = text.replace("|", "\\|")
    return text if text else " "


def token_preview(rows: list[dict], max_tokens: int) -> str:
    toks = [str(row.get("token", "")) for row in rows[:max_tokens]]
    suffix = " ..." if len(rows) > max_tokens else ""
    return " ".join(toks) + suffix


def metric_table(rows: list[dict], metric: str, k: int) -> list[str]:
    lines = [
        f"### {metric}",
        "",
        "| rank | pos | token | type | value | signed | ref_only | purified | q_cond |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(top_rows(rows, metric, k), start=1):
        lines.append(
            "| "
            f"{rank} | "
            f"{int(row.get('token_pos', -1))} | "
            f"`{escape_cell(row.get('token', ''))}` | "
            f"{escape_cell(row.get('token_type', 'unknown'))} | "
            f"{float(row.get(metric, 0.0)):.4f} | "
            f"{float(row.get('signed_gap', 0.0)):.4f} | "
            f"{float(row.get('reference_only_gap', 0.0)):.4f} | "
            f"{float(row.get('purified_subtract_gap', 0.0)):.4f} | "
            f"{float(row.get('question_conditioned_gap', 0.0)):.4f} |"
        )
    lines.append("")
    return lines


def sample_review_notes(rows: list[dict], top_k: int) -> list[str]:
    original = top_rows(rows, "original_gap", top_k)
    purified = top_rows(rows, "purified_subtract_gap", top_k)
    q_cond = top_rows(rows, "question_conditioned_gap", top_k)

    original_ids = {(r["sample_idx"], r["token_pos"]) for r in original}
    purified_ids = {(r["sample_idx"], r["token_pos"]) for r in purified}
    q_cond_ids = {(r["sample_idx"], r["token_pos"]) for r in q_cond}

    artifact_types = {"answer_template", "eos", "whitespace"}
    reasoning_types = {"numeric", "math_symbol", "connector", "deliberation"}

    def share(top: list[dict], types: set[str]) -> float:
        if not top:
            return 0.0
        return sum(1 for r in top if str(r.get("token_type")) in types) / len(top)

    overlap_pur = len(original_ids & purified_ids) / max(1, len(original_ids))
    overlap_qc = len(original_ids & q_cond_ids) / max(1, len(original_ids))

    return [
        "- Review prompts:",
        f"  - Original to purified overlap: {overlap_pur:.1%}; original to question-conditioned overlap: {overlap_qc:.1%}.",
        f"  - Original artifact share: {share(original, artifact_types):.1%}; purified artifact share: {share(purified, artifact_types):.1%}; question-conditioned artifact share: {share(q_cond, artifact_types):.1%}.",
        f"  - Original reasoning share: {share(original, reasoning_types):.1%}; purified reasoning share: {share(purified, reasoning_types):.1%}; question-conditioned reasoning share: {share(q_cond, reasoning_types):.1%}.",
        "  - Promote only if purified/question-conditioned top tokens still look like reasoning decisions after artifact reduction.",
        "",
    ]


def render(args) -> str:
    records = load_records(Path(args.input_jsonl))
    grouped = grouped_by_sample(records)
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]

    lines = [
        "# H1 Qualitative Token Review",
        "",
        f"- input: `{args.input_jsonl}`",
        f"- samples in file: {len(grouped)}",
        f"- rendered samples: {min(args.examples, len(grouped))}",
        f"- top_k per metric: {args.top_k}",
        "",
        "Use this sheet after the aggregate H1/H2 summaries. The goal is to catch cases where a metric looks good numerically but its high-gap tokens are templates, EOS, whitespace, or reference-only leakage.",
        "",
        "## Review Rubric",
        "",
        "- Green light: purified or question-conditioned top tokens include numeric/mathematical transitions, connectors, branch points, or deliberation words tied to reasoning.",
        "- Yellow light: top tokens are generic words but not obvious artifacts; inspect more samples or adjust `top_k`.",
        "- Red light: top tokens are mostly `\\boxed`, braces, EOS, whitespace, or final-answer formatting.",
        "",
    ]

    for sample_idx, rows in list(grouped.items())[: args.examples]:
        lines.extend(
            [
                f"## Sample {sample_idx}",
                "",
                f"- token rows: {len(rows)}",
                f"- preview: `{escape_cell(token_preview(rows, args.max_preview_tokens))}`",
                "",
                *sample_review_notes(rows, args.top_k),
            ]
        )
        for metric in metrics:
            lines.extend(metric_table(rows, metric, args.top_k))

    return "\n".join(lines)


def run(args) -> None:
    output = Path(args.output_md)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(args), encoding="utf-8")
    print(f"Wrote H1 qualitative review to {output}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_md", default="to_human/pgtm_gap_h1_examples.md")
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--examples", type=int, default=20)
    p.add_argument("--max_preview_tokens", type=int, default=80)
    p.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
