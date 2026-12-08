"""Summarize H2 signed-vs-unsigned PGTM/AntiSD breakdown.

Input is the token-level JSONL produced by analyze_pgtm_gap.py. The report
compares unsigned PGTM top tokens against signed-gap polarity buckets, with
special attention to tokens that a signed reversal method would likely repel.

Example:
  python scripts/diagnostics/summarize_h2_signed_gap.py \
    --input_jsonl data/diagnostics/pgtm_gap_h1_64.jsonl \
    --output_md to_human/pgtm_gap_h2_signed_unsigned.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


USEFUL_TYPES = {"numeric", "math_symbol", "connector", "deliberation", "word"}
ARTIFACT_TYPES = {"answer_template", "eos", "whitespace"}


def load_records(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No token records found in {path}")
    return rows


def grouped_by_sample(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["sample_idx"])].append(rec)
    return grouped


def topk(rows: list[dict], key_fn, k: int) -> list[dict]:
    return sorted(rows, key=key_fn, reverse=True)[: min(k, len(rows))]


def type_counts(rows: list[dict]) -> Counter:
    return Counter(str(r.get("token_type", "unknown")) for r in rows)


def share(rows: list[dict], types: set[str]) -> float:
    if not rows:
        return 0.0
    return sum(1 for r in rows if str(r.get("token_type")) in types) / len(rows)


def token_list(rows: list[dict]) -> str:
    return " ".join(str(r.get("token", "")) for r in rows)


def summarize_overlap(grouped: dict[str, list[dict]], k: int) -> dict[str, float]:
    overlaps = []
    positive_overlaps = []
    negative_overlaps = []
    for rows in grouped.values():
        unsigned = topk(rows, lambda r: float(r.get("original_gap", 0.0)), k)
        positive = topk(
            [r for r in rows if float(r.get("signed_gap", 0.0)) > 0],
            lambda r: float(r.get("signed_gap", 0.0)),
            k,
        )
        negative = topk(
            [r for r in rows if float(r.get("signed_gap", 0.0)) < 0],
            lambda r: abs(float(r.get("signed_gap", 0.0))),
            k,
        )
        unsigned_ids = {(r["sample_idx"], r["token_pos"]) for r in unsigned}
        pos_ids = {(r["sample_idx"], r["token_pos"]) for r in positive}
        neg_ids = {(r["sample_idx"], r["token_pos"]) for r in negative}
        denom = max(1, len(unsigned_ids))
        positive_overlaps.append(len(unsigned_ids & pos_ids) / denom)
        negative_overlaps.append(len(unsigned_ids & neg_ids) / denom)
        overlaps.append(len(unsigned_ids & (pos_ids | neg_ids)) / denom)
    return {
        "signed_abs_overlap": sum(overlaps) / max(1, len(overlaps)),
        "positive_overlap": sum(positive_overlaps) / max(1, len(positive_overlaps)),
        "negative_overlap": sum(negative_overlaps) / max(1, len(negative_overlaps)),
    }


def decision(positive_rows: list[dict], args) -> tuple[str, list[str]]:
    reasons = []
    useful_positive = share(positive_rows, USEFUL_TYPES)
    artifact_positive = share(positive_rows, ARTIFACT_TYPES)
    if useful_positive >= args.useful_positive_threshold:
        reasons.append(
            f"positive signed-gap top tokens are {useful_positive:.1%} useful-token types, above threshold {args.useful_positive_threshold:.1%}"
        )
    else:
        reasons.append(
            f"positive signed-gap top tokens are only {useful_positive:.1%} useful-token types, below threshold {args.useful_positive_threshold:.1%}"
        )
    if artifact_positive <= args.artifact_positive_max:
        reasons.append(
            f"positive signed-gap artifacts are {artifact_positive:.1%}, not artifact-dominated"
        )
    else:
        reasons.append(
            f"positive signed-gap artifacts are {artifact_positive:.1%}, suggesting signed reversal may target artifacts"
        )
    if useful_positive >= args.useful_positive_threshold and artifact_positive <= args.artifact_positive_max:
        return "SIGNED_REVERSAL_RISK_FOUND", reasons
    return "MATH_BREAKDOWN_INCONCLUSIVE", reasons


def run(args) -> None:
    records = load_records(Path(args.input_jsonl))
    grouped = grouped_by_sample(records)

    unsigned_top = []
    positive_top = []
    negative_top = []
    for rows in grouped.values():
        unsigned_top.extend(topk(rows, lambda r: float(r.get("original_gap", 0.0)), args.top_k))
        positive_top.extend(
            topk(
                [r for r in rows if float(r.get("signed_gap", 0.0)) > 0],
                lambda r: float(r.get("signed_gap", 0.0)),
                args.top_k,
            )
        )
        negative_top.extend(
            topk(
                [r for r in rows if float(r.get("signed_gap", 0.0)) < 0],
                lambda r: abs(float(r.get("signed_gap", 0.0))),
                args.top_k,
            )
        )

    verdict, reasons = decision(positive_top, args)
    overlaps = summarize_overlap(grouped, args.top_k)

    lines = [
        "# H2 Signed vs Unsigned Gap Breakdown",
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
    lines.extend(f"- {r}" for r in reasons)
    lines.extend([
        "",
        "## Token Type Counts",
        "",
        "| bucket | useful share | artifact share | top token types |",
        "|---|---:|---:|---|",
    ])
    for name, rows in [
        ("unsigned_original_top", unsigned_top),
        ("positive_signed_gap_top", positive_top),
        ("negative_signed_gap_top", negative_top),
    ]:
        counts = type_counts(rows)
        top_types = ", ".join(f"{k}:{v}" for k, v in counts.most_common(8))
        lines.append(
            f"| {name} | {share(rows, USEFUL_TYPES):.1%} | "
            f"{share(rows, ARTIFACT_TYPES):.1%} | {top_types} |"
        )

    lines.extend([
        "",
        "## Overlap With Unsigned PGTM Top Tokens",
        "",
        f"- signed absolute overlap: {overlaps['signed_abs_overlap']:.1%}",
        f"- positive signed overlap: {overlaps['positive_overlap']:.1%}",
        f"- negative signed overlap: {overlaps['negative_overlap']:.1%}",
        "",
        "## Positive Signed-Gap Examples",
        "",
    ])

    for sample_idx, rows in list(grouped.items())[: args.examples]:
        pos = topk(
            [r for r in rows if float(r.get("signed_gap", 0.0)) > 0],
            lambda r: float(r.get("signed_gap", 0.0)),
            args.top_k,
        )
        if not pos:
            continue
        lines.append(f"- sample `{sample_idx}`: `{token_list(pos)}`")
        lines.append("  types: " + ", ".join(str(r.get("token_type")) for r in pos))

    lines.extend([
        "",
        "## Interpretation",
        "",
        "Positive signed-gap tokens are the tokens most exposed to AntiSD-style signed reversal. If this bucket contains many useful numeric, algebraic, connector, API, or semantic tokens, that supports PGTM's unsigned weighting story. If it is mostly answer templates or EOS, math-only evidence is weaker and the next step should be a code-domain breakdown.",
    ])

    output = Path(args.output_md)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote H2 signed/unsigned report to {output}")
    print(f"Verdict: {verdict}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_md", default="to_human/pgtm_gap_h2_signed_unsigned.md")
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--examples", type=int, default=8)
    p.add_argument("--useful_positive_threshold", type=float, default=0.35)
    p.add_argument("--artifact_positive_max", type=float, default=0.50)
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
