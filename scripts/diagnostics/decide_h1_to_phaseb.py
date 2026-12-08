#!/usr/bin/env python
"""Combine H1/H2 reports into a Phase B go/no-go decision."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


H1_PROMOTE = "PROMOTE_TO_200_STEP_ABLATION"
H2_SUPPORTIVE = "SIGNED_REVERSAL_RISK_FOUND"


def read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Required report not found: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Required report is empty: {path}")
    return text


def extract_verdict(text: str) -> str:
    match = re.search(r"verdict:\s*\*\*([^*]+)\*\*", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"verdict:\s*([A-Z0-9_]+)", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return "UNKNOWN"


def count_rendered_samples(text: str) -> int:
    return len(re.findall(r"^## Sample\s+", text, flags=re.MULTILINE))


def decide(h1_verdict: str, h2_verdict: str, rendered_samples: int, min_examples: int) -> tuple[str, list[str], list[str]]:
    blockers: list[str] = []
    warnings: list[str] = []

    if h1_verdict != H1_PROMOTE:
        blockers.append(f"H1 verdict is `{h1_verdict}`, not `{H1_PROMOTE}`.")

    if rendered_samples < min_examples:
        blockers.append(
            f"Only {rendered_samples} qualitative samples were rendered; require at least {min_examples}."
        )

    if h2_verdict != H2_SUPPORTIVE:
        warnings.append(
            f"H2 verdict is `{h2_verdict}`. This does not automatically block Phase B, but weakens the AntiSD-vs-PGTM story."
        )

    if blockers:
        return "BLOCK_PHASEB", blockers, warnings
    if warnings:
        return "PHASEB_ALLOWED_WITH_H2_WARNING", blockers, warnings
    return "PHASEB_ALLOWED", blockers, warnings


def run(args) -> None:
    h1_text = read_text(Path(args.h1_decision_md))
    h2_text = read_text(Path(args.h2_report_md))
    examples_text = read_text(Path(args.examples_md))

    h1_verdict = extract_verdict(h1_text)
    h2_verdict = extract_verdict(h2_text)
    rendered_samples = count_rendered_samples(examples_text)
    decision, blockers, warnings = decide(h1_verdict, h2_verdict, rendered_samples, args.min_examples)

    lines = [
        "# H1/H2 to Phase B Gate Decision",
        "",
        f"- H1 decision report: `{args.h1_decision_md}`",
        f"- H2 signed/unsigned report: `{args.h2_report_md}`",
        f"- H1 qualitative examples: `{args.examples_md}`",
        f"- H1 verdict: **{h1_verdict}**",
        f"- H2 verdict: **{h2_verdict}**",
        f"- rendered qualitative samples: {rendered_samples}",
        f"- required qualitative samples: {args.min_examples}",
        f"- combined decision: **{decision}**",
        "",
    ]

    if blockers:
        lines.extend(["## Blockers", ""])
        lines.extend(f"- {item}" for item in blockers)
        lines.append("")

    if warnings:
        lines.extend(["## Warnings", ""])
        lines.extend(f"- {item}" for item in warnings)
        lines.append("")

    lines.extend(["## Required Human Check", ""])
    lines.append(
        "Before launching Phase B, inspect the qualitative examples and confirm that high-weight purified/question-conditioned tokens are reasoning decisions rather than answer templates, EOS, whitespace, or reference-only leakage."
    )
    lines.append("")

    lines.extend(["## Recommended Next Command", ""])
    if decision == "BLOCK_PHASEB":
        lines.extend(
            [
                "Do not launch Phase B yet. Inspect H1 examples and either adjust the gap definition/purification lambda or pivot to ECSD error-conditioned gap.",
                "",
                "```bash",
                "python scripts/diagnostics/render_h1_examples.py --input_jsonl data/diagnostics/pgtm_gap_h1_64.jsonl --output_md to_human/pgtm_gap_h1_examples.md",
                "```",
            ]
        )
    else:
        lines.extend(
            [
                "Dry-run Phase B first; execute only after confirming GPU assignment and paths.",
                "",
                "```bash",
                "bash scripts/launch_phaseb_core_ablations.sh",
                "EXECUTE=1 bash scripts/launch_phaseb_core_ablations.sh",
                "```",
            ]
        )

    output = Path(args.output_md)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote H1-to-PhaseB gate decision to {output}")
    print(f"Decision: {decision}")

    if args.strict and decision == "BLOCK_PHASEB":
        raise SystemExit(1)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h1_decision_md", default="to_human/pgtm_gap_h1_decision.md")
    p.add_argument("--h2_report_md", default="to_human/pgtm_gap_h2_signed_unsigned.md")
    p.add_argument("--examples_md", default="to_human/pgtm_gap_h1_examples.md")
    p.add_argument("--output_md", default="to_human/h1_to_phaseb_gate.md")
    p.add_argument("--min_examples", type=int, default=20)
    p.add_argument("--strict", action="store_true", help="Exit nonzero when Phase B is blocked.")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
