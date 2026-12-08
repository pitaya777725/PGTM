#!/usr/bin/env python
"""Check whether the PGTM research workflow is ready for the next gate."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CheckItem:
    label: str
    path: Path
    required: bool = True


def exists_label(path: Path) -> str:
    return "OK" if path.exists() else "MISSING"


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path)


def find_first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def build_report(project_dir: Path) -> tuple[str, bool]:
    project_dir = project_dir.resolve()
    model_path = Path(
        os.environ.get(
            "MODEL_PATH",
            project_dir / "checkpoints/numina_opsd_baseline_gt_max1030/global_step_1030",
        )
    )
    data_path = Path(
        os.environ.get(
            "DATA_PATH",
            project_dir / "data/numina_hint/selfdistill_hint_prompts_train.jsonl",
        )
    )

    required_files = [
        CheckItem("OPSD training entrypoint", project_dir / "train_opsd.py"),
        CheckItem("PGTM-v2 implementation", project_dir / "ecsd/pgtm_v2.py"),
        CheckItem("H1 offline scorer", project_dir / "scripts/diagnostics/analyze_pgtm_gap.py"),
        CheckItem("H1 launcher", project_dir / "scripts/diagnostics/run_h1_gap_diagnostic.sh"),
        CheckItem("H1 gate wrapper", project_dir / "scripts/run_h1_gate.sh"),
        CheckItem("H1-to-PhaseB gate decider", project_dir / "scripts/diagnostics/decide_h1_to_phaseb.py"),
        CheckItem("H1 decision summarizer", project_dir / "scripts/diagnostics/summarize_h1_gap.py"),
        CheckItem("H2 signed/unsigned summarizer", project_dir / "scripts/diagnostics/summarize_h2_signed_gap.py"),
        CheckItem("H1 qualitative renderer", project_dir / "scripts/diagnostics/render_h1_examples.py"),
        CheckItem("Phase B launcher", project_dir / "scripts/launch_phaseb_core_ablations.sh"),
        CheckItem("Phase B summarizer", project_dir / "scripts/diagnostics/summarize_phaseb_results.py"),
        CheckItem("Artifact summarizer", project_dir / "scripts/diagnostics/summarize_generation_artifacts.py"),
        CheckItem("Phase C launcher", project_dir / "scripts/run_phasec_1030.sh"),
        CheckItem("Phase C eval wrapper", project_dir / "scripts/eval_phasec_model.sh"),
        CheckItem("H1 protocol", project_dir / "experiments/H1_purified_gap_diagnostics/protocol.md"),
        CheckItem("H2 protocol", project_dir / "experiments/H2_signed_unsigned_breakdown/protocol.md"),
        CheckItem("H5 protocol", project_dir / "experiments/H5_drift_and_artifacts/protocol.md"),
    ]

    h1_jsonl = find_first_existing(
        [
            project_dir / "data/diagnostics/pgtm_gap_h1_64.jsonl",
            project_dir / "data/diagnostics/pgtm_gap_h1_4.jsonl",
        ]
    )
    h1_reports = [
        project_dir / "to_human/pgtm_gap_h1_report.md",
        project_dir / "to_human/pgtm_gap_h1_decision.md",
        project_dir / "to_human/pgtm_gap_h2_signed_unsigned.md",
        project_dir / "to_human/pgtm_gap_h1_examples.md",
    ]
    phaseb_summary = project_dir / "to_human/phaseb_core_ablation_summary.md"
    artifact_summary = project_dir / "to_human/generation_artifact_summary.md"
    h1_to_phaseb_gate = project_dir / "to_human/h1_to_phaseb_gate.md"

    missing_required = [item for item in required_files if item.required and not item.path.exists()]

    lines: list[str] = [
        "# PGTM Research Readiness Check",
        "",
        "This report checks the local research workflow and points to the next runnable gate.",
        "",
        "## Repository Assets",
        "",
        "| Status | Asset | Path |",
        "|---|---|---|",
    ]

    for item in required_files:
        lines.append(f"| {exists_label(item.path)} | {item.label} | `{rel(item.path, project_dir)}` |")

    lines.extend(
        [
            "",
            "## Training Environment Inputs",
            "",
            "| Status | Input | Path |",
            "|---|---|---|",
            f"| {exists_label(model_path)} | MODEL_PATH | `{model_path}` |",
            f"| {exists_label(data_path)} | DATA_PATH | `{data_path}` |",
            "",
            "Missing `MODEL_PATH` or `DATA_PATH` is expected on a local planning checkout. It becomes blocking only on the training machine.",
            "",
            "## Gate Outputs",
            "",
            "| Status | Output | Path |",
            "|---|---|---|",
            f"| {'OK' if h1_jsonl else 'MISSING'} | H1 token JSONL | `{rel(h1_jsonl, project_dir) if h1_jsonl else 'data/diagnostics/pgtm_gap_h1_64.jsonl'}` |",
        ]
    )

    for report in h1_reports:
        lines.append(f"| {exists_label(report)} | H1/H2 report | `{rel(report, project_dir)}` |")
    lines.append(f"| {exists_label(phaseb_summary)} | Phase B summary | `{rel(phaseb_summary, project_dir)}` |")
    lines.append(f"| {exists_label(artifact_summary)} | Artifact summary | `{rel(artifact_summary, project_dir)}` |")
    lines.append(f"| {exists_label(h1_to_phaseb_gate)} | H1-to-PhaseB gate | `{rel(h1_to_phaseb_gate, project_dir)}` |")

    if missing_required:
        next_action = "Repair missing repository assets before running experiments."
        command = "python scripts/diagnostics/check_research_readiness.py"
    elif not model_path.exists() or not data_path.exists():
        next_action = "Move to the training machine or set MODEL_PATH/DATA_PATH to mounted paths, then run the H1 gate wrapper."
        command = "MODEL_PATH=/path/to/checkpoint DATA_PATH=/path/to/selfdistill_hint_prompts_train.jsonl bash scripts/run_h1_gate.sh"
    elif h1_jsonl is None:
        next_action = "Run the H1 gate wrapper, which runs smoke first and then the 64-sample diagnostic if the smoke passes."
        command = "MODEL_PATH=/path/to/checkpoint DATA_PATH=/path/to/selfdistill_hint_prompts_train.jsonl bash scripts/run_h1_gate.sh"
    elif any(not path.exists() for path in h1_reports):
        next_action = "Regenerate H1/H2 summaries from the H1 JSONL before launching training."
        command = "bash scripts/diagnostics/run_h1_gap_diagnostic.sh"
    elif not h1_to_phaseb_gate.exists():
        next_action = "Combine H1/H2 reports into the Phase B gate decision before launching any ablation."
        command = "python scripts/diagnostics/decide_h1_to_phaseb.py"
    elif not phaseb_summary.exists():
        next_action = "If H1/H2 support PGTM, dry-run and launch Phase B, then evaluate and summarize."
        command = "bash scripts/launch_phaseb_core_ablations.sh"
    elif not artifact_summary.exists():
        next_action = "Run artifact guardrails over Phase B eval generations before promoting Phase C."
        command = "bash scripts/summarize_generation_artifacts.sh"
    else:
        next_action = "Review Phase B and artifact reports, then promote exactly one candidate to Phase C if gates pass."
        command = "RUN_NAME=phasec_pgtm_weighted EXTRA_ARGS=\"--pgtm_v2 --pgtm_loss_type pgtm\" bash scripts/run_phasec_1030.sh"

    lines.extend(
        [
            "",
            "## Recommended Next Action",
            "",
            next_action,
            "",
            "```bash",
            command,
            "```",
            "",
        ]
    )

    return "\n".join(lines), bool(missing_required)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_dir", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--output_md",
        type=Path,
        default=None,
        help="Defaults to <project_dir>/to_human/research_readiness.md",
    )
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if required repo assets are missing.")
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    output_md = args.output_md or (project_dir / "to_human/research_readiness.md")
    report, has_missing_required = build_report(project_dir)

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(report, encoding="utf-8")
    print(f"[readiness] wrote {output_md}")
    if args.strict and has_missing_required:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
