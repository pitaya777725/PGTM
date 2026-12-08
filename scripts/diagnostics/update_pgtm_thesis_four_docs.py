#!/usr/bin/env python3
"""Write PGTM thesis four-experiment follow-up status back to MD docs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


BENCHMARKS = [
    "gsm8k",
    "math",
    "minerva_math",
    "gaokao2023en",
    "college_math",
    "olympiadbench",
]

REQUIRED_RUNS = [
    "pgtm_floor10_to_jsd_decay_seed43_matched600",
    "pgtm_floor10_to_jsd_decay_seed44_matched600",
    "pgtm_floor10_to_jsd_decay_seed42_matched600_step200",
    "pgtm_floor10_to_jsd_decay_seed42_matched600_step400",
    "pgtm_floor10_artifactgate_template_seed43_matched200",
    "pgtm_floor10_artifactgate_template_seed44_matched200",
]

ANCHOR_RUNS = [
    "baseline_jsd_seed42_matched600",
    "baseline_jsd_seed43_matched600",
    "baseline_jsd_seed44_matched600",
    "baseline_jsd_seed45_matched600",
    "pgtm_floor10_to_jsd_decay_seed42_matched600",
    "pgtm_floor10_to_jsd_decay_seed45_matched600",
    "baseline_jsd_phase1",
    "numina_opsd",
]


def metric_count(eval_root: Path, run: str) -> int:
    run_dir = eval_root / run
    if not run_dir.exists():
        return 0
    return sum(1 for bench in BENCHMARKS if (run_dir / f"{bench}_metrics.json").exists())


def load_run(eval_root: Path, run: str) -> dict | None:
    if metric_count(eval_root, run) < len(BENCHMARKS):
        return None
    metrics = [json.loads((eval_root / run / f"{bench}_metrics.json").read_text(encoding="utf-8")) for bench in BENCHMARKS]
    acc = [float(m.get("acc", m.get("mean_acc"))) for m in metrics]
    empty = [int(m.get("empty_samples", 0)) for m in metrics]
    samples = [int(m.get("num_samples", 0)) for m in metrics]
    timeout = [int(m.get("timeout_samples", 0)) for m in metrics]
    return {
        "run": run,
        "mean_accuracy": sum(acc) / len(acc),
        "total_empty": sum(empty),
        "total_samples": sum(samples),
        "empty_rate": 100.0 * sum(empty) / max(sum(samples), 1),
        "total_timeout": sum(timeout),
    }


def fmt_row(eval_root: Path, run: str) -> str:
    row = load_run(eval_root, run)
    if row is None:
        return f"| `{run}` | {metric_count(eval_root, run)}/6 | NA | NA | NA | NA |"
    return (
        f"| `{run}` | 6/6 | {row['mean_accuracy']:.2f} | {row['total_empty']} | "
        f"{row['empty_rate']:.2f}% | {row['total_timeout']} |"
    )


def replace_section(path: Path, marker: str, content: str) -> None:
    start = f"<!-- {marker}_START -->"
    end = f"<!-- {marker}_END -->"
    block = f"{start}\n{content.rstrip()}\n{end}\n"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if start in old and end in old:
        before = old.split(start, 1)[0]
        after = old.split(end, 1)[1]
        new = before + block + after.lstrip("\n")
    else:
        sep = "\n\n" if old and not old.endswith("\n\n") else ""
        new = old + sep + block
    path.write_text(new, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=Path, default=Path("."))
    parser.add_argument("--eval_root", type=Path, default=Path("data/remote_eval_results"))
    parser.add_argument("--write_docs", action="store_true")
    args = parser.parse_args()

    project = args.project_dir
    eval_root = args.eval_root
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    completed_required = sum(metric_count(eval_root, run) >= 6 for run in REQUIRED_RUNS)
    complete = completed_required == len(REQUIRED_RUNS)
    monitor_note = project / "to_human" / "pgtm_thesis_four_experiment_monitor_note.md"
    monitor_text = monitor_note.read_text(encoding="utf-8").strip() if monitor_note.exists() else ""
    blocked = ("No space left" in monitor_text) or ("已退出" in monitor_text)
    status = "complete" if complete else ("blocked/incomplete" if blocked else "running/incomplete")

    lines = [
        "# PGTM Thesis Four-Experiment Follow-up",
        "",
        f"- updated: {now}",
        f"- eval_root: `{eval_root}`",
        f"- required complete: {completed_required}/{len(REQUIRED_RUNS)}",
        f"- status: {status}",
        "",
        "## Required Runs",
        "",
        "| Run | Metrics | Mean Acc | Empty | Empty Rate | Timeout |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend(fmt_row(eval_root, run) for run in REQUIRED_RUNS)

    lines.extend([
        "",
        "## Anchor Runs",
        "",
        "| Run | Metrics | Mean Acc | Empty | Empty Rate | Timeout |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    lines.extend(fmt_row(eval_root, run) for run in ANCHOR_RUNS)

    lines.extend([
        "",
        "## Current Reading",
        "",
    ])
    if complete:
        lines.append("- 四项补实验目标已全部收齐，可以据此刷新正文结论：schedule 多 seed、统一 artifact summary、checkpoint trajectory、artifact gate 多 seed 复现均已有完整 metrics。:codex-annotation{index=\"1\"}")
    else:
        missing = [run for run in REQUIRED_RUNS if metric_count(eval_root, run) < 6]
        lines.append("- 当前仍未完成全部目标，正文结论暂时只写阶段性状态，不写最终胜负。")
        lines.append("- 缺失或未满 6/6 的 run：" + ", ".join(f"`{run}`" for run in missing))

    if monitor_text:
        lines.extend(["", "## Latest Monitor", "", monitor_text])

    summary = "\n".join(lines) + "\n"
    out = project / "to_human" / "pgtm_thesis_four_experiment_followup.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(summary, encoding="utf-8")

    if args.write_docs:
        live_content = "\n".join([
            "## 2026-08-20 PGTM 论文四项补实验",
            "",
            summary,
        ])
        detail_content = "\n".join([
            "## 2026-08-20 PGTM 论文四项补实验数据",
            "",
            summary,
            "相关自动生成文档：",
            "",
            "- `to_human/pgtm_schedule_followup_summary.md`",
            "- `to_human/generation_artifact_summary_thesis_followup.md`",
            "- `to_human/pgtm_checkpoint_trajectory_followup.md`",
            "- `to_human/generation_artifact_summary_artifactgate_multiseed.md`",
            "- `to_human/pgtm_artifactgate_multiseed_summary.md`",
        ])
        thesis_content = "\n".join([
            "## 2026-08-20 四项补实验最新状态",
            "",
            summary,
            "写作边界：required runs 已全部完成后，schedule 可以写成中程稳定化的多 seed 候选证据；artifact gate 可以写成改善可解析性/empty 的多 seed 复现结果，但仍不能声称已充分解决 code-block leakage。",
        ])
        replace_section(project / "to_human" / "实验进度活文档.md", "PGTM_THESIS_FOUR_FOLLOWUP", live_content)
        replace_section(project / "to_human" / "详细实验数据.md", "PGTM_THESIS_FOUR_FOLLOWUP", detail_content)
        replace_section(project / "to_human" / "硕士论文创新点.md", "PGTM_THESIS_FOUR_FOLLOWUP", thesis_content)
        replace_section(project / "to_human" / "硕士论文_PGTM创新点_初稿.md", "PGTM_THESIS_FOUR_FOLLOWUP", thesis_content)

    print(summary)


if __name__ == "__main__":
    main()
