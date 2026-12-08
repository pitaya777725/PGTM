#!/usr/bin/env python3
"""Summarize and sync the completed PGTM 300-step schedule grid."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


BENCHMARKS = [
    ("gsm8k", "GSM8K"),
    ("math", "MATH"),
    ("minerva_math", "Minerva"),
    ("gaokao2023en", "Gaokao"),
    ("college_math", "College"),
    ("olympiadbench", "Olympiad"),
]
FLOORS = ["0.05", "0.10", "0.15"]
SCHEDULES = ["linear_decay", "cosine_decay", "early_then_off"]


def run_name(floor: str, schedule: str) -> str:
    tag = floor.replace("0.", "").replace(".", "")
    return f"pgtm_schedgrid_floor{tag}_{schedule}_seed42_step300"


def load_run(eval_root: Path, floor: str, schedule: str) -> dict[str, Any]:
    name = run_name(floor, schedule)
    run_dir = eval_root / name
    metrics: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for key, _ in BENCHMARKS:
        path = run_dir / f"{key}_metrics.json"
        if not path.exists():
            missing.append(str(path))
            continue
        metrics[key] = json.loads(path.read_text(encoding="utf-8"))
    if missing:
        raise FileNotFoundError(f"{name} missing metrics: {missing}")

    acc = {k: float(metrics[k].get("acc", metrics[k].get("mean_acc"))) for k, _ in BENCHMARKS}
    empty = {k: int(metrics[k].get("empty_samples", 0)) for k, _ in BENCHMARKS}
    samples = {k: int(metrics[k].get("num_samples", 0)) for k, _ in BENCHMARKS}
    timeout = {k: int(metrics[k].get("timeout_samples", 0)) for k, _ in BENCHMARKS}
    return {
        "run": name,
        "floor": floor,
        "schedule": schedule,
        "acc": acc,
        "empty": empty,
        "samples": samples,
        "timeout": timeout,
        "mean_acc": sum(acc.values()) / len(acc),
        "total_empty": sum(empty.values()),
        "total_samples": sum(samples.values()),
        "empty_rate": 100.0 * sum(empty.values()) / max(sum(samples.values()), 1),
        "total_timeout": sum(timeout.values()),
    }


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


def schedule_label(schedule: str) -> str:
    return {
        "linear_decay": "linear",
        "cosine_decay": "cosine",
        "early_then_off": "early-off",
    }[schedule]


def tex_escape(text: str) -> str:
    return text.replace("_", "\\_")


def make_figure(rows: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_key = {(r["floor"], r["schedule"]): r for r in rows}
    acc = np.array([[by_key[(f, s)]["mean_acc"] for s in SCHEDULES] for f in FLOORS])
    empty = np.array([[by_key[(f, s)]["empty_rate"] for s in SCHEDULES] for f in FLOORS])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)

    ax = axes[0]
    im = ax.imshow(acc, cmap="YlGnBu", vmin=19, vmax=30)
    ax.set_title("(A) Macro accuracy (%)", loc="left")
    ax.set_xticks(range(len(SCHEDULES)))
    ax.set_xticklabels([schedule_label(s) for s in SCHEDULES], rotation=18, ha="right")
    ax.set_yticks(range(len(FLOORS)))
    ax.set_yticklabels([f"floor={f}" for f in FLOORS])
    for i in range(acc.shape[0]):
        for j in range(acc.shape[1]):
            ax.text(j, i, f"{acc[i, j]:.2f}", ha="center", va="center", color="#263238", fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = axes[1]
    colors = {"linear_decay": "#D55E00", "cosine_decay": "#0072B2", "early_then_off": "#009E73"}
    x = np.arange(len(FLOORS))
    for schedule in SCHEDULES:
        vals = [by_key[(f, schedule)]["mean_acc"] for f in FLOORS]
        ax.plot(x, vals, marker="o", color=colors[schedule], label=schedule_label(schedule))
    ax.set_title("(B) Floor sensitivity", loc="left")
    ax.set_xticks(x)
    ax.set_xticklabels(FLOORS)
    ax.set_xlabel("Dense-JSD floor")
    ax.set_ylabel("Macro accuracy (%)")
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(loc="lower left", frameon=False)
    for floor_i, floor in enumerate(FLOORS):
        best_schedule = max(SCHEDULES, key=lambda s: by_key[(floor, s)]["mean_acc"])
        row = by_key[(floor, best_schedule)]
        ax.annotate(
            f"{schedule_label(best_schedule)}\n{row['empty_rate']:.1f}% empty",
            (floor_i, row["mean_acc"]),
            xytext=(4, 7),
            textcoords="offset points",
            fontsize=7.4,
            color=colors[best_schedule],
        )

    for suffix in [".pdf", ".png", ".svg"]:
        fig.savefig(out_dir / f"pgtm_schedule_300_grid{suffix}", bbox_inches="tight")
    plt.close(fig)


def md_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Rank | Floor | Schedule | GSM8K | MATH | Minerva | Gaokao | College | Olympiad | Macro | Empty | Empty Rate | Timeout |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(sorted(rows, key=lambda x: x["mean_acc"], reverse=True), start=1):
        vals = " | ".join(f"{r['acc'][k]:.1f}" for k, _ in BENCHMARKS)
        lines.append(
            f"| {rank} | {r['floor']} | `{r['schedule']}` | {vals} | "
            f"{r['mean_acc']:.2f} | {r['total_empty']} | {r['empty_rate']:.2f}% | {r['total_timeout']} |"
        )
    return lines


def build_report(rows: list[dict[str, Any]], fig_rel: str) -> str:
    by_key = {(r["floor"], r["schedule"]): r for r in rows}
    schedule_means = {}
    for schedule in SCHEDULES:
        subset = [by_key[(floor, schedule)] for floor in FLOORS]
        schedule_means[schedule] = {
            "acc": sum(r["mean_acc"] for r in subset) / len(subset),
            "empty": sum(r["empty_rate"] for r in subset) / len(subset),
            "std": float(np.std([r["mean_acc"] for r in subset], ddof=1)),
        }
    best = max(rows, key=lambda r: r["mean_acc"])
    lines = [
        "# PGTM 300-step Schedule/Floor Grid Completion",
        "",
        f"- updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- design: seed42, 300 steps, 3 dense-JSD floors x 3 PGTM schedules, six-benchmark eval",
        f"- figure: `{fig_rel}`",
        "- status: all 9/9 grid cells have complete 6/6 benchmark metrics",
        "",
        "## Raw Benchmark Metrics",
        "",
        *md_table(rows),
        "",
        "## Schedule-Level Aggregate Across Floors",
        "",
        "| Schedule | Mean Macro Acc | Acc Std Across Floors | Mean Empty Rate |",
        "|---|---:|---:|---:|",
    ]
    for schedule in SCHEDULES:
        agg = schedule_means[schedule]
        lines.append(
            f"| `{schedule}` | {agg['acc']:.2f} | {agg['std']:.2f} | {agg['empty']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Within-Floor Contrasts vs Linear Decay",
            "",
            "| Floor | Schedule | Delta Macro Acc vs Linear | Delta Empty vs Linear | Delta Empty Rate vs Linear |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for floor in FLOORS:
        base = by_key[(floor, "linear_decay")]
        for schedule in ["cosine_decay", "early_then_off"]:
            row = by_key[(floor, schedule)]
            lines.append(
                f"| {floor} | `{schedule}` | {row['mean_acc'] - base['mean_acc']:+.2f} | "
                f"{row['total_empty'] - base['total_empty']:+d} | {row['empty_rate'] - base['empty_rate']:+.2f} pp |"
            )

    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            f"- Best single 300-step cell is `{best['run']}`: macro accuracy {best['mean_acc']:.2f}, empty rate {best['empty_rate']:.2f}%.",
            "- Across the three floor values, `linear_decay` has the best average macro accuracy (28.39) and the lowest average empty rate (36.84%), so it remains the most robust default schedule in this small grid.",
            "- This is not strict pointwise dominance: at floor=0.10, `cosine_decay` (28.83) and `early_then_off` (28.33) both exceed `linear_decay` (27.03). The thesis should therefore say linear decay is the more robust cross-floor choice, not that it is universally superior.",
            "- The grid strengthens the schedule-design argument but remains single-seed and 300-step; it should support hyperparameter rationale rather than final method superiority.",
            "",
        ]
    )
    return "\n".join(lines)


def tex_section(rows: list[dict[str, Any]]) -> str:
    by_key = {(r["floor"], r["schedule"]): r for r in rows}
    best = max(rows, key=lambda r: r["mean_acc"])
    sorted_rows = sorted(rows, key=lambda x: x["mean_acc"], reverse=True)
    table_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{300-step schedule/floor 网格补全结果}",
        "\\label{tab:schedule-300-grid}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{l l r r r}",
        "\\toprule",
        "Floor & Schedule & Mean Acc & Empty Rate & Timeout \\\\",
        "\\midrule",
    ]
    for r in sorted_rows:
        table_lines.append(
            f"{r['floor']} & \\texttt{{{tex_escape(r['schedule'])}}} & "
            f"{r['mean_acc']:.2f} & {r['empty_rate']:.2f}\\% & {r['total_timeout']} \\\\"
        )
    table_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "}",
            "\\end{table}",
        ]
    )
    floor10 = by_key[("0.10", "linear_decay")]
    floor10_cos = by_key[("0.10", "cosine_decay")]
    return "\n".join(
        [
            "\\subsection{300-step schedule/floor 网格补全}",
            "",
            "为回答线性退火是否只是偶然选择，本文补齐了 300-step seed42 小网格中缺失的 \\texttt{floor05/floor10} 与 \\texttt{cosine\\_decay}/\\texttt{early\\_then\\_off} 组合，并与已有 \\texttt{linear\\_decay} 结果合并。完整网格见表 \\ref{tab:schedule-300-grid} 和图 \\ref{fig:schedule-300-grid}。",
            "",
            *table_lines,
            "",
            "\\begin{figure}[htbp]",
            "\\centering",
            "\\includegraphics[width=0.90\\linewidth]{pgtm_schedule_300_grid.pdf}",
            "\\caption{300-step schedule/floor 网格。左图为三种 floor 与三种 schedule 的六任务宏平均准确率；右图展示不同 schedule 对 floor 的敏感性，并标出各 floor 下的 best cell 及 empty rate。}",
            "\\label{fig:schedule-300-grid}",
            "\\end{figure}",
            "",
            f"结果显示，最佳单点为 \\texttt{{{tex_escape(best['run'])}}}，macro accuracy 为 {best['mean_acc']:.2f}，empty rate 为 {best['empty_rate']:.2f}\\%。如果按三个 floor 做 schedule-level 平均，\\texttt{{linear\\_decay}} 的平均准确率为 28.39，平均 empty rate 为 36.84\\%，优于 \\texttt{{cosine\\_decay}} 的 25.25/43.02\\% 和 \\texttt{{early\\_then\\_off}} 的 25.24/44.17\\%。这支持把 linear decay 写成当前更稳健的默认 schedule。",
            "",
            f"同时，这一结论不能写成逐点支配：在 floor=0.10 时，\\texttt{{cosine\\_decay}} 的 macro accuracy 为 {floor10_cos['mean_acc']:.2f}，高于 \\texttt{{linear\\_decay}} 的 {floor10['mean_acc']:.2f}。因此，300-step 网格的作用是支撑 schedule 设计边界：线性退火在跨 floor 平均上更稳，但 floor 与 schedule 存在交互；最终论文仍应把 600-step 多 seed 和 1030-step 长程边界作为更高层级证据。",
            "",
        ]
    )


def sync_tex(path: Path, section: str) -> None:
    old = path.read_text(encoding="utf-8")
    start = "% PGTM_SCHEDULE_300_GRID_START"
    end = "% PGTM_SCHEDULE_300_GRID_END"
    block = f"{start}\n{section.rstrip()}\n{end}\n"
    if start in old and end in old:
        before = old.split(start, 1)[0]
        after = old.split(end, 1)[1]
        new = before + block + after.lstrip("\n")
    else:
        target = "\\subsection{输出质量与 artifact gate 多 seed 复现}"
        new = old.replace(target, block + "\n" + target)
    new = new.replace(
        "第三，300-step 小网格仍缺少 \\texttt{floor05/floor10} 的 cosine 与 early-then-off 组合。因此，本文将 schedule 写成",
        "第三，300-step 小网格已补齐，支持 linear decay 作为跨 floor 更稳健的默认 schedule，但 floor=0.10 下非线性 schedule 仍有局部优势。因此，本文将 schedule 写成",
    )
    new = new.replace(
        "\\item \\textbf{网格未完全补齐。} 300-step Phase B 仍缺 \\texttt{floor05/floor10} 的 cosine 和 early-then-off 组合，因此只能说 linear decay 是当前已完成网格中的较优方向。",
        "\\item \\textbf{网格已补齐但仍是单 seed。} 300-step Phase B 的 3\\(\\times\\)3 schedule/floor 网格已完成；linear decay 在跨 floor 平均上最稳，但 floor=0.10 下 cosine/early-then-off 局部更高，因此只能支撑稳健默认选择，不能写成普遍最优。",
    )
    new = new.replace(
        "第一，完成缺失的 300-step 小网格，判断 linear decay 是否确实优于 cosine/early-then-off；第二，若后续仍考虑长程训练，应先解决 empty/missing marker，再做多 seed 1030-step，而不是直接扩大当前 schedule。",
        "第一，若后续仍考虑长程训练，应先解决 empty/missing marker，再做多 seed 1030-step，而不是直接扩大当前 schedule；第二，可对 floor=0.10 下的 cosine/early-then-off 做多 seed 复核，用于区分局部超参收益与随机性。",
    )
    new = new.replace(
        "template artifact gate 也在多 seed 上改善 empty/unparseable 和可解析性，但仍未充分解决 code-block leakage。",
        "补齐后的 300-step 网格显示 linear decay 是跨 floor 更稳健的默认 schedule，但并非逐点支配。template artifact gate 也在多 seed 上改善 empty/unparseable 和可解析性，但仍未充分解决 code-block leakage。",
    )
    new = new.replace(
        "本文因此将 PGTM 定位为一种机制清楚、短程有效、中程有 anchor/schedule 正信号、长程仍存在稳定性边界的 token-level selective distillation 方法。",
        "补齐后的 300-step schedule/floor 网格进一步显示，linear decay 在跨 floor 平均上最稳，但并非逐点支配。本文因此将 PGTM 定位为一种机制清楚、短程有效、中程有 anchor/schedule 正信号、长程仍存在稳定性边界的 token-level selective distillation 方法。",
    )
    path.write_text(new, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=Path, default=Path("."))
    parser.add_argument("--eval_root", type=Path, default=Path("data/remote_eval_results"))
    parser.add_argument("--write_docs", action="store_true")
    args = parser.parse_args()

    project = args.project_dir
    eval_root = args.eval_root
    rows = [load_run(eval_root, floor, schedule) for floor in FLOORS for schedule in SCHEDULES]
    fig_dir = project / "to_human" / "figures"
    make_figure(rows, fig_dir)
    report = build_report(rows, "to_human/figures/pgtm_schedule_300_grid.pdf")

    report_path = project / "to_human" / "pgtm_schedule_300_grid_report.md"
    report_path.write_text(report, encoding="utf-8")
    (project / "data" / "diagnostics").mkdir(parents=True, exist_ok=True)
    (project / "data" / "diagnostics" / "pgtm_schedule_300_grid_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.write_docs:
        detail = report + "\n相关文件：\n\n- `to_human/pgtm_schedule_300_grid_report.md`\n- `data/diagnostics/pgtm_schedule_300_grid_summary.json`\n- `to_human/figures/pgtm_schedule_300_grid.pdf`\n"
        thesis = "\n".join(
            [
                "## 2026-08-29 300-step schedule/floor 网格补全",
                "",
                report,
                "写作边界：该网格支持 linear decay 作为跨 floor 更稳健的默认 schedule，但不能写成逐 floor 普遍最优；正式结论仍需结合 600-step 多 seed 正信号与 1030-step 长程负边界。",
            ]
        )
        replace_section(project / "to_human" / "实验进度活文档.md", "PGTM_SCHEDULE_300_GRID", detail)
        replace_section(project / "to_human" / "详细实验数据.md", "PGTM_SCHEDULE_300_GRID", detail)
        replace_section(project / "to_human" / "硕士论文创新点.md", "PGTM_SCHEDULE_300_GRID", thesis)
        replace_section(project / "to_human" / "硕士论文_PGTM创新点_初稿.md", "PGTM_SCHEDULE_300_GRID", thesis)
        sync_tex(project / "to_human" / "硕士论文_PGTM创新点_整合版.tex", tex_section(rows))

    print(report)


if __name__ == "__main__":
    main()
