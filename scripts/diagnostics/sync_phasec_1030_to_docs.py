#!/usr/bin/env python3
"""Sync the phase-C floor10->JSD decay 1030-step result into thesis docs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


BENCHMARKS = [
    ("gsm8k", "GSM8K"),
    ("math", "MATH"),
    ("minerva_math", "Minerva"),
    ("gaokao2023en", "Gaokao2023EN"),
    ("college_math", "College Math"),
    ("olympiadbench", "OlympiadBench"),
]


RUN = "phasec_floor10_to_jsd_decay_seed42"
BASELINES = {
    "baseline_jsd_phase1": "Dense JSD @1030",
    "numina_opsd": "PGTM weighted @1030",
    "pgtm_floor10_to_jsd_decay_seed42_matched600": "Decay @600 seed42",
}


def load_metric(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "acc": float(data.get("acc", data.get("mean_acc", 0.0))),
        "empty": int(data.get("empty_samples", data.get("empty_answers", 0))),
        "timeout": int(data.get("timeout_samples", data.get("timeout_count", 0))),
        "samples": int(data.get("num_samples", data.get("total_samples", 0))),
    }


def load_run(eval_root: Path, run: str) -> dict | None:
    run_dir = eval_root / run
    rows = []
    for bench, label in BENCHMARKS:
        metric_path = run_dir / f"{bench}_metrics.json"
        if not metric_path.exists():
            return None
        item = load_metric(metric_path)
        item["benchmark"] = label
        item["key"] = bench
        rows.append(item)
    total_samples = sum(item["samples"] for item in rows)
    total_empty = sum(item["empty"] for item in rows)
    return {
        "run": run,
        "rows": rows,
        "mean": sum(item["acc"] for item in rows) / len(rows),
        "empty": total_empty,
        "samples": total_samples,
        "empty_rate": 100.0 * total_empty / max(total_samples, 1),
        "timeout": sum(item["timeout"] for item in rows),
    }


def load_artifact_summary(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    for line in text.splitlines():
        if line.startswith(f"| {RUN} |"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            return {
                "samples": cells[1],
                "mean_acc": cells[2],
                "metric_empty": cells[3],
                "timeouts": cells[4],
                "avg_words": cells[6],
                "missing_boxed": cells[8],
                "missing_marker": cells[9],
                "code_block": cells[10],
                "too_short": cells[11],
                "repeated_token": cells[12],
                "repeated_ngram": cells[13],
            }
    return {}


def md_table(result: dict) -> str:
    lines = [
        "| Benchmark | Acc | Empty | Empty Rate | Timeout | Samples |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["rows"]:
        rate = 100.0 * row["empty"] / max(row["samples"], 1)
        lines.append(
            f"| {row['benchmark']} | {row['acc']:.2f} | {row['empty']} | "
            f"{rate:.2f}% | {row['timeout']} | {row['samples']} |"
        )
    lines.append(
        f"| **Macro/Total** | **{result['mean']:.2f}** | **{result['empty']}** | "
        f"**{result['empty_rate']:.2f}%** | **{result['timeout']}** | **{result['samples']}** |"
    )
    return "\n".join(lines)


def comparison_table(eval_root: Path, result: dict) -> str:
    lines = [
        "| 对比对象 | Mean Acc | Empty | Empty Rate | Delta Mean | Delta Empty | 结论边界 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for run, label in BASELINES.items():
        other = load_run(eval_root, run)
        if other is None:
            lines.append(f"| {label} | NA | NA | NA | NA | NA | 本地缺少完整 6/6 metrics |")
            continue
        lines.append(
            f"| {label} | {other['mean']:.2f} | {other['empty']} | {other['empty_rate']:.2f}% | "
            f"{result['mean'] - other['mean']:+.2f} | {result['empty'] - other['empty']:+d} | "
            "同源结果口径需在正文中保守表述 |"
        )
    return "\n".join(lines)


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


def latex_rows(result: dict) -> str:
    rows = []
    for row in result["rows"]:
        rate = 100.0 * row["empty"] / max(row["samples"], 1)
        rows.append(
            f"{row['benchmark']} & {row['acc']:.2f} & {row['empty']} & "
            f"{rate:.2f}\\% & {row['timeout']} \\\\"
        )
    rows.append(
        f"\\textbf{{Macro/Total}} & \\textbf{{{result['mean']:.2f}}} & "
        f"\\textbf{{{result['empty']}}} & \\textbf{{{result['empty_rate']:.2f}\\%}} & "
        f"\\textbf{{{result['timeout']}}} \\\\"
    )
    return "\n".join(rows)


def patch_latex(tex_path: Path, result: dict) -> None:
    text = tex_path.read_text(encoding="utf-8")
    text = text.replace(
        "最新多 seed 补实验显示，保留 dense JSD anchor 并将 floor10 PGTM 分支线性退火到 0 的 schedule 在 600-step 设置下优于同口径 dense JSD，平均准确率从 25.69 提升到 28.12，empty rate 从 44.32\\% 降至 38.81\\%。同时，template artifact gate 在 seed42/43/44 上改善 empty/unparseable 和 missing marker，但没有充分解决 code-block leakage。本文因此将 PGTM 定位为一种机制清楚、短程有效、中程需要 anchor/schedule 才能稳定的 token-level selective distillation 方法。",
        "最新多 seed 补实验显示，保留 dense JSD anchor 并将 floor10 PGTM 分支线性退火到 0 的 schedule 在 600-step 设置下优于同口径 dense JSD，平均准确率从 25.69 提升到 28.12，empty rate 从 44.32\\% 降至 38.81\\%。但新完成的 1030-step seed42 长程验证未延续该优势：六任务宏平均为 28.48，empty rate 为 40.99\\%，低于既有 dense JSD 1030-step baseline 的 34.07/29.20\\%。同时，template artifact gate 在 seed42/43/44 上改善 empty/unparseable 和 missing marker，但没有充分解决 code-block leakage。本文因此将 PGTM 定位为一种机制清楚、短程有效、中程有 anchor/schedule 正信号、长程仍存在稳定性边界的 token-level selective distillation 方法。",
    )
    text = text.replace(
        "需要注意，该结论仍应保持边界。第一，三 seed 样本量较小，且 seed45 上 schedule 比同 seed dense JSD 低 1.43 个百分点、empty 多 338 个；第二，该 schedule 只验证到 600 step，不能外推为 1030-step 优势；第三，300-step 小网格仍缺少 \\texttt{floor05/floor10} 的 cosine 与 early-then-off 组合。因此，本文将 schedule 写成“早期 PGTM/floor 引导 + 全程 dense anchor + 线性退火”的中程稳定化候选，而不是最终长程主方法。",
        "需要注意，该结论仍应保持边界。第一，三 seed 样本量较小，且 seed45 上 schedule 比同 seed dense JSD 低 1.43 个百分点、empty 多 338 个；第二，新完成的 1030-step seed42 长程验证没有延续 600-step 优势，说明 schedule 不能直接写成长程优于 dense OPSD；第三，300-step 小网格仍缺少 \\texttt{floor05/floor10} 的 cosine 与 early-then-off 组合。因此，本文将 schedule 写成“早期 PGTM/floor 引导 + 全程 dense anchor + 线性退火”的中程稳定化候选，而不是最终长程主方法。",
    )
    insert_after = "\\label{fig:schedule-600}\n\\end{figure}\n\n"
    phasec_section = f"""\\subsection{{1030-step schedule 长程边界验证}}

为检查 600-step schedule 正信号能否外推到完整训练长度，补充运行了 \\texttt{{phasec\\_floor10\\_to\\_jsd\\_decay\\_seed42}}，使用 \\texttt{{global\\_step\\_1030}} checkpoint 进行六任务评估。结果见表 \\ref{{tab:phasec-1030}}。该 run 的宏平均准确率为 {result['mean']:.2f}，empty/unparseable response 为 {result['empty']} 个，empty rate 为 {result['empty_rate']:.2f}\\%。相比既有 dense JSD @1030 baseline 的 34.07 mean 和 29.20\\% empty rate，该长程 schedule 结果分别低 5.59 个百分点、empty rate 高 11.79 个百分点。因此，600-step 多 seed 优势应被写成中程稳定化证据，而不能外推为 1030-step 长程优势。

\\begin{{table}}[htbp]
\\centering
\\caption{{floor10\\(\\rightarrow\\)JSD decay 的 1030-step seed42 长程结果}}
\\label{{tab:phasec-1030}}
\\begin{{tabular}}{{lrrrr}}
\\toprule
Benchmark & Acc & Empty & Empty Rate & Timeout \\\\
\\midrule
{latex_rows(result)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

输出质量进一步说明该 run 的主要问题仍是可解析性：artifact summary 显示 missing marker 约 34.9\\%、code-block leakage 约 13.3\\%、too-short 约 0.7\\%。code block 比旧 PGTM weighted @1030 的约 18.6\\% 有所降低，但 empty 与 missing marker 仍偏高，尚不能支持将该 schedule 作为长程主方法。

"""
    if "\\subsection{1030-step schedule 长程边界验证}" not in text:
        text = text.replace(insert_after, insert_after + phasec_section)
    text = text.replace(
        "\\item \\textbf{长程证据不足。} schedule 已在 600-step 多 seed 上成立，但尚未验证 1030-step 或更长训练；不能声称 PGTM/schedule 已全面替代 dense OPSD。",
        "\\item \\textbf{长程证据偏负。} schedule 已在 600-step 多 seed 上成立，但新完成的 1030-step seed42 验证未超过既有 dense JSD @1030 baseline；不能声称 PGTM/schedule 已全面替代 dense OPSD。",
    )
    text = text.replace(
        "若计算资源有限，最高优先级补实验建议如下。第一，补齐 schedule @600 的 artifact summary 表和 2--3 个 case study，并把 checkpoint trajectory 图作为主图；第二，完成缺失的 300-step 小网格，判断 linear decay 是否确实优于 cosine/early-then-off；第三，围绕 code-block leakage 做一个轻量 decoding-time guardrail 或 taxonomy-conditioned token downweighting；第四，仅在前述结果稳健后再推进 1030-step schedule。",
        "若计算资源有限，最高优先级补实验建议如下。第一，补 2--3 个 case study，把 token weight、输出文本和解析失败原因对齐；第二，完成缺失的 300-step 小网格，判断 linear decay 是否确实优于 cosine/early-then-off；第三，围绕 code-block leakage 做一个轻量 decoding-time guardrail 或 taxonomy-conditioned token downweighting；第四，若后续仍考虑长程训练，应先解决 empty/missing marker，再做多 seed 1030-step，而不是直接扩大当前 schedule。",
    )
    text = text.replace(
        "最新补实验将初稿结论向前推进了一步：floor10\\(\\rightarrow\\)JSD decay 在 600-step 多 seed 设置下优于同口径 dense JSD，说明“早期选择性引导 + 全程 dense anchor + 线性退火”是当前最可信的中程稳定化方向；template artifact gate 也在多 seed 上改善 empty/unparseable 和可解析性。但二者仍未充分解决 code-block leakage，也尚未完成长程验证。因此，PGTM 作为硕士论文创新点的稳妥定位是：一种机制明确、短程有效、通过 dense anchor/schedule 获得中程稳定化证据，并系统揭示选择性蒸馏边界的 token-level selective distillation 方法。",
        "最新补实验将初稿结论向前推进并收紧边界：floor10\\(\\rightarrow\\)JSD decay 在 600-step 多 seed 设置下优于同口径 dense JSD，说明“早期选择性引导 + 全程 dense anchor + 线性退火”是当前最可信的中程稳定化方向；但 1030-step seed42 长程验证未超过既有 dense JSD baseline，说明该优势不能直接外推。template artifact gate 也在多 seed 上改善 empty/unparseable 和可解析性，但仍未充分解决 code-block leakage。因此，PGTM 作为硕士论文创新点的稳妥定位是：一种机制明确、短程有效、通过 dense anchor/schedule 获得中程稳定化证据，并系统揭示选择性蒸馏边界的 token-level selective distillation 方法。",
    )
    tex_path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=Path, default=Path("."))
    parser.add_argument("--eval_root", type=Path, default=Path("data/remote_eval_results"))
    parser.add_argument("--write_docs", action="store_true")
    args = parser.parse_args()

    project = args.project_dir
    eval_root = args.eval_root
    result = load_run(eval_root, RUN)
    if result is None:
        raise SystemExit(f"missing complete metrics for {RUN}")

    artifact = load_artifact_summary(project / "to_human" / "generation_artifact_summary_phasec_floor10_decay_1030.md")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    block = "\n".join(
        [
            "## 2026-08-27 补充：floor10 -> JSD decay 1030-step 长程边界验证",
            "",
            f"- updated: {now}",
            f"- run: `{RUN}`",
            "- checkpoint: `/data/oldhome/gwj_sdc/zyh/pgtm_phasec_schedule_checkpoints/phasec_floor10_to_jsd_decay_seed42/global_step_1030`",
            "- eval results: `data/remote_eval_results/phasec_floor10_to_jsd_decay_seed42/`",
            "- artifact summary: `to_human/generation_artifact_summary_phasec_floor10_decay_1030.md`",
            "",
            "### Raw Metrics",
            "",
            md_table(result),
            "",
            "### 对比读数",
            "",
            comparison_table(eval_root, result),
            "",
            "### Artifact 读数",
            "",
            (
                "| Run | Avg Words | Missing Boxed | Missing Marker | Code Block | Too Short | Repeated Token | Repeated Ngram |\n"
                "|---|---:|---:|---:|---:|---:|---:|---:|\n"
                f"| `{RUN}` | {artifact.get('avg_words', 'NA')} | {artifact.get('missing_boxed', 'NA')} | "
                f"{artifact.get('missing_marker', 'NA')} | {artifact.get('code_block', 'NA')} | "
                f"{artifact.get('too_short', 'NA')} | {artifact.get('repeated_token', 'NA')} | {artifact.get('repeated_ngram', 'NA')} |"
            ),
            "",
            "### 写作结论",
            "",
            "- 这条长程 run 不支持把 600-step schedule 的 +2.42pp 中程收益直接外推到 1030-step。:codex-annotation{index=\"1\"}",
            "- 与既有 dense JSD @1030 baseline 相比，当前 1030-step schedule mean 低 5.59pp，empty rate 高 11.79pp；正文应写成“中程正信号 + 长程负边界”，而不是“长程优势”。",
            "- code-block leakage 约 13.3%，比旧 PGTM weighted @1030 的约 18.6% 低，但 empty/missing marker 仍偏高；下一项 code-block-specific guardrail 仍有必要，不过它应被定位为格式风险控制实验，不是 accuracy 主实验。",
        ]
    )

    summary_path = project / "to_human" / "pgtm_phasec_1030_boundary_summary.md"
    summary_path.write_text(block + "\n", encoding="utf-8")

    if args.write_docs:
        for name in ["实验进度活文档.md", "详细实验数据.md", "硕士论文创新点.md", "硕士论文_PGTM创新点_初稿.md"]:
            replace_section(project / "to_human" / name, "PGTM_PHASEC_1030_BOUNDARY", block)
        patch_latex(project / "to_human" / "硕士论文_PGTM创新点_整合版.tex", result)

    print(block)


if __name__ == "__main__":
    main()
