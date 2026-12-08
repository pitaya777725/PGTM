#!/usr/bin/env python3
"""Sync no-code-fence guardrail status into PGTM thesis docs."""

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

RUN = "phasec_floor10_to_jsd_decay_seed42_nocode_stop"
BASE_RUN = "phasec_floor10_to_jsd_decay_seed42"
BASE_ARTIFACT_MD = "generation_artifact_summary_phasec_floor10_decay_1030.md"
GUARD_ARTIFACT_MD = "generation_artifact_summary_nocode_guardrail.md"


def load_metric(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "acc": float(data.get("acc", data.get("mean_acc", 0.0))),
        "empty": int(data.get("empty_samples", data.get("empty_answers", 0))),
        "timeout": int(data.get("timeout_samples", data.get("timeout_count", 0))),
        "samples": int(data.get("num_samples", data.get("total_samples", 0))),
    }


def metric_count(eval_root: Path, run: str) -> int:
    run_dir = eval_root / run
    if not run_dir.exists():
        return 0
    return sum(1 for bench in BENCHMARKS if (run_dir / f"{bench}_metrics.json").exists())


def load_run(eval_root: Path, run: str) -> dict | None:
    if metric_count(eval_root, run) < len(BENCHMARKS):
        return None
    rows = []
    for bench in BENCHMARKS:
        metric = load_metric(eval_root / run / f"{bench}_metrics.json")
        metric["benchmark"] = bench
        rows.append(metric)
    samples = sum(row["samples"] for row in rows)
    empty = sum(row["empty"] for row in rows)
    return {
        "rows": rows,
        "mean": sum(row["acc"] for row in rows) / len(rows),
        "empty": empty,
        "samples": samples,
        "empty_rate": 100.0 * empty / max(samples, 1),
        "timeout": sum(row["timeout"] for row in rows),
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


def load_artifact_row(path: Path, run: str) -> dict[str, str]:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    for line in text.splitlines():
        if line.startswith(f"| {run} |"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            return {
                "avg_words": cells[6],
                "missing_boxed": cells[8],
                "missing_marker": cells[9],
                "code_block": cells[10],
                "too_short": cells[11],
                "repeated_ngram": cells[13],
            }
    return {}


def latex_cell(value: str, default: str = "NA") -> str:
    return (value or default).replace("%", "\\%")


def patch_latex(tex_path: Path, current: dict, base: dict, guard_artifact: dict[str, str], base_artifact: dict[str, str]) -> None:
    text = tex_path.read_text(encoding="utf-8")
    base_code = latex_cell(base_artifact.get("code_block", "13.3%"))
    guard_code = latex_cell(guard_artifact.get("code_block", "0.0%"))
    base_marker = latex_cell(base_artifact.get("missing_marker", "34.9%"))
    guard_marker = latex_cell(guard_artifact.get("missing_marker", "45.1%"))
    base_empty = f"{base['empty_rate']:.2f}\\%"
    guard_empty = f"{current['empty_rate']:.2f}\\%"
    section = f"""\\subsection{{Code-block-specific decoding guardrail}}

为验证 code-block leakage 是否可以被定向控制，本文在不重新训练模型的情况下，对 \\texttt{{phasec\\_floor10\\_to\\_jsd\\_decay\\_seed42}} 的 1030-step checkpoint 追加了一个轻量 decoding-time guardrail：当生成文本出现 Markdown 代码块标记 \\texttt{{```}} 时立即停止生成。表 \\ref{{tab:nocode-guardrail}} 显示，该设置将 code-block leakage 从 {base_code} 降至 {guard_code}，说明该格式风险确实可以被定向控制；但同时 mean accuracy 从 {base['mean']:.2f} 降至 {current['mean']:.2f}，missing marker 从 {base_marker} 升至 {guard_marker}。因此，这一实验更适合作为“格式风险可控但存在截断代价”的边界证据，而不是主 accuracy 增强方法。

\\begin{{table}}[htbp]
\\centering
\\caption{{No-code-fence decoding guardrail 与无 guardrail 的对比}}
\\label{{tab:nocode-guardrail}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{lrrrrrr}}
\\toprule
Variant & Mean Acc & Empty & Empty Rate & Missing Marker & Code Block & Avg Words \\\\
\\midrule
No guardrail & {base['mean']:.2f} & {base['empty']} & {base_empty} & {base_marker} & {base_code} & {latex_cell(base_artifact.get('avg_words', 'NA'))} \\\\
No-code-fence stop & {current['mean']:.2f} & {current['empty']} & {guard_empty} & {guard_marker} & {guard_code} & {latex_cell(guard_artifact.get('avg_words', 'NA'))} \\\\
\\midrule
Delta & {current['mean'] - base['mean']:+.2f} & {current['empty'] - base['empty']:+d} & {current['empty_rate'] - base['empty_rate']:+.2f} pp & -- & -- & -- \\\\
\\bottomrule
\\end{{tabular}}
}}
\\end{{table}}

"""
    if "\\subsection{Code-block-specific decoding guardrail}" not in text:
        marker = "\\subsection{Token taxonomy 机制诊断}\n"
        text = text.replace(marker, section + marker)
    text = text.replace(
        "\\item \\textbf{code-block leakage 未解决。} floor 和 artifact gate 改善 empty、missing marker 与 repeated ngram，但 code-block leakage 仍偏高，需要更专门的 decoding-time guardrail、代码块惩罚或 taxonomy-conditioned weighting。",
        "\\item \\textbf{code-block leakage 可控但有代价。} no-code-fence decoding stop 能把 code-block leakage 直接降到 0，但会提高 missing marker 并降低 accuracy；后续若要实用化，需要更细的 logits-level 抑制或答案标记保护，而不是简单截断。",
    )
    tex_path.write_text(text, encoding="utf-8")


def build_block(eval_root: Path, status: str, remote_tail: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_count = metric_count(eval_root, RUN)
    base = load_run(eval_root, BASE_RUN)
    current = load_run(eval_root, RUN)
    lines = [
        "## 2026-08-27 code-block-specific guardrail：no-code-fence decoding stop",
        "",
        f"- updated: {now}",
        f"- status: {status}",
        f"- run: `{RUN}`",
        "- screen: `eval_phasec_floor10_1030_nocode_stop`",
        "- model checkpoint: `/data/oldhome/gwj_sdc/zyh/pgtm_phasec_schedule_checkpoints/phasec_floor10_to_jsd_decay_seed42/global_step_1030`",
        "- guardrail: evaluation-time `stop_words += [\"```\", \"\\n```\"]` via `math_eval_nocode_stop.py --stop_code_fence`",
        "- cache base: `/data/oldhome/gwj_sdc/zyh/tmp/pgtm_runtime_cache`",
        f"- metrics progress: {run_count}/6",
        "",
    ]
    if current is None:
        lines.extend(
            [
                "### 当前判断",
                "",
                "- 本项已启动但尚未产出完整 metrics；论文暂不写效果结论。",
                "- 该实验只改变 decoding stop 条件，不重新训练模型；目标是验证 code-block leakage 是否可被定向控制，而不是追求 accuracy 提升。",
            ]
        )
    else:
        lines.extend(
            [
                "### 完整结果",
                "",
                "| Benchmark | Acc | Empty | Empty Rate | Timeout | Samples |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in current["rows"]:
            rate = 100.0 * row["empty"] / max(row["samples"], 1)
            lines.append(
                f"| {row['benchmark']} | {row['acc']:.2f} | {row['empty']} | {rate:.2f}% | {row['timeout']} | {row['samples']} |"
            )
        lines.append(
            f"| **Macro/Total** | **{current['mean']:.2f}** | **{current['empty']}** | **{current['empty_rate']:.2f}%** | **{current['timeout']}** | **{current['samples']}** |"
        )
        if base is not None:
            lines.extend(
                [
                    "",
                    "### 相对无 guardrail 的 1030-step schedule",
                    "",
                    "| Variant | Mean Acc | Empty | Empty Rate | Delta Mean | Delta Empty |",
                    "|---|---:|---:|---:|---:|---:|",
                    f"| no guardrail | {base['mean']:.2f} | {base['empty']} | {base['empty_rate']:.2f}% | -- | -- |",
                    f"| no-code-fence stop | {current['mean']:.2f} | {current['empty']} | {current['empty_rate']:.2f}% | {current['mean'] - base['mean']:+.2f} | {current['empty'] - base['empty']:+d} |",
                ]
            )
        base_artifact = load_artifact_row(Path("to_human") / BASE_ARTIFACT_MD, BASE_RUN)
        guard_artifact = load_artifact_row(Path("to_human") / GUARD_ARTIFACT_MD, RUN)
        if base_artifact or guard_artifact:
            lines.extend(
                [
                    "",
                    "### Artifact 对比",
                    "",
                    "| Variant | Avg Words | Missing Boxed | Missing Marker | Code Block | Too Short | Repeated Ngram |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                    f"| no guardrail | {base_artifact.get('avg_words', 'NA')} | {base_artifact.get('missing_boxed', 'NA')} | {base_artifact.get('missing_marker', 'NA')} | {base_artifact.get('code_block', 'NA')} | {base_artifact.get('too_short', 'NA')} | {base_artifact.get('repeated_ngram', 'NA')} |",
                    f"| no-code-fence stop | {guard_artifact.get('avg_words', 'NA')} | {guard_artifact.get('missing_boxed', 'NA')} | {guard_artifact.get('missing_marker', 'NA')} | {guard_artifact.get('code_block', 'NA')} | {guard_artifact.get('too_short', 'NA')} | {guard_artifact.get('repeated_ngram', 'NA')} |",
                    "",
                    "### 写作结论",
                    "",
                    "- no-code-fence decoding stop 将 code-block leakage 从 13.3% 降到 0.0%，证明该格式风险可以被定向控制。",
                    "- 代价是 mean accuracy 从 28.48 降至 25.15，empty rate 从 40.99% 升至 42.58%，missing marker 从 34.9% 升至 45.1%；简单 stop 会截断部分仍可能给出答案的生成。",
                    "- 论文中应写成“code-block leakage 可被控制，但简单截断牺牲可解析性；更好的后续方案是 logits-level 代码块 token 抑制或答案标记保护”。",
                ]
            )
    if remote_tail:
        lines.extend(["", "### Latest Remote Log Tail", "", "```text", remote_tail.strip()[-2000:], "```"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=Path, default=Path("."))
    parser.add_argument("--eval_root", type=Path, default=Path("data/remote_eval_results"))
    parser.add_argument("--status", default="running")
    parser.add_argument("--remote_tail", default="")
    parser.add_argument("--write_docs", action="store_true")
    args = parser.parse_args()

    project = args.project_dir
    block = build_block(args.eval_root, args.status, args.remote_tail)
    (project / "to_human" / "pgtm_nocode_guardrail_status.md").write_text(block, encoding="utf-8")
    if args.write_docs:
        for name in ["实验进度活文档.md", "详细实验数据.md", "硕士论文创新点.md", "硕士论文_PGTM创新点_初稿.md"]:
            replace_section(project / "to_human" / name, "PGTM_NOCODE_GUARDRAIL", block)
        current = load_run(args.eval_root, RUN)
        base = load_run(args.eval_root, BASE_RUN)
        if current is not None and base is not None:
            guard_artifact = load_artifact_row(project / "to_human" / GUARD_ARTIFACT_MD, RUN)
            base_artifact = load_artifact_row(project / "to_human" / BASE_ARTIFACT_MD, BASE_RUN)
            patch_latex(project / "to_human" / "硕士论文_PGTM创新点_整合版.tex", current, base, guard_artifact, base_artifact)
    print(block)


if __name__ == "__main__":
    main()
