#!/usr/bin/env python3
"""Build qualitative PGTM case studies and sync them into thesis docs."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path


CASE_IDS = [0, 1, 2]
DOCS = [
    "实验进度活文档.md",
    "详细实验数据.md",
    "硕士论文创新点.md",
    "硕士论文_PGTM创新点_初稿.md",
]


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            item.setdefault("idx", line_idx)
            rows.append(item)
    return rows


def clean_token(token: str) -> str:
    return (
        token.replace("Ġ", " ")
        .replace("Ċ", "\\n")
        .replace("<|endoftext|>", "EOS")
        .strip()
        or "SPACE"
    )


def decode_tokens(rows: list[dict]) -> str:
    text = "".join(str(row.get("token", "")) for row in rows)
    text = text.replace("Ġ", " ").replace("Ċ", "\n")
    text = text.replace("<|endoftext|>", "\n<eos>")
    return text.strip()


def compact(text: str, limit: int = 520) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def md_cell(value: object) -> str:
    return str(value).replace("\n", "<br>").replace("|", "\\|")


def latex_escape(value: object) -> str:
    text = str(value)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def top_tokens(rows: list[dict], metric: str, k: int = 8) -> list[dict]:
    values = [float(row.get(metric, 0.0)) for row in rows]
    scale = max(values) if values else 0.0
    ordered = sorted(rows, key=lambda row: float(row.get(metric, 0.0)), reverse=True)[:k]
    out = []
    for row in ordered:
        gap = float(row.get(metric, 0.0))
        weight = 0.10 + 0.90 * gap / scale if scale > 0 else 0.10
        out.append(
            {
                "pos": int(row.get("token_pos", -1)),
                "token": clean_token(str(row.get("token", ""))),
                "type": str(row.get("token_type", "unknown")),
                "gap": gap,
                "weight": weight,
                "signed": float(row.get("signed_gap", 0.0)),
                "ref_only": float(row.get("reference_only_gap", 0.0)),
            }
        )
    return out


def parse_status(text: str) -> dict[str, object]:
    has_marker = "\\boxed" in text or "boxed{" in text or "####" in text
    has_code = "```" in text
    word_count = len(text.split())
    if has_marker:
        reason = "包含答案标记，理论上可进入标准解析流程。"
    elif word_count < 8:
        reason = "输出过短且缺少答案标记，容易被评测器记为空/不可解析。"
    elif text.endswith("<eos>"):
        reason = "自然结束但缺少 boxed/#### 标记；即使文本中有普通答案，也容易被严格解析器判为 missing marker。"
    else:
        reason = "诊断生成被 max_completion_tokens 截断且缺少 boxed/#### 标记；主要风险是最终答案未落到可解析格式。"
    return {
        "has_marker": has_marker,
        "has_code": has_code,
        "word_count": word_count,
        "reason": reason,
    }


def build_cases(project: Path, data_path: Path, gap_path: Path, case_ids: list[int]) -> list[dict]:
    data = {int(row.get("idx", i)): row for i, row in enumerate(load_jsonl(data_path))}
    gap_rows = load_jsonl(gap_path)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in gap_rows:
        grouped[int(row["sample_idx"])].append(row)
    cases = []
    for case_id in case_ids:
        rows = sorted(grouped[case_id], key=lambda row: int(row.get("token_pos", 0)))
        item = data[case_id]
        output = decode_tokens(rows)
        status = parse_status(output)
        cases.append(
            {
                "id": case_id,
                "source": item.get("source", "unknown"),
                "question": str(item.get("question", "")),
                "ground_truth": str(item.get("ground_truth", "")),
                "output": output,
                "status": status,
                "top_original": top_tokens(rows, "original_gap"),
                "top_purified": top_tokens(rows, "purified_subtract_gap"),
                "top_qcond": top_tokens(rows, "question_conditioned_gap"),
            }
        )
    return cases


def render_token_table(tokens: list[dict]) -> list[str]:
    lines = [
        "| rank | pos | token | type | gap | weight proxy | signed | ref-only |",
        "|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for i, tok in enumerate(tokens, 1):
        lines.append(
            f"| {i} | {tok['pos']} | `{md_cell(tok['token'])}` | {tok['type']} | "
            f"{tok['gap']:.3f} | {tok['weight']:.2f} | {tok['signed']:.3f} | {tok['ref_only']:.3f} |"
        )
    return lines


def render_md(cases: list[dict], data_path: Path, gap_path: Path) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "## 2026-08-27 PGTM qualitative case studies",
        "",
        f"- updated: {now}",
        f"- data: `{data_path}`",
        f"- token diagnostic: `{gap_path}`",
        "- scope: 3 examples from the offline H1 diagnostic set; weights are floor10-style normalized proxies from token-level privileged gap, not a fresh training-time trace.",
        "- purpose: align problem text, PGTM high-weight tokens, model output, marker/parse status, and failure cause.",
        "",
        "### Summary",
        "",
        "| Case | Source | GT | Marker | Code block | Words | Failure / Takeaway |",
        "|---:|---|---|---|---|---:|---|",
    ]
    for case in cases:
        status = case["status"]
        lines.append(
            f"| {case['id']} | {case['source']} | `{md_cell(case['ground_truth'])}` | "
            f"{'yes' if status['has_marker'] else 'no'} | {'yes' if status['has_code'] else 'no'} | "
            f"{status['word_count']} | {md_cell(status['reason'])} |"
        )
    lines.extend(
        [
            "",
            "### Case Details",
            "",
        ]
    )
    for case in cases:
        status = case["status"]
        lines.extend(
            [
                f"#### Case {case['id']} ({case['source']})",
                "",
                f"- question: {compact(case['question'], 700)}",
                f"- ground truth: `{md_cell(case['ground_truth'])}`",
                f"- marker/parse status: marker={'yes' if status['has_marker'] else 'no'}, code_block={'yes' if status['has_code'] else 'no'}, words={status['word_count']}; {status['reason']}",
                f"- output preview: {compact(case['output'], 900)}",
                "",
                "**Top original-gap tokens**",
                "",
                *render_token_table(case["top_original"]),
                "",
                "**Top purified-gap tokens**",
                "",
                *render_token_table(case["top_purified"]),
                "",
                "**Top question-conditioned tokens**",
                "",
                *render_token_table(case["top_qcond"]),
                "",
            ]
        )
    lines.extend(
        [
            "### 写作结论",
            "",
            "- 个案支持 PGTM 的机制直觉：高 gap token 经常落在计算动作、变量/数值和解题结构转换处，说明 privileged context 的影响确实能定位一部分有学习价值的位置。",
            "- 个案也暴露边界：question-conditioned/reference-only top token 中会出现题面数字、普通名词或 Markdown 标题，说明 high-gap 不等于纯 reasoning token。",
            "- 三个诊断输出均缺少 boxed/#### answer marker；这与主实验中的 missing marker/empty 问题一致，支持论文把 dense anchor、schedule 和 format guardrail 写成 PGTM 的必要稳定化组件。",
            "- 局限：这里只是 3 个 qualitative examples，不能替代统计结论；它的作用是解释机制和失败模式，而不是证明性能显著性。",
        ]
    )
    return "\n".join(lines) + "\n"


def make_figure(cases: list[dict], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(cases), 1, figsize=(9.5, 6.8), constrained_layout=True)
    if len(cases) == 1:
        axes = [axes]
    colors = {"numeric": "#2f7d6d", "math_symbol": "#6377b8", "connector": "#b57a30", "word": "#6f6f6f", "other": "#9b5869"}
    for ax, case in zip(axes, cases):
        toks = case["top_original"][:8]
        labels = [tok["token"].replace("\\n", "NL")[:14] for tok in toks]
        vals = [tok["weight"] for tok in toks]
        c = [colors.get(tok["type"], "#888888") for tok in toks]
        ax.bar(range(len(vals)), vals, color=c, edgecolor="#222222", linewidth=0.4)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(f"Case {case['id']}\nweight")
        ax.set_xticks(range(len(vals)), labels, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("PGTM qualitative cases: top original-gap token weight proxies", fontsize=12)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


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


def patch_latex(tex_path: Path, cases: list[dict]) -> None:
    text = tex_path.read_text(encoding="utf-8")
    rows = []
    for case in cases:
        status = case["status"]
        top = ", ".join(tok["token"] for tok in case["top_original"][:4])
        rows.append(
            f"{case['id']} & {latex_escape(case['source'])} & {latex_escape(case['ground_truth'])} & "
            f"{'Yes' if status['has_marker'] else 'No'} & {'Yes' if status['has_code'] else 'No'} & "
            f"{status['word_count']} & {latex_escape(top)} \\\\"
        )
    section = r"""\subsection{Qualitative case studies}

为把 token-level privileged gap 与具体输出行为对齐，本文补充了三个 H1 诊断样例。图 \ref{fig:case-study-weights} 展示每个样例中 original-gap 最高的 token 及其 floor10-style 归一化权重代理；表 \ref{tab:case-studies} 汇总题源、答案标记和失败模式。三个样例共同说明：PGTM 高权重 token 可以落在计算动作、变量/数字和结构转换处，但也会包含题面词、Markdown 标题或 reference-only 敏感 token。因此，PGTM gap 更适合写成 privileged-dependency selector，而不是天然精确的 reasoning-token 标注器。

\begin{figure}[htbp]
\centering
\includegraphics[width=0.92\linewidth]{pgtm_case_study_token_weights.png}
\caption{三个 PGTM qualitative case 的 top original-gap token 权重代理。权重由样例内 privileged gap 归一化到 floor10 区间，用于展示相对关注位置；该图不代表重新训练得到的逐 token 梯度。}
\label{fig:case-study-weights}
\end{figure}

\begin{table}[htbp]
\centering
\caption{PGTM qualitative case studies 的 marker 与解析状态}
\label{tab:case-studies}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrl}
\toprule
Case & Source & GT & Marker & Code Block & Words & Top high-gap tokens \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
}
\end{table}

这组三个样例都没有生成 \texttt{\textbackslash boxed\{\}} 或 \texttt{\#\#\#\#} 标记，说明即使模型在自然语言中接近正确推理，严格数学评测仍可能因为 missing marker 而记为空或不可解析。该现象与主实验的 empty/missing marker 统计一致，支持本文将 dense anchor、schedule 和 format guardrail 作为 PGTM 稳定化组件，而不是只报告 accuracy。

"""
    if "\\subsection{Qualitative case studies}" not in text:
        text = text.replace("\\subsection{Token taxonomy 机制诊断}", section + "\\subsection{Token taxonomy 机制诊断}", 1)
    text = text.replace(
        "\\item \\textbf{机制解释仍偏粗。} taxonomy 表明 high-gap token 不主要是 artifact，但也不是精确 reasoning token。后续应补 2--3 个 qualitative case study，把 token weight、输出文本和答案解析失败原因对齐展示。",
        "\\item \\textbf{机制解释已有个案支撑但仍偏粗。} 新增 3 个 qualitative case study 已把 token weight、输出文本和解析失败原因对齐；它们支持 privileged-dependency selector 的解释，但也显示 high-gap 并不等于精确 reasoning-token 标注。",
    )
    text = text.replace(
        "若计算资源有限，最高优先级补实验建议如下。第一，补 2--3 个 case study，把 token weight、输出文本和解析失败原因对齐；第二，完成缺失的 300-step 小网格，判断 linear decay 是否确实优于 cosine/early-then-off；第三，围绕 code-block leakage 做一个轻量 decoding-time guardrail 或 taxonomy-conditioned token downweighting；第四，若后续仍考虑长程训练，应先解决 empty/missing marker，再做多 seed 1030-step，而不是直接扩大当前 schedule。",
        "若计算资源有限，后续优先级建议如下。第一，对 600-step schedule 的 +2.42pp 中程收益补 bootstrap 统计边界；第二，完成缺失的 300-step 小网格，判断 linear decay 是否确实优于 cosine/early-then-off；第三，若后续仍考虑长程训练，应先解决 empty/missing marker，再做多 seed 1030-step，而不是直接扩大当前 schedule。",
    )
    tex_path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=Path, default=Path("."))
    parser.add_argument("--data_path", type=Path, default=Path("data/numina_hint/selfdistill_hint_prompts_train.jsonl"))
    parser.add_argument("--gap_path", type=Path, default=Path("data/diagnostics/pgtm_gap_h1_64.jsonl"))
    parser.add_argument("--case_ids", default=",".join(str(i) for i in CASE_IDS))
    parser.add_argument("--write_docs", action="store_true")
    args = parser.parse_args()

    project = args.project_dir
    data_path = project / args.data_path
    gap_path = project / args.gap_path
    case_ids = [int(x.strip()) for x in args.case_ids.split(",") if x.strip()]
    cases = build_cases(project, data_path, gap_path, case_ids)
    md = render_md(cases, args.data_path, args.gap_path)
    out_md = project / "to_human" / "pgtm_case_studies.md"
    out_md.write_text(md, encoding="utf-8")
    make_figure(cases, project / "to_human" / "figures" / "pgtm_case_study_token_weights.png")

    if args.write_docs:
        for name in DOCS:
            replace_section(project / "to_human" / name, "PGTM_CASE_STUDIES", md)
        patch_latex(project / "to_human" / "硕士论文_PGTM创新点_整合版.tex", cases)
    print(f"Wrote case studies to {out_md}")


if __name__ == "__main__":
    main()
