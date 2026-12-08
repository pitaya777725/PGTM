#!/usr/bin/env python3
"""Bootstrap the 600-step floor10->JSD decay schedule signal."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SEEDS = [43, 44, 45]
BENCHMARKS = ["gsm8k", "math", "minerva_math", "gaokao2023en", "college_math", "olympiadbench"]
METHODS = {
    "dense": "baseline_jsd_seed{seed}_matched600",
    "schedule": "pgtm_floor10_to_jsd_decay_seed{seed}_matched600",
}
DOCS = ["实验进度活文档.md", "详细实验数据.md", "硕士论文创新点.md", "硕士论文_PGTM创新点_初稿.md"]


def load_metric(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "acc": float(data.get("acc", data.get("mean_acc", 0.0))),
        "empty": int(data.get("empty_samples", data.get("empty_answers", 0))),
        "timeout": int(data.get("timeout_samples", data.get("timeout_count", 0))),
        "samples": int(data.get("num_samples", data.get("total_samples", 0))),
    }


def collect(eval_root: Path) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        for method, pattern in METHODS.items():
            run = pattern.format(seed=seed)
            run_dir = eval_root / run
            for benchmark in BENCHMARKS:
                path = run_dir / f"{benchmark}_metrics.json"
                if not path.exists():
                    raise FileNotFoundError(path)
                metric = load_metric(path)
                rows.append({"seed": seed, "method": method, "run": run, "benchmark": benchmark, **metric})
    return pd.DataFrame(rows)


def observed_summary(df: pd.DataFrame) -> dict:
    seed_rows = []
    for seed, sub in df.groupby("seed"):
        dense = sub[sub.method.eq("dense")].set_index("benchmark")
        sched = sub[sub.method.eq("schedule")].set_index("benchmark")
        seed_rows.append(
            {
                "seed": int(seed),
                "dense_mean": float(dense["acc"].mean()),
                "schedule_mean": float(sched["acc"].mean()),
                "acc_delta": float((sched["acc"] - dense["acc"]).mean()),
                "dense_empty": int(dense["empty"].sum()),
                "schedule_empty": int(sched["empty"].sum()),
                "empty_delta": int(sched["empty"].sum() - dense["empty"].sum()),
                "dense_empty_rate": 100.0 * float(dense["empty"].sum()) / float(dense["samples"].sum()),
                "schedule_empty_rate": 100.0 * float(sched["empty"].sum()) / float(sched["samples"].sum()),
            }
        )
    seed_df = pd.DataFrame(seed_rows)
    return {
        "seed_rows": seed_rows,
        "dense_mean": float(seed_df["dense_mean"].mean()),
        "schedule_mean": float(seed_df["schedule_mean"].mean()),
        "acc_delta": float(seed_df["acc_delta"].mean()),
        "dense_empty": float(seed_df["dense_empty"].mean()),
        "schedule_empty": float(seed_df["schedule_empty"].mean()),
        "empty_delta": float(seed_df["empty_delta"].mean()),
        "dense_empty_rate": float(seed_df["dense_empty_rate"].mean()),
        "schedule_empty_rate": float(seed_df["schedule_empty_rate"].mean()),
        "empty_rate_delta": float((seed_df["schedule_empty_rate"] - seed_df["dense_empty_rate"]).mean()),
        "acc_delta_sd": float(seed_df["acc_delta"].std(ddof=1)),
        "empty_delta_sd": float(seed_df["empty_delta"].std(ddof=1)),
    }


def bootstrap(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    table = df.set_index(["seed", "method", "benchmark"]).sort_index()

    acc_delta = np.zeros((len(SEEDS), len(BENCHMARKS)), dtype=float)
    dense_empty = np.zeros_like(acc_delta)
    sched_empty = np.zeros_like(acc_delta)
    dense_n = np.zeros_like(acc_delta)
    sched_n = np.zeros_like(acc_delta)
    for i, s in enumerate(SEEDS):
        for j, b in enumerate(BENCHMARKS):
            d = table.loc[(s, "dense", b)]
            p = table.loc[(s, "schedule", b)]
            acc_delta[i, j] = float(p["acc"]) - float(d["acc"])
            dense_empty[i, j] = float(d["empty"])
            sched_empty[i, j] = float(p["empty"])
            dense_n[i, j] = float(d["samples"])
            sched_n[i, j] = float(p["samples"])

    seed_ix = rng.integers(0, len(SEEDS), size=(n_boot, len(SEEDS)))
    bench_ix = rng.integers(0, len(BENCHMARKS), size=(n_boot, len(BENCHMARKS)))
    picked_acc = acc_delta[seed_ix[:, :, None], bench_ix[:, None, :]]
    picked_dense_empty = dense_empty[seed_ix[:, :, None], bench_ix[:, None, :]]
    picked_sched_empty = sched_empty[seed_ix[:, :, None], bench_ix[:, None, :]]
    picked_dense_n = dense_n[seed_ix[:, :, None], bench_ix[:, None, :]]
    picked_sched_n = sched_n[seed_ix[:, :, None], bench_ix[:, None, :]]

    dense_rate = 100.0 * picked_dense_empty.sum(axis=(1, 2)) / picked_dense_n.sum(axis=(1, 2))
    sched_rate = 100.0 * picked_sched_empty.sum(axis=(1, 2)) / picked_sched_n.sum(axis=(1, 2))
    return pd.DataFrame(
        {
            "acc_delta": picked_acc.mean(axis=(1, 2)),
            "empty_rate_delta": sched_rate - dense_rate,
            "empty_count_delta": picked_sched_empty.sum(axis=(1, 2)) - picked_dense_empty.sum(axis=(1, 2)),
        }
    )


def ci(series: pd.Series) -> tuple[float, float]:
    lo, hi = series.quantile([0.025, 0.975]).tolist()
    return float(lo), float(hi)


def write_figure(samples: pd.DataFrame, obs: dict, prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    colors = {"acc": "#0072B2", "empty": "#D55E00"}
    axes[0].hist(samples["acc_delta"], bins=50, density=True, color=colors["acc"], alpha=0.78)
    axes[0].axvline(0, color="black", linestyle="--", linewidth=0.9)
    axes[0].axvline(obs["acc_delta"], color="#E69F00", linewidth=1.5)
    axes[0].set_title("(A) Macro accuracy delta", loc="left", fontweight="bold")
    axes[0].set_xlabel("schedule - dense JSD (pp)")
    axes[0].set_ylabel("Bootstrap density")
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].hist(samples["empty_rate_delta"], bins=50, density=True, color=colors["empty"], alpha=0.78)
    axes[1].axvline(0, color="black", linestyle="--", linewidth=0.9)
    axes[1].axvline(obs["empty_rate_delta"], color="#E69F00", linewidth=1.5)
    axes[1].set_title("(B) Empty-rate delta", loc="left", fontweight="bold")
    axes[1].set_xlabel("schedule - dense JSD (pp)")
    axes[1].set_ylabel("Bootstrap density")
    axes[1].spines[["top", "right"]].set_visible(False)
    for suffix in [".pdf", ".svg", ".png"]:
        fig.savefig(prefix.with_suffix(suffix), dpi=300 if suffix == ".png" else None, bbox_inches="tight")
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


def render_md(df: pd.DataFrame, samples: pd.DataFrame, obs: dict, args: argparse.Namespace) -> str:
    acc_ci = ci(samples["acc_delta"])
    empty_ci = ci(samples["empty_rate_delta"])
    prob_acc = float((samples["acc_delta"] > 0).mean())
    prob_empty = float((samples["empty_rate_delta"] < 0).mean())
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "## 2026-08-27 schedule @600 bootstrap 统计边界",
        "",
        f"- updated: {now}",
        f"- eval root: `{args.eval_root}`",
        "- comparison: `floor10->JSD linear_decay matched600` vs same-seed `dense JSD matched600`",
        "- unit: paired seed x benchmark aggregate metrics; no reliable per-sample correctness labels were available in `final_results`, so this is a conservative benchmark/seed bootstrap rather than paired per-sample bootstrap.",
        f"- bootstrap iterations: {args.n_boot}",
        f"- figure: `to_human/figures/pgtm_schedule_600_bootstrap.pdf`",
        "",
        "### Seed-level raw numbers",
        "",
        "| Seed | Dense mean | Schedule mean | Acc delta | Dense empty | Schedule empty | Empty delta |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in obs["seed_rows"]:
        lines.append(
            f"| {row['seed']} | {row['dense_mean']:.2f} | {row['schedule_mean']:.2f} | "
            f"{row['acc_delta']:+.2f} | {row['dense_empty']} | {row['schedule_empty']} | {row['empty_delta']:+d} |"
        )
    lines.extend(
        [
            f"| **Mean** | **{obs['dense_mean']:.2f}** | **{obs['schedule_mean']:.2f}** | **{obs['acc_delta']:+.2f}** | **{obs['dense_empty']:.1f}** | **{obs['schedule_empty']:.1f}** | **{obs['empty_delta']:+.1f}** |",
            "",
            "### Bootstrap summary",
            "",
            "| Metric | Observed | 95% bootstrap interval | Direction probability |",
            "|---|---:|---:|---:|",
            f"| Macro accuracy delta | {obs['acc_delta']:+.2f} pp | [{acc_ci[0]:+.2f}, {acc_ci[1]:+.2f}] pp | P(delta>0)={prob_acc:.1%} |",
            f"| Empty-rate delta | {obs['empty_rate_delta']:+.2f} pp | [{empty_ci[0]:+.2f}, {empty_ci[1]:+.2f}] pp | P(delta<0)={prob_empty:.1%} |",
            "",
            "### 写作结论",
            "",
            "- 观察值仍是 schedule @600 相对 dense JSD 的 +2.42pp mean accuracy、-5.51pp empty rate。",
            f"- 但 conservative seed/benchmark bootstrap 的 accuracy 区间为 [{acc_ci[0]:+.2f}, {acc_ci[1]:+.2f}] pp，跨过 0；不能写成统计显著优势。",
            f"- empty-rate 改善方向更稳定，bootstrap 区间为 [{empty_ci[0]:+.2f}, {empty_ci[1]:+.2f}] pp，但 seed45 反向，仍应写成中程稳定化正信号而非定论。",
            "- 允许论文表述：schedule 在三 seed 中给出方向性更好的中程候选证据，尤其改善 empty/unparseable；禁止表述：schedule 已显著优于 dense JSD 或已经解决长程训练。",
        ],
    )
    return "\n".join(lines) + "\n"


def latex_section(obs: dict, samples: pd.DataFrame) -> str:
    acc_ci = ci(samples["acc_delta"])
    empty_ci = ci(samples["empty_rate_delta"])
    prob_acc = float((samples["acc_delta"] > 0).mean())
    prob_empty = float((samples["empty_rate_delta"] < 0).mean())
    return rf"""\subsection{{600-step schedule bootstrap 统计边界}}

由于 \texttt{{final\_results}} 中没有可靠的逐样本 correctness 字段，本文未做 per-sample paired bootstrap，而采用 seed\(\times\)benchmark 聚合指标上的 conservative bootstrap：每次同时重采样 3 个 seed 和 6 个 benchmark，并保持同 seed、同 benchmark 的 schedule--dense 配对差值。结果见图 \ref{{fig:schedule-600-bootstrap}}。观察值为 mean accuracy \(+{obs['acc_delta']:.2f}\) pp、empty rate \({obs['empty_rate_delta']:.2f}\) pp；bootstrap 95\% 区间分别为 \([{acc_ci[0]:+.2f},{acc_ci[1]:+.2f}]\) pp 和 \([{empty_ci[0]:+.2f},{empty_ci[1]:+.2f}]\) pp。该结果支持“中程方向性正信号”，但 accuracy 区间跨过 0，不能写成统计显著优势。

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\linewidth]{{pgtm_schedule_600_bootstrap.pdf}}
\caption{{600-step schedule 相对 dense JSD 的 conservative bootstrap 统计边界。黄色竖线为观察值，黑色虚线为 0。Accuracy 的 95\% 区间跨过 0，因此正文只表述方向性正信号；empty-rate 改善方向较稳定，但仍受 seed45 反向结果限制。}}
\label{{fig:schedule-600-bootstrap}}
\end{{figure}}

\begin{{table}}[htbp]
\centering
\caption{{600-step schedule bootstrap 统计摘要}}
\label{{tab:schedule-600-bootstrap}}
\begin{{tabular}}{{lrrr}}
\toprule
Metric & Observed & 95\% interval & Direction probability \\
\midrule
Accuracy delta & {obs['acc_delta']:+.2f} pp & [{acc_ci[0]:+.2f}, {acc_ci[1]:+.2f}] pp & {prob_acc * 100.0:.1f}\% \\
Empty-rate delta & {obs['empty_rate_delta']:+.2f} pp & [{empty_ci[0]:+.2f}, {empty_ci[1]:+.2f}] pp & {prob_empty * 100.0:.1f}\% \\
\bottomrule
\end{{tabular}}
\end{{table}}

"""


def patch_latex(tex_path: Path, obs: dict, samples: pd.DataFrame) -> None:
    text = tex_path.read_text(encoding="utf-8")
    section = latex_section(obs, samples)
    if "\\subsection{600-step schedule bootstrap 统计边界}" not in text:
        text = text.replace("\\subsection{1030-step schedule 长程边界验证}", section + "\\subsection{1030-step schedule 长程边界验证}", 1)
    text = text.replace(
        "\\item \\textbf{统计强度有限。} 多 seed 实验通常只有 3 个 seed，且当前主要报告 benchmark-level aggregate。正式论文中应避免写“显著优于”，除非补齐 per-sample 或 paired bootstrap 统计。",
        "\\item \\textbf{统计强度有限。} 600-step schedule 已补 conservative seed/benchmark bootstrap，结果支持方向性正信号但 accuracy 区间跨过 0；正式论文中应避免写“显著优于”。",
    )
    text = text.replace(
        "若计算资源有限，后续优先级建议如下。第一，对 600-step schedule 的 +2.42pp 中程收益补 bootstrap 统计边界；第二，完成缺失的 300-step 小网格，判断 linear decay 是否确实优于 cosine/early-then-off；第三，若后续仍考虑长程训练，应先解决 empty/missing marker，再做多 seed 1030-step，而不是直接扩大当前 schedule。",
        "若计算资源有限，后续优先级建议如下。第一，完成缺失的 300-step 小网格，判断 linear decay 是否确实优于 cosine/early-then-off；第二，若后续仍考虑长程训练，应先解决 empty/missing marker，再做多 seed 1030-step，而不是直接扩大当前 schedule。",
    )
    tex_path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=Path, default=Path("."))
    parser.add_argument("--eval_root", type=Path, default=Path("data/remote_eval_results"))
    parser.add_argument("--n_boot", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument("--write_docs", action="store_true")
    args = parser.parse_args()

    project = args.project_dir
    eval_root = project / args.eval_root
    df = collect(eval_root)
    samples = bootstrap(df, args.n_boot, args.seed)
    obs = observed_summary(df)

    out_csv = project / "data" / "diagnostics" / "pgtm_schedule_600_bootstrap_samples.csv"
    out_json = project / "data" / "diagnostics" / "pgtm_schedule_600_bootstrap_summary.json"
    out_md = project / "to_human" / "pgtm_schedule_600_bootstrap_report.md"
    fig_prefix = project / "to_human" / "figures" / "pgtm_schedule_600_bootstrap"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(out_csv, index=False)
    out_json.write_text(
        json.dumps(
            {
                "observed": obs,
                "acc_delta_ci95": ci(samples["acc_delta"]),
                "empty_rate_delta_ci95": ci(samples["empty_rate_delta"]),
                "prob_acc_delta_positive": float((samples["acc_delta"] > 0).mean()),
                "prob_empty_rate_delta_negative": float((samples["empty_rate_delta"] < 0).mean()),
                "n_boot": args.n_boot,
                "seed": args.seed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_figure(samples, obs, fig_prefix)
    md = render_md(df, samples, obs, args)
    out_md.write_text(md, encoding="utf-8")
    if args.write_docs:
        for name in DOCS:
            replace_section(project / "to_human" / name, "PGTM_SCHEDULE_600_BOOTSTRAP", md)
        patch_latex(project / "to_human" / "硕士论文_PGTM创新点_整合版.tex", obs, samples)
    print(f"Wrote schedule bootstrap report to {out_md}")


if __name__ == "__main__":
    main()
