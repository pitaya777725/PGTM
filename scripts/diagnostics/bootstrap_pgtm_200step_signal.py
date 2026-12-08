"""Bootstrap the 200-step PGTM weighted short-horizon signal.

This is a low-cost diagnostic over aggregate benchmark results. It cannot
replace true multi-seed training, but it tests whether the PGTM weighted gain
is robust to benchmark composition and aggregate accuracy noise.

Outputs:
  - data/diagnostics/pgtm_200step_bootstrap_samples.csv
  - data/diagnostics/pgtm_200step_bootstrap_summary.json
  - to_human/pgtm_200step_bootstrap_report.md
  - to_human/figures/pgtm_200step_bootstrap.{pdf,svg,png}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


TOTAL_EVAL_SAMPLES = 10469


def ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    lo, hi = np.quantile(values, [alpha / 2, 1.0 - alpha / 2])
    return float(lo), float(hi)


def read_metrics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"method", "benchmark", "n_samples", "accuracy", "empty_total"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    return df


def pivot_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot(index="benchmark", columns="method", values="accuracy")


def benchmark_bootstrap(
    acc: pd.DataFrame,
    method: str,
    baseline: str,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    benchmarks = acc.index.to_numpy()
    deltas = (acc[method] - acc[baseline]).to_numpy(dtype=float)
    draws = rng.integers(0, len(benchmarks), size=(n_boot, len(benchmarks)))
    return deltas[draws].mean(axis=1)


def aggregate_binomial_bootstrap(
    df: pd.DataFrame,
    method: str,
    baseline: str,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    method_rows = df[df["method"].eq(method)].sort_values("benchmark")
    base_rows = df[df["method"].eq(baseline)].sort_values("benchmark")
    if list(method_rows["benchmark"]) != list(base_rows["benchmark"]):
        raise ValueError("Method and baseline benchmark rows do not align")

    n = method_rows["n_samples"].to_numpy(dtype=int)
    p_method = method_rows["accuracy"].to_numpy(dtype=float) / 100.0
    p_base = base_rows["accuracy"].to_numpy(dtype=float) / 100.0

    method_correct = rng.binomial(n=n, p=p_method, size=(n_boot, len(n)))
    base_correct = rng.binomial(n=n, p=p_base, size=(n_boot, len(n)))

    method_acc = method_correct / n[None, :] * 100.0
    base_acc = base_correct / n[None, :] * 100.0
    return (method_acc - base_acc).mean(axis=1)


def empty_binomial_bootstrap(
    df: pd.DataFrame,
    method: str,
    baseline: str,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    empty_by_method = df.groupby("method")["empty_total"].first()
    p_method = float(empty_by_method[method]) / TOTAL_EVAL_SAMPLES
    p_base = float(empty_by_method[baseline]) / TOTAL_EVAL_SAMPLES
    method_empty = rng.binomial(TOTAL_EVAL_SAMPLES, p_method, size=n_boot)
    base_empty = rng.binomial(TOTAL_EVAL_SAMPLES, p_base, size=n_boot)
    return method_empty - base_empty


def summarize_samples(samples: np.ndarray, greater_than_zero: bool = True) -> dict:
    lo, hi = ci(samples)
    prob = float((samples > 0).mean()) if greater_than_zero else float((samples < 0).mean())
    return {
        "mean": float(samples.mean()),
        "median": float(np.median(samples)),
        "ci95_low": lo,
        "ci95_high": hi,
        "prob_positive" if greater_than_zero else "prob_negative": prob,
    }


def write_plot(samples_df: pd.DataFrame, output_prefix: Path) -> None:
    sns.set_theme(style="white", context="paper", font_scale=1.0)
    palette = sns.color_palette("colorblind", n_colors=3)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)

    acc_df = samples_df[samples_df["metric"].isin(["benchmark_macro_delta", "aggregate_binomial_delta"])]
    for i, (metric, sub) in enumerate(acc_df.groupby("metric")):
        sns.kdeplot(
            data=sub,
            x="value",
            ax=axes[0],
            color=palette[i],
            linewidth=1.8,
            label="benchmark bootstrap" if metric == "benchmark_macro_delta" else "aggregate-binomial",
        )
    axes[0].axvline(0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_title("(A) Accuracy delta", loc="left", fontweight="bold")
    axes[0].set_xlabel("PGTM weighted - Baseline JSD (pp)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    empty = samples_df[samples_df["metric"].eq("empty_delta")]["value"]
    sns.kdeplot(x=empty, ax=axes[1], color=palette[2], linewidth=1.8)
    axes[1].axvline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_title("(B) Empty-response delta", loc="left", fontweight="bold")
    axes[1].set_xlabel("PGTM weighted - Baseline JSD (count)")
    axes[1].set_ylabel("Density")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".pdf", ".svg", ".png"]:
        dpi = 300 if suffix == ".png" else None
        fig.savefig(output_prefix.with_suffix(suffix), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_report(path: Path, df: pd.DataFrame, summary: dict, fig_prefix: Path, args: argparse.Namespace) -> None:
    acc = pivot_accuracy(df)
    delta = acc[args.method] - acc[args.baseline]
    empty_by_method = df.groupby("method")["empty_total"].first()
    empty_delta = int(empty_by_method[args.method] - empty_by_method[args.baseline])

    lines = [
        "# PGTM 200-step Short-Signal Bootstrap",
        "",
        "本文档用于低成本检查 `PGTM weighted @200` 相对 `Baseline JSD @200` 的短程正信号是否可能只是偶然。",
        "",
        "重要限制：当前本地没有 per-sample eval 明细，也没有多 seed checkpoint；因此这里使用六个 benchmark 聚合 accuracy 和 empty 总数做 bootstrap。它能作为稳定性诊断，但不能替代真正多 seed 训练。",
        "",
        f"- method: `{args.method}`",
        f"- baseline: `{args.baseline}`",
        f"- bootstrap iterations: {args.n_boot}",
        f"- random seed: {args.seed}",
        f"- figure: `{fig_prefix.with_suffix('.pdf')}` / `{fig_prefix.with_suffix('.svg')}` / `{fig_prefix.with_suffix('.png')}`",
        "",
        "## Observed Benchmark Deltas",
        "",
        "| Benchmark | Baseline JSD | PGTM weighted | Delta |",
        "|---|---:|---:|---:|",
    ]
    for benchmark, value in delta.items():
        lines.append(
            f"| {benchmark} | {acc.loc[benchmark, args.baseline]:.1f} | "
            f"{acc.loc[benchmark, args.method]:.1f} | {value:+.1f} |"
        )
    lines.extend(
        [
            f"| **Mean** | **{acc[args.baseline].mean():.2f}** | **{acc[args.method].mean():.2f}** | **{delta.mean():+.2f}** |",
            "",
            f"Observed empty delta: `{empty_delta:+d}` responses (`{args.method}` minus `{args.baseline}`).",
            "",
            "## Bootstrap Summary",
            "",
            "| Resample | Mean | Median | 95% CI | Probability favoring PGTM |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, item in summary.items():
        if key == "empty_delta":
            prob = item["prob_negative"]
            label = "empty lower than baseline"
        else:
            prob = item["prob_positive"]
            label = "accuracy delta > 0"
        lines.append(
            f"| `{key}` | {item['mean']:.3f} | {item['median']:.3f} | "
            f"[{item['ci95_low']:.3f}, {item['ci95_high']:.3f}] | "
            f"{prob:.1%} {label} |"
        )

    verdict = "supported as a weak short-horizon signal"
    if summary["benchmark_macro_delta"]["ci95_low"] <= 0:
        verdict = "directionally positive but benchmark-composition fragile"
    if summary["aggregate_binomial_delta"]["ci95_low"] <= 0:
        verdict = "inconclusive under aggregate accuracy noise"

    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"Bootstrap verdict: **{verdict}**.",
            "",
            "Interpretation:",
            "",
            "- Benchmark-level resampling tests whether the +1.65pp mean gain depends on the particular mix of six benchmarks.",
            "- Aggregate-binomial resampling treats each benchmark accuracy as a rounded binomial rate and tests sampling noise at the published sample counts.",
            "- True multi-seed training is still required before claiming the 200-step improvement is training-stable.",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics_csv", default="data/diagnostics/pgtm_200step_core_metrics.csv")
    p.add_argument("--method", default="PGTM weighted")
    p.add_argument("--baseline", default="Baseline JSD")
    p.add_argument("--n_boot", type=int, default=50000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples_csv", default="data/diagnostics/pgtm_200step_bootstrap_samples.csv")
    p.add_argument("--summary_json", default="data/diagnostics/pgtm_200step_bootstrap_summary.json")
    p.add_argument("--output_md", default="to_human/pgtm_200step_bootstrap_report.md")
    p.add_argument("--figure_prefix", default="to_human/figures/pgtm_200step_bootstrap")
    return p


def run(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    df = read_metrics(Path(args.metrics_csv))
    acc = pivot_accuracy(df)

    benchmark_samples = benchmark_bootstrap(acc, args.method, args.baseline, args.n_boot, rng)
    aggregate_samples = aggregate_binomial_bootstrap(df, args.method, args.baseline, args.n_boot, rng)
    empty_samples = empty_binomial_bootstrap(df, args.method, args.baseline, args.n_boot, rng)

    samples_df = pd.DataFrame(
        {
            "metric": (
                ["benchmark_macro_delta"] * args.n_boot
                + ["aggregate_binomial_delta"] * args.n_boot
                + ["empty_delta"] * args.n_boot
            ),
            "value": np.concatenate([benchmark_samples, aggregate_samples, empty_samples]),
        }
    )
    Path(args.samples_csv).parent.mkdir(parents=True, exist_ok=True)
    samples_df.to_csv(args.samples_csv, index=False)

    summary = {
        "benchmark_macro_delta": summarize_samples(benchmark_samples, greater_than_zero=True),
        "aggregate_binomial_delta": summarize_samples(aggregate_samples, greater_than_zero=True),
        "empty_delta": summarize_samples(empty_samples, greater_than_zero=False),
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig_prefix = Path(args.figure_prefix)
    write_plot(samples_df, fig_prefix)
    write_report(Path(args.output_md), df, summary, fig_prefix, args)

    print(f"Wrote samples: {args.samples_csv}")
    print(f"Wrote summary: {args.summary_json}")
    print(f"Wrote report: {args.output_md}")
    print(f"Wrote figures: {args.figure_prefix}.pdf/.svg/.png")


if __name__ == "__main__":
    run(build_argparser().parse_args())
