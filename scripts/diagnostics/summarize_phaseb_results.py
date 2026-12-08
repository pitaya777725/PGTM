"""Summarize Phase B 200-step ablation results.

The training/eval stack may write different file layouts depending on the
math_eval version. This script intentionally uses tolerant parsing:

- scans eval result files under eval_results/<run_name>/
- scans logs/eval_<run_name>.log and logs/<run_name>.log when present
- extracts benchmark accuracies/pass@1-like percentages when recognizable
- extracts empty-response counts when recognizable
- writes a Markdown promotion report with missing fields marked as NA

Example:
  python scripts/diagnostics/summarize_phaseb_results.py \
    --project_dir /home/gwj_sdc/zyh/z_guided \
    --output_md to_human/phaseb_core_ablation_summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_RUNS = [
    "ablation_baseline_jsd",
    "ablation_pgtm_weighted",
    "ablation_pgtm_combined",
    "ablation_antisigned",
]

BENCHMARKS = [
    "gsm8k",
    "math",
    "minerva_math",
    "gaokao2023en",
    "college_math",
    "olympiadbench",
]

ACC_KEYS = {
    "acc",
    "accuracy",
    "pass@1",
    "pass1",
    "score",
    "exact_match",
    "correct",
}


def flatten_json(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for key, val in obj.items():
            p = f"{prefix}.{key}" if prefix else str(key)
            out.update(flatten_json(val, p))
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            p = f"{prefix}.{idx}" if prefix else str(idx)
            out.update(flatten_json(val, p))
    else:
        out[prefix] = obj
    return out


def normalize_metric_value(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        if isinstance(value, str):
            m = re.search(r"(-?\d+(?:\.\d+)?)\s*%?", value)
            if m:
                val = float(m.group(1))
            else:
                return None
        else:
            return None
    if 0 <= val <= 1:
        return val * 100.0
    return val


def maybe_benchmark(text: str) -> str | None:
    lower = text.lower()
    for bench in BENCHMARKS:
        if bench in lower:
            return bench
    if "minerva" in lower:
        return "minerva_math"
    if "gaokao" in lower:
        return "gaokao2023en"
    if "college" in lower:
        return "college_math"
    if "olympiad" in lower:
        return "olympiadbench"
    return None


def parse_json_file(path: Path) -> tuple[dict[str, float], dict[str, int]]:
    metrics: dict[str, float] = {}
    empties: dict[str, int] = {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return metrics, empties
    flat = flatten_json(obj)
    for key, val in flat.items():
        bench = maybe_benchmark(key)
        if bench is None:
            continue
        key_lower = key.lower()
        if "empty" in key_lower:
            try:
                empties[bench] = int(float(val))
            except (TypeError, ValueError):
                pass
            continue
        if any(acc_key in key_lower for acc_key in ACC_KEYS):
            parsed = normalize_metric_value(val)
            if parsed is not None:
                metrics[bench] = parsed
    return metrics, empties


def parse_jsonl_file(path: Path) -> tuple[dict[str, float], dict[str, int]]:
    counts = defaultdict(int)
    correct = defaultdict(int)
    empties = defaultdict(int)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return {}, {}
    for line in lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        source = str(obj.get("data_name") or obj.get("dataset") or obj.get("source") or path.parent.name)
        bench = maybe_benchmark(source) or maybe_benchmark(path.name)
        if bench is None:
            continue
        counts[bench] += 1
        answer = str(obj.get("prediction") or obj.get("response") or obj.get("completion") or "")
        if not answer.strip():
            empties[bench] += 1
        val = obj.get("correct", obj.get("is_correct", obj.get("score", None)))
        if isinstance(val, bool):
            correct[bench] += int(val)
        else:
            try:
                correct[bench] += int(float(val) > 0)
            except (TypeError, ValueError):
                pass
    metrics = {
        bench: 100.0 * correct[bench] / counts[bench]
        for bench in counts
        if counts[bench] > 0 and correct[bench] > 0
    }
    return metrics, dict(empties)


def parse_csv_file(path: Path) -> tuple[dict[str, float], dict[str, int]]:
    metrics: dict[str, float] = {}
    empties: dict[str, int] = {}
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return metrics, empties
    for row in rows:
        bench = maybe_benchmark(" ".join(str(v) for v in row.values())) or maybe_benchmark(path.name)
        if bench is None:
            continue
        for key, val in row.items():
            key_lower = key.lower()
            if "empty" in key_lower:
                try:
                    empties[bench] = int(float(val))
                except (TypeError, ValueError):
                    pass
            elif any(acc_key in key_lower for acc_key in ACC_KEYS):
                parsed = normalize_metric_value(val)
                if parsed is not None:
                    metrics[bench] = parsed
    return metrics, empties


def parse_text_file(path: Path) -> tuple[dict[str, float], dict[str, int]]:
    metrics: dict[str, float] = {}
    empties: dict[str, int] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return metrics, empties
    for line in text.splitlines():
        bench = maybe_benchmark(line)
        if bench is None:
            continue
        m_empty = re.search(r"empty[^0-9]*(\d+)", line, flags=re.IGNORECASE)
        if m_empty:
            empties[bench] = int(m_empty.group(1))
        m_acc = re.search(
            r"(?:acc(?:uracy)?|pass@?1|score|exact_match)[^0-9-]*(-?\d+(?:\.\d+)?)\s*%?",
            line,
            flags=re.IGNORECASE,
        )
        if m_acc:
            val = normalize_metric_value(m_acc.group(1))
            if val is not None:
                metrics[bench] = val
    return metrics, empties


def merge(dst: dict[str, float | int], src: dict[str, float | int]) -> None:
    for key, value in src.items():
        dst[key] = value


def collect_run(project_dir: Path, run: str) -> dict[str, Any]:
    eval_dir = project_dir / "eval_results" / run
    logs_dir = project_dir / "logs"
    metrics: dict[str, float] = {}
    empties: dict[str, int] = {}
    files_seen = []

    candidates = []
    if eval_dir.exists():
        candidates.extend(p for p in eval_dir.rglob("*") if p.is_file())
    for log_name in (f"eval_{run}.log", f"{run}.log"):
        p = logs_dir / log_name
        if p.exists():
            candidates.append(p)

    for path in candidates:
        files_seen.append(str(path))
        suffix = path.suffix.lower()
        if suffix == ".json":
            m, e = parse_json_file(path)
        elif suffix == ".jsonl":
            m, e = parse_jsonl_file(path)
        elif suffix == ".csv":
            m, e = parse_csv_file(path)
        elif suffix in {".txt", ".log", ".md"}:
            m, e = parse_text_file(path)
        else:
            m, e = parse_text_file(path)
        merge(metrics, m)
        merge(empties, e)

    return {
        "run": run,
        "metrics": metrics,
        "empties": empties,
        "files_seen": files_seen,
    }


def avg(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def fmt(value: float | int | None) -> str:
    if value is None:
        return "NA"
    if isinstance(value, int):
        return str(value)
    return f"{value:.1f}"


def verdict(rows: dict[str, dict[str, Any]], baseline: str, min_delta: float) -> tuple[str, list[str]]:
    reasons = []
    if baseline not in rows:
        return "NO_BASELINE", [f"baseline run `{baseline}` not found"]
    base_avg = avg([rows[baseline]["metrics"].get(b) for b in BENCHMARKS])
    if base_avg is None:
        return "INSUFFICIENT_METRICS", [f"baseline `{baseline}` has no parsed benchmark metrics"]

    best_run = None
    best_avg = base_avg
    for run, row in rows.items():
        if run == baseline:
            continue
        cur_avg = avg([row["metrics"].get(b) for b in BENCHMARKS])
        if cur_avg is not None and cur_avg > best_avg:
            best_avg = cur_avg
            best_run = run
    if best_run is None:
        return "DO_NOT_PROMOTE", [f"no ablation beats baseline average {base_avg:.1f}"]
    delta = best_avg - base_avg
    reasons.append(f"best run `{best_run}` average {best_avg:.1f} vs baseline {base_avg:.1f}, delta {delta:+.1f}")
    if delta >= min_delta:
        return f"PROMOTE_{best_run}", reasons
    return "WEAK_SIGNAL_DO_NOT_PROMOTE", reasons


def run(args) -> None:
    project_dir = Path(args.project_dir)
    runs = args.runs.split(",") if args.runs else DEFAULT_RUNS
    rows = {run_name: collect_run(project_dir, run_name) for run_name in runs}
    decision, reasons = verdict(rows, args.baseline_run, args.min_avg_delta)

    lines = [
        "# Phase B Core Ablation Summary",
        "",
        f"- project_dir: `{project_dir}`",
        f"- runs: {', '.join(runs)}",
        f"- verdict: **{decision}**",
        "",
        "## Decision Reasons",
        "",
    ]
    lines.extend(f"- {reason}" for reason in reasons)
    lines.extend([
        "",
        "## Benchmark Metrics",
        "",
        "| run | avg | " + " | ".join(BENCHMARKS) + " | files |",
        "|---|---:|" + "|".join(["---:"] * len(BENCHMARKS)) + "|---:|",
    ])
    for run_name, row in rows.items():
        metrics = row["metrics"]
        bench_vals = [metrics.get(b) for b in BENCHMARKS]
        lines.append(
            f"| {run_name} | {fmt(avg(bench_vals))} | "
            + " | ".join(fmt(v) for v in bench_vals)
            + f" | {len(row['files_seen'])} |"
        )

    lines.extend([
        "",
        "## Empty Counts",
        "",
        "| run | " + " | ".join(BENCHMARKS) + " |",
        "|---|" + "|".join(["---:"] * len(BENCHMARKS)) + "|",
    ])
    for run_name, row in rows.items():
        empties = row["empties"]
        lines.append(
            f"| {run_name} | " + " | ".join(fmt(empties.get(b)) for b in BENCHMARKS) + " |"
        )

    lines.extend([
        "",
        "## Files Parsed",
        "",
    ])
    for run_name, row in rows.items():
        lines.append(f"### {run_name}")
        lines.append("")
        if row["files_seen"]:
            lines.extend(f"- `{p}`" for p in row["files_seen"][:20])
        else:
            lines.append("- No files found.")
        lines.append("")

    lines.extend([
        "## Next Step",
        "",
    ])
    if decision.startswith("PROMOTE_"):
        promoted = decision.removeprefix("PROMOTE_")
        lines.append(
            f"Promote `{promoted}` only after checking H1/H2 reports and empty/artifact behavior. Prepare a 1030-step compute-aligned run."
        )
    else:
        lines.append(
            "Do not promote yet. Inspect missing metrics, run evals if absent, or revisit H1/H2 diagnostics."
        )

    out = Path(args.output_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote Phase B summary to {out}")
    print(f"Verdict: {decision}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project_dir", default=".")
    p.add_argument("--runs", default=",".join(DEFAULT_RUNS))
    p.add_argument("--baseline_run", default="ablation_baseline_jsd")
    p.add_argument("--min_avg_delta", type=float, default=0.5)
    p.add_argument("--output_md", default="to_human/phaseb_core_ablation_summary.md")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
