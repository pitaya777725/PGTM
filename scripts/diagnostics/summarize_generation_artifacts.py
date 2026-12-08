"""Summarize generation artifacts for PGTM runs.

This guardrail scans eval outputs for generated text fields and reports:

- empty responses
- missing boxed answers
- code-block frequency
- too-short outputs
- repeated-token artifacts
- average response length

It is deliberately tolerant of eval file layouts and can be run on a whole
project after Phase B or Phase C evals.

Example:
  python scripts/diagnostics/summarize_generation_artifacts.py \
    --project_dir /home/gwj_sdc/zyh/z_guided \
    --output_md to_human/generation_artifact_summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TEXT_KEYS = {
    "prediction",
    "pred",
    "response",
    "completion",
    "output",
    "generation",
    "generated_text",
    "model_output",
    "code",
}

DEFAULT_RUNS = [
    "ablation_baseline_jsd",
    "ablation_pgtm_weighted",
    "ablation_pgtm_combined",
    "ablation_antisigned",
]


def maybe_benchmark(text: str) -> str:
    lower = text.lower()
    for bench in [
        "gsm8k",
        "minerva_math",
        "gaokao2023en",
        "college_math",
        "olympiadbench",
        "math",
    ]:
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
    return "unknown"


def iter_json_objects(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception:
                    continue
    elif suffix == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return
        if isinstance(obj, list):
            for item in obj:
                yield item
        else:
            yield obj
    elif suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8", newline="") as f:
                yield from csv.DictReader(f)
        except Exception:
            return


def flatten_text_fields(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            key_s = str(key)
            next_prefix = f"{prefix}.{key_s}" if prefix else key_s
            if key_s.lower() in TEXT_KEYS and isinstance(val, str):
                out.append((next_prefix, val))
            elif key_s.lower() in TEXT_KEYS and isinstance(val, list):
                for idx, item in enumerate(val):
                    if isinstance(item, str):
                        out.append((f"{next_prefix}.{idx}", item))
            else:
                out.extend(flatten_text_fields(val, next_prefix))
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            out.extend(flatten_text_fields(val, f"{prefix}.{idx}" if prefix else str(idx)))
    return out


def repeated_token_artifact(text: str, threshold: int = 8) -> bool:
    tokens = re.findall(r"\S+", text)
    if not tokens:
        return False
    run_len = 1
    prev = tokens[0]
    for tok in tokens[1:]:
        if tok == prev:
            run_len += 1
            if run_len >= threshold:
                return True
        else:
            prev = tok
            run_len = 1
    return False


def repeated_ngram_artifact(text: str, n: int = 8, threshold: int = 3) -> bool:
    tokens = re.findall(r"\S+", text)
    if len(tokens) < n * threshold:
        return False
    prev = None
    repeats = 0
    for start in range(0, len(tokens) - n + 1, n):
        gram = tuple(tokens[start:start + n])
        if gram == prev:
            repeats += 1
            if repeats >= threshold:
                return True
        else:
            prev = gram
            repeats = 1
    for offset in range(1, n):
        prev = None
        repeats = 0
        for start in range(offset, len(tokens) - n + 1, n):
            gram = tuple(tokens[start:start + n])
            if gram == prev:
                repeats += 1
                if repeats >= threshold:
                    return True
            else:
                prev = gram
                repeats = 1
    return False


def artifact_flags(text: str, min_words: int) -> dict[str, bool | int]:
    stripped = text.strip()
    words = re.findall(r"\S+", stripped)
    return {
        "empty": not bool(stripped),
        "missing_boxed": "\\boxed" not in stripped,
        "missing_answer_marker": "\\boxed" not in stripped and "####" not in stripped,
        "code_block": "```" in stripped or "<code>" in stripped.lower(),
        "too_short": len(words) < min_words,
        "repeated_token": repeated_token_artifact(stripped),
        "repeated_ngram": repeated_ngram_artifact(stripped),
        "word_count": len(words),
        "char_count": len(stripped),
    }


def first_generation_text(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    code = obj.get("code")
    if isinstance(code, list):
        for item in code:
            if isinstance(item, str):
                return item
    if isinstance(code, str):
        return code
    for key in ("prediction", "pred", "response", "completion", "output", "generation", "generated_text", "model_output"):
        value = obj.get(key)
        if isinstance(value, str):
            return value
    return None


def load_metric_file(path: Path) -> dict[str, Any] | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    return {
        "benchmark": maybe_benchmark(path.name),
        "num_samples": int(obj.get("num_samples", 0) or 0),
        "accuracy": obj.get("acc", obj.get("mean_acc")),
        "empty_samples": int(obj.get("empty_samples", 0) or 0),
        "timeout_samples": int(obj.get("timeout_samples", 0) or 0),
    }


def collect_run(eval_root: Path, run: str, min_words: int) -> dict[str, Any]:
    eval_dir = eval_root / run
    files = []
    if eval_dir.exists():
        files = [p for p in eval_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".jsonl", ".csv"}]

    rows = []
    metrics = []
    for path in files:
        if path.name.endswith("_metrics.json"):
            metric = load_metric_file(path)
            if metric:
                metrics.append(metric)
            continue
        for obj in iter_json_objects(path):
            if not isinstance(obj, (dict, list)):
                continue
            bench = "unknown"
            if isinstance(obj, dict):
                bench = maybe_benchmark(
                    " ".join(str(obj.get(k, "")) for k in ("data_name", "dataset", "source", "benchmark"))
                )
            if bench == "unknown":
                bench = maybe_benchmark(str(path))
            generation = first_generation_text(obj)
            text_fields = [("generation", generation)] if generation is not None else flatten_text_fields(obj)
            for field, text in text_fields:
                flags = artifact_flags(text, min_words)
                rows.append({
                    "file": str(path),
                    "field": field,
                    "benchmark": bench,
                    **flags,
                })
    return {"run": run, "files": [str(p) for p in files], "rows": rows, "metrics": metrics}


def summarize_rows(rows: list[dict]) -> dict[str, Any]:
    total = len(rows)
    counts = Counter()
    word_total = 0
    char_total = 0
    by_benchmark = defaultdict(list)
    for row in rows:
        for key in ("empty", "missing_boxed", "missing_answer_marker", "code_block", "too_short", "repeated_token", "repeated_ngram"):
            counts[key] += int(bool(row[key]))
        word_total += int(row["word_count"])
        char_total += int(row["char_count"])
        by_benchmark[str(row["benchmark"])].append(row)
    return {
        "total": total,
        "counts": counts,
        "avg_words": word_total / total if total else None,
        "avg_chars": char_total / total if total else None,
        "by_benchmark": {k: summarize_rows(v) for k, v in by_benchmark.items()} if False else by_benchmark,
    }


def pct(count: int, total: int) -> str:
    if total == 0:
        return "NA"
    return f"{100.0 * count / total:.1f}%"


def fmt_float(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.1f}"


def summarize_metrics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    total_samples = sum(int(m["num_samples"]) for m in metrics)
    empty_samples = sum(int(m["empty_samples"]) for m in metrics)
    timeout_samples = sum(int(m["timeout_samples"]) for m in metrics)
    acc_values = [float(m["accuracy"]) for m in metrics if m.get("accuracy") is not None]
    mean_accuracy = sum(acc_values) / len(acc_values) if acc_values else None
    return {
        "benchmarks": len(metrics),
        "total_samples": total_samples,
        "mean_accuracy": mean_accuracy,
        "empty_samples": empty_samples,
        "timeout_samples": timeout_samples,
    }


def run(args) -> None:
    project_dir = Path(args.project_dir)
    eval_root = Path(args.eval_root) if args.eval_root else project_dir / "eval_results"
    runs = args.runs.split(",") if args.runs else DEFAULT_RUNS
    collected = [collect_run(eval_root, run_name, args.min_words) for run_name in runs]

    lines = [
        "# Generation Artifact Summary",
        "",
        f"- project_dir: `{project_dir}`",
        f"- eval_root: `{eval_root}`",
        f"- runs: {', '.join(runs)}",
        f"- min_words for too_short: {args.min_words}",
        "",
        "## Overall",
        "",
        "| run | samples | mean acc | metric empty | timeouts | texts | avg words | text empty | missing boxed | missing marker | code block | too short | repeated token | repeated ngram | files |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for item in collected:
        summary = summarize_rows(item["rows"])
        metric_summary = summarize_metrics(item["metrics"])
        total = summary["total"]
        counts = summary["counts"]
        lines.append(
            f"| {item['run']} | {metric_summary['total_samples']} | {fmt_float(metric_summary['mean_accuracy'])} | "
            f"{metric_summary['empty_samples']} ({pct(metric_summary['empty_samples'], metric_summary['total_samples'])}) | "
            f"{metric_summary['timeout_samples']} | {total} | {fmt_float(summary['avg_words'])} | "
            f"{pct(counts['empty'], total)} | {pct(counts['missing_boxed'], total)} | "
            f"{pct(counts['missing_answer_marker'], total)} | "
            f"{pct(counts['code_block'], total)} | {pct(counts['too_short'], total)} | "
            f"{pct(counts['repeated_token'], total)} | {pct(counts['repeated_ngram'], total)} | "
            f"{len(item['files'])} |"
        )

    lines.extend([
        "",
        "## By Benchmark",
        "",
    ])
    for item in collected:
        if not item["metrics"]:
            continue
        rows_by_bench: dict[str, list[dict]] = defaultdict(list)
        for row in item["rows"]:
            rows_by_bench[str(row["benchmark"])].append(row)
        lines.append(f"### {item['run']}")
        lines.append("")
        lines.append("| benchmark | samples | acc | metric empty | timeout | avg words | missing marker | repeated ngram |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for metric in sorted(item["metrics"], key=lambda m: m["benchmark"]):
            bench = str(metric["benchmark"])
            row_summary = summarize_rows(rows_by_bench.get(bench, []))
            row_counts = row_summary["counts"]
            row_total = row_summary["total"]
            lines.append(
                f"| {bench} | {metric['num_samples']} | {fmt_float(float(metric['accuracy']) if metric.get('accuracy') is not None else None)} | "
                f"{metric['empty_samples']} ({pct(metric['empty_samples'], metric['num_samples'])}) | "
                f"{metric['timeout_samples']} | {fmt_float(row_summary['avg_words'])} | "
                f"{pct(row_counts['missing_answer_marker'], row_total)} | {pct(row_counts['repeated_ngram'], row_total)} |"
            )
        lines.append("")

    lines.extend([
        "",
        "## Notes",
        "",
        "- `missing boxed` is expected to be low for math evaluation outputs that preserve full completions.",
        "- `missing marker` means neither `\\boxed` nor `####` appears in the parsed generation.",
        "- `metric empty` comes from `*_metrics.json`; `text empty` comes from parsed final-result generations.",
        "- `repeated ngram` flags repeated 8-token spans and catches prompt-copy loops better than identical-token repetition.",
        "- High `code block` frequency is a red flag for math-only evaluation.",
        "- High `too short` or `empty` can explain misleading validation-loss improvements.",
        "",
        "## Files Parsed",
        "",
    ])
    for item in collected:
        lines.append(f"### {item['run']}")
        lines.append("")
        if item["files"]:
            lines.extend(f"- `{p}`" for p in item["files"][:30])
        else:
            lines.append("- No generation files found.")
        lines.append("")

    out = Path(args.output_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote artifact summary to {out}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project_dir", default=".")
    p.add_argument("--eval_root", default=None)
    p.add_argument("--runs", default=",".join(DEFAULT_RUNS))
    p.add_argument("--output_md", default="to_human/generation_artifact_summary.md")
    p.add_argument("--min_words", type=int, default=8)
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
