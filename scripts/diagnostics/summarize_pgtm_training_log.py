"""Summarize PGTM training-time diagnostics and checkpoint artifacts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any


TEXT_KEYS = (
    "prediction",
    "pred",
    "response",
    "completion",
    "output",
    "generation",
    "generated_text",
    "model_output",
    "code",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def avg(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    return mean(vals) if vals else 0.0


def p_last(rows: list[dict[str, Any]], key: str) -> float:
    for row in reversed(rows):
        if key in row and row[key] is not None:
            return float(row[key])
    return 0.0


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None


def iter_objects(obj: Any):
    if isinstance(obj, list):
        yield from obj
    elif isinstance(obj, dict):
        yield obj


def text_from_obj(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    for key in TEXT_KEYS:
        val = obj.get(key)
        if isinstance(val, str):
            return val
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    return item
    return None


def repeated_ngram(text: str, n: int = 8, threshold: int = 3) -> bool:
    toks = re.findall(r"\S+", text)
    if len(toks) < n * threshold:
        return False
    for offset in range(n):
        prev = None
        repeats = 0
        for start in range(offset, len(toks) - n + 1, n):
            gram = tuple(toks[start:start + n])
            if gram == prev:
                repeats += 1
                if repeats >= threshold:
                    return True
            else:
                prev = gram
                repeats = 1
    return False


def artifact_stats(eval_root: Path, run: str) -> dict[str, Any]:
    run_dir = eval_root / run
    metric_files = sorted(run_dir.glob("*_metrics.json"))
    final_files = sorted(run_dir.glob("*_final_results.json"))

    accs = []
    metric_empty = 0
    timeouts = 0
    samples = 0
    for path in metric_files:
        obj = load_json(path)
        if not isinstance(obj, dict):
            continue
        acc = obj.get("acc", obj.get("mean_acc"))
        if acc is not None:
            accs.append(float(acc))
        metric_empty += int(obj.get("empty_samples", 0) or 0)
        timeouts += int(obj.get("timeout_samples", 0) or 0)
        samples += int(obj.get("num_samples", 0) or 0)

    texts = []
    for path in final_files:
        for obj in iter_objects(load_json(path)):
            text = text_from_obj(obj)
            if text is not None:
                texts.append(text)

    word_counts = [len(re.findall(r"\S+", t.strip())) for t in texts]
    nonempty = [t for t in texts if t.strip()]
    code_blocks = sum(1 for t in texts if "```" in t or "<code>" in t.lower())
    missing_marker = sum(1 for t in texts if "\\boxed" not in t and "####" not in t)
    too_short = sum(1 for wc in word_counts if wc < 8)
    repeated = sum(1 for t in texts if repeated_ngram(t))

    denom = len(texts) or 1
    return {
        "run": run,
        "metric_files": len(metric_files),
        "mean_acc": mean(accs) if accs else 0.0,
        "samples": samples,
        "metric_empty": metric_empty,
        "metric_empty_rate": 100.0 * metric_empty / samples if samples else 0.0,
        "timeouts": timeouts,
        "texts": len(texts),
        "text_empty_rate": 100.0 * (len(texts) - len(nonempty)) / denom,
        "avg_words": mean(word_counts) if word_counts else 0.0,
        "code_block_rate": 100.0 * code_blocks / denom,
        "missing_marker_rate": 100.0 * missing_marker / denom,
        "too_short_rate": 100.0 * too_short / denom,
        "repeated_ngram_rate": 100.0 * repeated / denom,
    }


def summarize_training(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bins = [
        ("steps 1-50", [r for r in rows if int(r.get("step", 0)) <= 50]),
        ("steps 51-100", [r for r in rows if 50 < int(r.get("step", 0)) <= 100]),
        ("all steps", rows),
    ]
    out = []
    for label, part in bins:
        if not part:
            continue
        out.append({
            "window": label,
            "n": len(part),
            "loss": avg(part, "loss"),
            "gap_mass_mean": avg(part, "gap_mass_mean"),
            "token_weight_mean": avg(part, "token_weight_mean"),
            "token_weight_p50": avg(part, "token_weight_p50"),
            "token_weight_p95": avg(part, "token_weight_p95"),
            "token_weight_ess_ratio": avg(part, "token_weight_ess_ratio"),
            "avg_completion_length": avg(part, "avg_completion_length"),
            "valid_tokens": avg(part, "valid_tokens"),
            "last_lr": p_last(part, "lr"),
        })
    return out


def write_md(path: Path, log_path: Path, train_rows: list[dict[str, Any]], artifacts: list[dict[str, Any]]) -> None:
    lines = [
        "# PGTM Training-Time Logging Follow-up",
        "",
        f"- log: `{log_path}`",
        "",
        "## Training Dynamics",
        "",
        "| window | rows | loss | gap_mass_mean | token_weight_mean | token_weight_p50 | token_weight_p95 | token_weight_ESS | avg_completion_len | valid_tokens | last_lr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in train_rows:
        lines.append(
            f"| {row['window']} | {row['n']} | {row['loss']:.4f} | {row['gap_mass_mean']:.4f} | "
            f"{row['token_weight_mean']:.4f} | {row['token_weight_p50']:.4f} | {row['token_weight_p95']:.4f} | "
            f"{row['token_weight_ess_ratio']:.4f} | {row['avg_completion_length']:.1f} | "
            f"{row['valid_tokens']:.1f} | {row['last_lr']:.2e} |"
        )

    lines.extend([
        "",
        "## Checkpoint Artifacts",
        "",
        "| run | metrics | mean acc | metric empty | empty rate | timeout | texts | avg words | code block | missing marker | too short | repeated ngram |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in artifacts:
        lines.append(
            f"| `{row['run']}` | {row['metric_files']}/6 | {row['mean_acc']:.2f} | {row['metric_empty']} | "
            f"{row['metric_empty_rate']:.2f}% | {row['timeouts']} | {row['texts']} | {row['avg_words']:.1f} | "
            f"{row['code_block_rate']:.1f}% | {row['missing_marker_rate']:.1f}% | "
            f"{row['too_short_rate']:.1f}% | {row['repeated_ngram_rate']:.1f}% |"
        )

    if len(train_rows) >= 2 and len(artifacts) >= 2:
        first = train_rows[0]
        second = train_rows[1]
        delta_gap = second["gap_mass_mean"] - first["gap_mass_mean"]
        delta_ess = second["token_weight_ess_ratio"] - first["token_weight_ess_ratio"]
        delta_len = second["avg_completion_length"] - first["avg_completion_length"]
        delta_code = artifacts[1]["code_block_rate"] - artifacts[0]["code_block_rate"]
        lines.extend([
            "",
            "## Diagnostic Reading",
            "",
            f"- From steps 1-50 to 51-100, gap_mass_mean changes by {delta_gap:+.4f}, token_weight_ESS by {delta_ess:+.4f}, and logged completion length by {delta_len:+.1f}.",
            f"- From checkpoint 50 to 100, code-block rate changes by {delta_code:+.1f} percentage points.",
            "- Treat this as an association table rather than causal proof: it aligns online PGTM weight dynamics with downstream generation artifacts, but does not isolate a single mechanism.",
        ])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log_jsonl", required=True)
    p.add_argument("--eval_root", default="eval_results")
    p.add_argument("--runs", required=True, help="Comma-separated eval run names")
    p.add_argument("--output_md", required=True)
    p.add_argument("--output_json", default="")
    args = p.parse_args()

    log_path = Path(args.log_jsonl)
    train_rows = summarize_training(load_jsonl(log_path))
    artifacts = [artifact_stats(Path(args.eval_root), r.strip()) for r in args.runs.split(",") if r.strip()]
    write_md(Path(args.output_md), log_path, train_rows, artifacts)

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(
            json.dumps({"training": train_rows, "artifacts": artifacts}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
