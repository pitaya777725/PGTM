#!/usr/bin/env python
"""H4-lite error-conditioned gap diagnostic.

This diagnostic reuses existing rollout parquet files. For each sample, it
scores a selected wrong completion under:

  blind:        question only
  reference:    question + ground-truth answer
  error_ctx:    question + selected wrong trajectories as an error context

The goal is not to train, but to check whether error-conditioned context shifts
token probabilities in a more targeted way than reference-answer context.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from analyze_pgtm_gap import (
    STUDENT_PROMPT,
    TEACHER_TRANSITION,
    apply_chat,
    classify_token,
    encode_ids,
    logprobs_for_completion,
    topk_indices,
)


ARTIFACT_TYPES = {"answer_template", "eos", "whitespace"}
REASONING_TYPES = {"numeric", "math_symbol", "connector", "deliberation"}


def load_parquet(path: Path, limit: int) -> list[dict]:
    table = pq.read_table(path)
    rows = table.to_pylist()
    return rows[:limit]


def trim_text(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n[truncated]"


def select_wrong_completions(row: dict, max_trajectories: int, max_chars: int) -> list[str]:
    completions = row.get("completions") or []
    rewards = row.get("rewards") or []
    wrong: list[str] = []
    for completion, reward in zip(completions, rewards):
        try:
            is_wrong = float(reward) <= 0.0
        except Exception:
            is_wrong = True
        if is_wrong and str(completion).strip():
            wrong.append(trim_text(str(completion), max_chars))
        if len(wrong) >= max_trajectories:
            break
    return wrong


def build_reference_context(row: dict, tokenizer) -> str:
    question = str(row["question"])
    ground_truth = str(row.get("ground_truth", "") or "").strip()
    hint_user = (
        f"{question}\n\n"
        "Reference answer:\n"
        f"=== Begin ===\n{ground_truth}\n=== End ==="
        f"{TEACHER_TRANSITION}"
    )
    return apply_chat(tokenizer, hint_user)


def build_error_context(row: dict, wrong: list[str], tokenizer) -> str:
    question = str(row["question"])
    attempts = []
    for idx, completion in enumerate(wrong, 1):
        attempts.append(f"Incorrect attempt {idx}:\n=== Begin ===\n{completion}\n=== End ===")
    attempts_text = "\n\n".join(attempts)
    user = (
        f"{question}\n\n"
        f"{attempts_text}\n\n"
        "The attempts above are incorrect. Identify the likely mistake pattern, "
        "then solve the original problem step by step without copying the wrong "
        "attempt. Put the final answer within \\boxed{}."
    )
    return apply_chat(tokenizer, user)


def summarize(records: list[dict], top_k: int) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["sample_idx"])].append(rec)
    out = {}
    for metric in ["reference_gap", "error_gap", "error_over_reference"]:
        counts = Counter()
        for rows in grouped.values():
            idxs = topk_indices([float(r[metric]) for r in rows], top_k)
            for i in idxs:
                counts[rows[i]["token_type"]] += 1
        total = sum(counts.values()) or 1
        out[metric] = {
            "counts": counts,
            "artifact": sum(counts[t] for t in ARTIFACT_TYPES) / total,
            "reasoning": sum(counts[t] for t in REASONING_TYPES) / total,
        }
    return out


def write_report(path: Path, records: list[dict], args) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["sample_idx"])].append(rec)
    summary = summarize(records, args.top_k)

    lines = [
        "# H4-lite Error-Conditioned Gap Diagnostic",
        "",
        f"- input: `{args.rollout_path}`",
        f"- samples: {len(grouped)}",
        f"- token rows: {len(records)}",
        f"- top_k per sample: {args.top_k}",
        "",
        "## Top-K Shares",
        "",
        "| metric | artifact share | reasoning share | top token types |",
        "|---|---:|---:|---|",
    ]
    for metric, item in summary.items():
        top_types = ", ".join(f"{k}:{v}" for k, v in item["counts"].most_common(7))
        lines.append(
            f"| {metric} | {item['artifact']:.1%} | {item['reasoning']:.1%} | {top_types} |"
        )

    lines.extend(["", "## Representative Error-Gap Top Tokens", ""])
    for sample_idx, rows in list(grouped.items())[: args.examples]:
        idxs = topk_indices([float(r["error_gap"]) for r in rows], args.top_k)
        toks = " ".join(str(rows[i]["token"]) for i in idxs)
        types = ", ".join(str(rows[i]["token_type"]) for i in idxs)
        lines.append(f"- sample `{sample_idx}`: `{toks}`")
        lines.append(f"  types: {types}")

    lines.extend(
        [
            "",
            "## Decision Hint",
            "",
            "Promote ECSD+PGTM only if `error_gap` has more interpretable reasoning-token concentration than `reference_gap` and examples localize to mistake-repair tokens rather than format artifacts.",
            "",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote H4-lite report to {path}")


def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        device_map=None,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    rows = load_parquet(Path(args.rollout_path), args.num_samples)
    records: list[dict] = []
    for pos, row in enumerate(rows):
        wrong = select_wrong_completions(row, args.max_error_trajectories, args.max_error_chars)
        if not wrong:
            continue
        completion_ids = encode_ids(tokenizer, wrong[0], device)[0]
        if completion_ids.numel() == 0:
            continue
        completion_ids = completion_ids[: args.max_completion_tokens].to(device)

        question = str(row["question"])
        blind = apply_chat(tokenizer, STUDENT_PROMPT.format(question=question))
        reference = build_reference_context(row, tokenizer)
        error_ctx = build_error_context(row, wrong, tokenizer)

        lp_blind = logprobs_for_completion(
            model, tokenizer, blind, completion_ids, device, args.max_prompt_length
        )
        lp_reference = logprobs_for_completion(
            model, tokenizer, reference, completion_ids, device, args.max_prompt_length
        )
        lp_error = logprobs_for_completion(
            model, tokenizer, error_ctx, completion_ids, device, args.max_prompt_length
        )

        reference_gap = (lp_reference - lp_blind).abs()
        error_gap = (lp_error - lp_blind).abs()
        error_over_reference = (error_gap - reference_gap).clamp(min=0.0)
        token_ids = completion_ids.detach().cpu().tolist()
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        for token_pos, token_id in enumerate(token_ids):
            records.append(
                {
                    "sample_idx": row.get("idx", pos),
                    "sample_pos": pos,
                    "token_pos": token_pos,
                    "token_id": int(token_id),
                    "token": tokens[token_pos],
                    "token_type": classify_token(tokens[token_pos], int(token_id), tokenizer.eos_token_id),
                    "reference_gap": float(reference_gap[token_pos]),
                    "error_gap": float(error_gap[token_pos]),
                    "error_over_reference": float(error_over_reference[token_pos]),
                    "lp_blind": float(lp_blind[token_pos]),
                    "lp_reference": float(lp_reference[token_pos]),
                    "lp_error": float(lp_error[token_pos]),
                }
            )

    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} token rows to {output_jsonl}")
    write_report(Path(args.report_md), records, args)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--rollout_path", required=True)
    parser.add_argument("--num_samples", type=int, default=64)
    parser.add_argument("--max_completion_tokens", type=int, default=256)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--max_error_trajectories", type=int, default=2)
    parser.add_argument("--max_error_chars", type=int, default=1800)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument("--output_jsonl", default="data/diagnostics/h4_error_gap_all_wrong_64.jsonl")
    parser.add_argument("--report_md", default="to_human/h4_error_gap_all_wrong_report.md")
    parser.add_argument("--device", default=None)
    return parser


if __name__ == "__main__":
    run(build_argparser().parse_args())
