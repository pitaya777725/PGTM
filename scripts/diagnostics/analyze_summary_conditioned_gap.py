#!/usr/bin/env python
"""H4 summary-conditioned gap smoke test.

This diagnostic extends H4-lite by replacing raw wrong trajectories with a
generated experience/error summary. It does not train. For each partial rollout
sample, it:

  1. selects wrong completions,
  2. generates a concise mistake summary from the question, wrong attempts, and
     final answer,
  3. scores the selected wrong completion under blind, reference, raw-error, and
     summary-conditioned contexts,
  4. reports whether summary-conditioned gaps are more reasoning-focused than
     reference/raw-error gaps.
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


def trim_text(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n[truncated]"


def load_rows(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()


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
    user = (
        f"{question}\n\n"
        "Reference answer:\n"
        f"=== Begin ===\n{ground_truth}\n=== End ==="
        f"{TEACHER_TRANSITION}"
    )
    return apply_chat(tokenizer, user)


def build_raw_error_context(row: dict, wrong: list[str], tokenizer) -> str:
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


def build_summary_prompt(row: dict, wrong: list[str], tokenizer) -> str:
    question = str(row["question"])
    ground_truth = str(row.get("ground_truth", "") or "").strip()
    attempts = []
    for idx, completion in enumerate(wrong, 1):
        attempts.append(f"Incorrect attempt {idx}:\n=== Begin ===\n{completion}\n=== End ===")
    attempts_text = "\n\n".join(attempts)
    user = (
        "Analyze the student's incorrect math solution attempts. Write a concise "
        "experience summary that identifies the likely mistake pattern and what "
        "to check next. Do not provide a full solution and do not copy the final "
        "answer.\n\n"
        f"Problem:\n{question}\n\n"
        f"Correct final answer only:\n{ground_truth}\n\n"
        f"{attempts_text}\n\n"
        "Experience summary:"
    )
    return apply_chat(tokenizer, user)


def build_summary_context(row: dict, summary: str, tokenizer) -> str:
    question = str(row["question"])
    user = (
        f"{question}\n\n"
        "Experience summary from previous incorrect attempts:\n"
        f"=== Begin ===\n{summary.strip()}\n=== End ===\n\n"
        "Use the experience summary to avoid the same mistake. Solve the original "
        "problem step by step and put the final answer within \\boxed{}."
    )
    return apply_chat(tokenizer, user)


@torch.no_grad()
def generate_summary(model, tokenizer, prompt_text: str, args, device: torch.device) -> str:
    input_ids = encode_ids(tokenizer, prompt_text, device)
    if input_ids.shape[1] > args.max_summary_prompt_length:
        input_ids = input_ids[:, -args.max_summary_prompt_length :]
    attention_mask = torch.ones_like(input_ids)
    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=args.summary_max_new_tokens,
        do_sample=args.summary_temperature > 0.0,
        temperature=max(args.summary_temperature, 1e-5),
        top_p=args.summary_top_p,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen = out[0, input_ids.shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def summarize(records: list[dict], top_k: int) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["sample_idx"])].append(rec)
    out = {}
    for metric in [
        "reference_gap",
        "raw_error_gap",
        "summary_gap",
        "summary_over_reference",
        "summary_over_raw",
    ]:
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


def write_report(path: Path, records: list[dict], sample_summaries: list[dict], args) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["sample_idx"])].append(rec)
    summary = summarize(records, args.top_k)

    lines = [
        "# H4 Summary-Conditioned Gap Smoke Test",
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

    lines.extend(["", "## Summary-Gap Top Tokens", ""])
    for sample_idx, rows in list(grouped.items())[: args.examples]:
        idxs = topk_indices([float(r["summary_gap"]) for r in rows], args.top_k)
        toks = " ".join(str(rows[i]["token"]) for i in idxs)
        types = ", ".join(str(rows[i]["token_type"]) for i in idxs)
        lines.append(f"- sample `{sample_idx}`: `{toks}`")
        lines.append(f"  types: {types}")

    lines.extend(["", "## Generated Summary Examples", ""])
    for item in sample_summaries[: args.examples]:
        one_line = " ".join(str(item["summary"]).split())
        lines.append(f"- sample `{item['sample_idx']}`: {one_line[:600]}")

    lines.extend(
        [
            "",
            "## Decision Hint",
            "",
            "Promote summary-conditioned H4 only if `summary_gap` has higher reasoning-token concentration than both `reference_gap` and `raw_error_gap`, without increasing artifact share, and qualitative examples localize to mistake-repair tokens.",
            "",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report to {path}")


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

    records: list[dict] = []
    sample_summaries: list[dict] = []
    processed = 0

    for pos, row in enumerate(load_rows(Path(args.rollout_path))[: args.scan_limit]):
        if processed >= args.num_samples:
            break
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
        raw_error = build_raw_error_context(row, wrong, tokenizer)
        summary_prompt = build_summary_prompt(row, wrong, tokenizer)
        summary = generate_summary(model, tokenizer, summary_prompt, args, device)
        if len(summary.split()) < args.min_summary_words:
            summary = (
                "The previous attempt likely used an unreliable intermediate step. "
                "Re-check the setup, constraints, arithmetic, and final substitution before answering."
            )
        summary_ctx = build_summary_context(row, summary, tokenizer)

        lp_blind = logprobs_for_completion(
            model, tokenizer, blind, completion_ids, device, args.max_prompt_length
        )
        lp_reference = logprobs_for_completion(
            model, tokenizer, reference, completion_ids, device, args.max_prompt_length
        )
        lp_raw_error = logprobs_for_completion(
            model, tokenizer, raw_error, completion_ids, device, args.max_prompt_length
        )
        lp_summary = logprobs_for_completion(
            model, tokenizer, summary_ctx, completion_ids, device, args.max_prompt_length
        )

        reference_gap = (lp_reference - lp_blind).abs()
        raw_error_gap = (lp_raw_error - lp_blind).abs()
        summary_gap = (lp_summary - lp_blind).abs()
        summary_over_reference = (summary_gap - reference_gap).clamp(min=0.0)
        summary_over_raw = (summary_gap - raw_error_gap).clamp(min=0.0)

        sample_idx = row.get("idx", pos)
        sample_summaries.append({"sample_idx": sample_idx, "sample_pos": pos, "summary": summary})
        token_ids = completion_ids.detach().cpu().tolist()
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        for token_pos, token_id in enumerate(token_ids):
            records.append(
                {
                    "sample_idx": sample_idx,
                    "sample_pos": pos,
                    "token_pos": token_pos,
                    "token_id": int(token_id),
                    "token": tokens[token_pos],
                    "token_type": classify_token(tokens[token_pos], int(token_id), tokenizer.eos_token_id),
                    "reference_gap": float(reference_gap[token_pos]),
                    "raw_error_gap": float(raw_error_gap[token_pos]),
                    "summary_gap": float(summary_gap[token_pos]),
                    "summary_over_reference": float(summary_over_reference[token_pos]),
                    "summary_over_raw": float(summary_over_raw[token_pos]),
                    "lp_blind": float(lp_blind[token_pos]),
                    "lp_reference": float(lp_reference[token_pos]),
                    "lp_raw_error": float(lp_raw_error[token_pos]),
                    "lp_summary": float(lp_summary[token_pos]),
                }
            )

        processed += 1
        print(f"[H4-summary] processed {processed}/{args.num_samples} sample_idx={sample_idx}", flush=True)

    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} token rows to {output_jsonl}")

    summary_jsonl = Path(args.summary_jsonl)
    summary_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with summary_jsonl.open("w", encoding="utf-8") as f:
        for item in sample_summaries:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(sample_summaries)} summaries to {summary_jsonl}")
    write_report(Path(args.report_md), records, sample_summaries, args)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--rollout_path", required=True)
    parser.add_argument("--num_samples", type=int, default=24)
    parser.add_argument("--scan_limit", type=int, default=128)
    parser.add_argument("--max_completion_tokens", type=int, default=256)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--max_summary_prompt_length", type=int, default=3072)
    parser.add_argument("--summary_max_new_tokens", type=int, default=192)
    parser.add_argument("--summary_temperature", type=float, default=0.3)
    parser.add_argument("--summary_top_p", type=float, default=0.9)
    parser.add_argument("--min_summary_words", type=int, default=12)
    parser.add_argument("--max_error_trajectories", type=int, default=2)
    parser.add_argument("--max_error_chars", type=int, default=1600)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument("--output_jsonl", default="data/diagnostics/h4_summary_gap_smoke_24.jsonl")
    parser.add_argument("--summary_jsonl", default="data/diagnostics/h4_summary_gap_smoke_summaries_24.jsonl")
    parser.add_argument("--report_md", default="to_human/h4_summary_gap_smoke_report.md")
    parser.add_argument("--device", default=None)
    return parser


if __name__ == "__main__":
    run(build_argparser().parse_args())
