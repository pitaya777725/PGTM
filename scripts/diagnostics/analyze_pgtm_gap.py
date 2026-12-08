"""Offline PGTM gap diagnostics.

This script scores on-policy (or target) completions under four contexts:

  q_hint:    question + privileged reference
  q_blind:   question only
  q_refonly: privileged reference only
  q_empty:   generic control prompt

It writes token-level original, reference-only, subtract-purified, and
question-conditioned gaps so H1 can be evaluated before any training run.

Example:
  python scripts/diagnostics/analyze_pgtm_gap.py \
    --model_path /path/to/checkpoint \
    --data_path data/numina_hint/selfdistill_hint_prompts_train.jsonl \
    --num_samples 64 \
    --output_jsonl data/diagnostics/pgtm_gap_h1_64.jsonl \
    --report_md to_human/pgtm_gap_h1_report.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


STUDENT_PROMPT = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)

TEACHER_TRANSITION = (
    "\n\nThe reference answer above is provided for context. "
    "Now solve this problem step by step using your own reasoning. "
    "Do not simply repeat the reference; think it through independently. "
    "Put your final answer within \\boxed{{}}."
)


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            item.setdefault("idx", line_idx)
            rows.append(item)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def apply_chat(tokenizer, user_content: str, system_content: str | None = None) -> str:
    messages = []
    if system_content:
        messages.append({"role": "system", "content": system_content})
    messages.append({"role": "user", "content": user_content})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def reference_text(item: dict) -> tuple[str, str]:
    ground_truth = str(item.get("ground_truth", "") or "").strip()
    expert_cot = str(item.get("expert_cot", "") or "").strip()
    if ground_truth:
        return "Reference answer", ground_truth
    if expert_cot:
        return "Reference solution", expert_cot
    return "Reference answer", "No reference answer is available."


def build_contexts(item: dict, tokenizer) -> dict[str, str]:
    question = str(item["question"])
    label, ref = reference_text(item)

    student = apply_chat(tokenizer, STUDENT_PROMPT.format(question=question))

    hint_user = (
        f"{question}\n\n"
        f"{label}:\n"
        f"=== Begin ===\n{ref}\n=== End ==="
        f"{TEACHER_TRANSITION}"
    )
    hint = apply_chat(tokenizer, hint_user)

    refonly_user = (
        f"{label}:\n"
        f"=== Begin ===\n{ref}\n=== End ===\n\n"
        "Use the reference above as context and continue with a step-by-step "
        "solution style. Put the final answer within \\boxed{}."
    )
    refonly = apply_chat(tokenizer, refonly_user)

    empty = apply_chat(
        tokenizer,
        "Solve the problem step by step and put the final answer within \\boxed{}.",
    )

    return {
        "hint": hint,
        "blind": student,
        "refonly": refonly,
        "empty": empty,
    }


def encode_ids(tokenizer, text: str, device: torch.device) -> torch.Tensor:
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


@torch.no_grad()
def generate_completion(model, tokenizer, prompt_text: str, args, device: torch.device) -> torch.Tensor:
    prompt_ids = encode_ids(tokenizer, prompt_text, device)
    output = model.generate(
        input_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.temperature > 0,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    return output[0, prompt_ids.shape[1] :]


def completion_from_item(item: dict, tokenizer, device: torch.device) -> torch.Tensor | None:
    for key in ("completion", "response", "answer", "target"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return encode_ids(tokenizer, val.strip(), device)[0]
    gt = str(item.get("ground_truth", "") or "").strip()
    if gt:
        return encode_ids(tokenizer, f"\\boxed{{{gt}}}", device)[0]
    return None


@torch.no_grad()
def logprobs_for_completion(
    model,
    tokenizer,
    prompt_text: str,
    completion_ids: torch.Tensor,
    device: torch.device,
    max_prompt_length: int,
) -> torch.Tensor:
    prompt_ids = encode_ids(tokenizer, prompt_text, device)[0]
    if prompt_ids.numel() > max_prompt_length:
        prompt_ids = prompt_ids[-max_prompt_length:]
    full_ids = torch.cat([prompt_ids, completion_ids], dim=0).unsqueeze(0)
    logits = model(full_ids).logits[0]
    start = prompt_ids.numel() - 1
    end = start + completion_ids.numel()
    pred_logits = logits[start:end]
    log_probs = F.log_softmax(pred_logits, dim=-1)
    return log_probs.gather(1, completion_ids.unsqueeze(1)).squeeze(1).float().cpu()


def classify_token(token: str, token_id: int, eos_id: int | None) -> str:
    stripped = token.strip()
    if eos_id is not None and token_id == eos_id:
        return "eos"
    if not stripped:
        return "whitespace"
    if "\\boxed" in token or "boxed" in token or stripped in {"{", "}", "\\", "$"}:
        return "answer_template"
    if any(ch.isdigit() for ch in stripped):
        return "numeric"
    lower = stripped.lower()
    if lower in {
        "therefore", "thus", "so", "hence", "then", "because", "since",
        "let", "suppose", "if", "we", "have", "get", "find",
    }:
        return "connector"
    if lower in {"wait", "maybe", "alternatively", "however"}:
        return "deliberation"
    if any(ch in stripped for ch in "+-*/=<>^_"):
        return "math_symbol"
    if stripped.isalpha():
        return "word"
    return "other"


def topk_indices(values: list[float], k: int) -> set[int]:
    ordered = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    return set(ordered[: min(k, len(ordered))])


def write_report(path: Path, records: list[dict], args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_metric = {
        "original_gap": Counter(),
        "reference_only_gap": Counter(),
        "purified_subtract_gap": Counter(),
        "question_conditioned_gap": Counter(),
    }
    signed = Counter()
    examples: list[str] = []

    grouped: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[int(rec["sample_idx"])].append(rec)
        if rec["signed_gap"] > 0:
            signed["positive"] += 1
        elif rec["signed_gap"] < 0:
            signed["negative"] += 1
        else:
            signed["zero"] += 1

    for rows in grouped.values():
        for metric in by_metric:
            idxs = topk_indices([float(r[metric]) for r in rows], args.top_k)
            for i in idxs:
                by_metric[metric][rows[i]["token_type"]] += 1

    for sample_idx, rows in list(grouped.items())[: args.report_examples]:
        orig = topk_indices([float(r["original_gap"]) for r in rows], args.top_k)
        pur = topk_indices([float(r["purified_subtract_gap"]) for r in rows], args.top_k)
        qcg = topk_indices([float(r["question_conditioned_gap"]) for r in rows], args.top_k)
        examples.append(f"### Sample {sample_idx}")
        examples.append("")
        for title, idxs in [
            ("original", orig),
            ("purified_subtract", pur),
            ("question_conditioned", qcg),
        ]:
            toks = " ".join(rows[i]["token"] for i in sorted(idxs))
            examples.append(f"- `{title}` top tokens: {toks}")
        examples.append("")

    lines = [
        "# H1 PGTM Gap Diagnostic Report",
        "",
        f"- samples: {len(grouped)}",
        f"- token rows: {len(records)}",
        f"- top_k: {args.top_k}",
        f"- purification_lambda: {args.purification_lambda}",
        "",
        "## Top-K Token Type Counts",
        "",
    ]
    for metric, counts in by_metric.items():
        lines.append(f"### {metric}")
        lines.append("")
        for token_type, count in counts.most_common():
            lines.append(f"- {token_type}: {count}")
        lines.append("")
    lines.extend([
        "## Signed Gap Polarity",
        "",
        f"- positive: {signed['positive']}",
        f"- negative: {signed['negative']}",
        f"- zero: {signed['zero']}",
        "",
        "## Qualitative Top Tokens",
        "",
        *examples,
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args) -> None:
    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {data_path}. Pass --data_path pointing to "
            "selfdistill_hint_prompts_train.jsonl on the training machine."
        )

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

    rows = load_jsonl(data_path, args.num_samples)
    out_records: list[dict] = []

    for sample_pos, item in enumerate(rows):
        contexts = build_contexts(item, tokenizer)
        if args.completion_source == "generate":
            completion_ids = generate_completion(model, tokenizer, contexts["blind"], args, device)
        else:
            completion_ids = completion_from_item(item, tokenizer, device)
            if completion_ids is None:
                completion_ids = generate_completion(model, tokenizer, contexts["blind"], args, device)

        if completion_ids.numel() == 0:
            continue
        completion_ids = completion_ids[: args.max_completion_tokens].to(device)

        lp_hint = logprobs_for_completion(model, tokenizer, contexts["hint"], completion_ids, device, args.max_prompt_length)
        lp_blind = logprobs_for_completion(model, tokenizer, contexts["blind"], completion_ids, device, args.max_prompt_length)
        lp_ref = logprobs_for_completion(model, tokenizer, contexts["refonly"], completion_ids, device, args.max_prompt_length)
        lp_empty = logprobs_for_completion(model, tokenizer, contexts["empty"], completion_ids, device, args.max_prompt_length)

        signed_gap = lp_hint - lp_blind
        original_gap = signed_gap.abs()
        reference_only_gap = (lp_ref - lp_empty).abs()
        purified_subtract = (original_gap - args.purification_lambda * reference_only_gap).clamp(min=0.0)
        question_conditioned = ((lp_hint - lp_ref) - (lp_blind - lp_empty)).abs()

        tokens = tokenizer.convert_ids_to_tokens(completion_ids.detach().cpu().tolist())
        for token_pos, token_id in enumerate(completion_ids.detach().cpu().tolist()):
            out_records.append({
                "sample_idx": item.get("idx", sample_pos),
                "sample_pos": sample_pos,
                "token_pos": token_pos,
                "token_id": int(token_id),
                "token": tokens[token_pos],
                "token_type": classify_token(tokens[token_pos], int(token_id), tokenizer.eos_token_id),
                "original_gap": float(original_gap[token_pos]),
                "signed_gap": float(signed_gap[token_pos]),
                "reference_only_gap": float(reference_only_gap[token_pos]),
                "purified_subtract_gap": float(purified_subtract[token_pos]),
                "question_conditioned_gap": float(question_conditioned[token_pos]),
                "lp_hint": float(lp_hint[token_pos]),
                "lp_blind": float(lp_blind[token_pos]),
                "lp_refonly": float(lp_ref[token_pos]),
                "lp_empty": float(lp_empty[token_pos]),
            })

    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write_report(Path(args.report_md), out_records, args)
    print(f"Wrote {len(out_records)} token rows to {output_jsonl}")
    print(f"Wrote report to {args.report_md}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True)
    p.add_argument("--data_path", default="data/numina_hint/selfdistill_hint_prompts_train.jsonl")
    p.add_argument("--num_samples", type=int, default=64)
    p.add_argument("--completion_source", choices=["generate", "target"], default="generate")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--max_completion_tokens", type=int, default=256)
    p.add_argument("--max_prompt_length", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--purification_lambda", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--report_examples", type=int, default=8)
    p.add_argument("--output_jsonl", default="data/diagnostics/pgtm_gap_h1_64.jsonl")
    p.add_argument("--report_md", default="to_human/pgtm_gap_h1_report.md")
    p.add_argument("--device", default=None)
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
