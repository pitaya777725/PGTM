#!/usr/bin/env python
"""Offline ChartQA evidence-gap diagnostic for multimodal PGTM.

This script probes whether structured chart evidence changes a VLM's token
predictions on student completions. It compares:

  q0:        chart image + question
  q_evidence chart image + question + privileged chart evidence
  q_text:    question only, no chart image

The output is token-level JSONL plus a Markdown report. The diagnostic is meant
to be a gate before any ChartQA PGTM training run.

Example:
  python scripts/diagnostics/analyze_chartqa_evidence_gap.py \
    --model_path /path/to/Qwen2.5-VL-3B-Instruct \
    --data_path /path/to/ChartQA/train/train_human.json \
    --image_root /path/to/ChartQA/train/png \
    --evidence_path /path/to/chart_tables.jsonl \
    --num_samples 64 \
    --output_jsonl data/diagnostics/chartqa_evidence_gap_64.jsonl \
    --report_md to_human/chartqa_evidence_gap_report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

USEFUL_TYPES = {
    "numeric_value",
    "unit",
    "axis_or_legend_label",
    "chart_entity",
    "comparison_operator",
    "visual_attribute",
}
ARTIFACT_TYPES = {"answer_marker", "format_artifact", "whitespace", "eos"}

DEFAULT_UNIT_TERMS = {
    "%", "percent", "percentage", "dollar", "dollars", "$", "usd", "eur",
    "million", "millions", "billion", "billions", "kg", "g", "km", "m",
    "cm", "mm", "year", "years", "month", "months", "day", "days",
    "people", "score", "scores", "rate", "rates",
}

DEFAULT_OPERATOR_TERMS = {
    "more", "less", "higher", "lower", "largest", "smallest", "greater",
    "fewer", "increase", "decrease", "difference", "sum", "total", "average",
    "mean", "maximum", "minimum", "compare", "between", "than", "minus",
    "plus", "ratio", "percent", "percentage",
}

DEFAULT_VISUAL_TERMS = {
    "bar", "line", "axis", "axes", "legend", "label", "color", "red", "blue",
    "green", "yellow", "orange", "purple", "column", "row", "chart", "graph",
    "plot", "x-axis", "y-axis", "tick", "segment", "slice",
}


def load_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                item = json.loads(line)
                item.setdefault("_row_idx", idx)
                rows.append(item)
                if limit is not None and len(rows) >= limit:
                    break
        return rows

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("data", "examples", "annotations", "rows"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
            else:
                data = [
                    {"id": key, **value} if isinstance(value, dict) else {"id": key, "value": value}
                    for key, value in data.items()
                ]
        if not isinstance(data, list):
            raise ValueError(f"Expected list-like JSON data in {path}")
        rows = []
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                item.setdefault("_row_idx", idx)
                rows.append(item)
            if limit is not None and len(rows) >= limit:
                break
        return rows

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = []
            for idx, item in enumerate(reader):
                item.setdefault("_row_idx", idx)
                rows.append(dict(item))
                if limit is not None and len(rows) >= limit:
                    break
            return rows

    raise ValueError(f"Unsupported data format: {path.suffix}")


def evidence_key(item: dict[str, Any]) -> str:
    for key in ("id", "qid", "question_id", "imgname", "image", "image_path", "filename"):
        value = item.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return str(item.get("_row_idx", ""))


def load_evidence(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    rows = load_rows(path)
    mapping: dict[str, Any] = {}
    for item in rows:
        key = evidence_key(item)
        mapping[key] = item
        img = item.get("imgname") or item.get("image") or item.get("image_path")
        if img:
            mapping[str(img)] = item
            mapping[Path(str(img)).stem] = item
    return mapping


def first_text(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (int, float)):
            return str(value)
    return ""


def question_text(item: dict[str, Any]) -> str:
    question = first_text(item, ("query", "question", "prompt", "text"))
    if not question:
        raise ValueError(f"Could not find question/query in row {item.get('_row_idx')}")
    return question


def answer_text(item: dict[str, Any]) -> str:
    answer = first_text(item, ("label", "answer", "ground_truth", "target"))
    if answer:
        return answer
    answers = item.get("answers")
    if isinstance(answers, list) and answers:
        return str(answers[0])
    return ""


def locate_image(item: dict[str, Any], image_root: Path) -> Path:
    candidates = []
    for key in ("image_path", "image", "imgname", "filename", "file_name"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip())

    for candidate in candidates:
        path = Path(candidate)
        if path.is_absolute() and path.exists():
            return path
        joined = image_root / path
        if joined.exists():
            return joined
        if not path.suffix:
            for ext in IMAGE_EXTS:
                joined_ext = image_root / f"{candidate}{ext}"
                if joined_ext.exists():
                    return joined_ext
        stem = path.stem
        for ext in IMAGE_EXTS:
            joined_ext = image_root / f"{stem}{ext}"
            if joined_ext.exists():
                return joined_ext

    raise FileNotFoundError(
        f"Could not locate image for row {item.get('_row_idx')} under {image_root}. "
        "Expected one of image_path/image/imgname/filename fields."
    )


def flatten_table(value: Any, max_cells: int = 120) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        parts = []
        for key, subvalue in value.items():
            rendered = flatten_table(subvalue, max_cells=max_cells)
            if rendered:
                parts.append(f"{key}: {rendered}")
        return "; ".join(parts)
    if isinstance(value, list):
        cells = []
        for row in value:
            if isinstance(row, dict):
                cells.extend(f"{k}={v}" for k, v in row.items())
            elif isinstance(row, list):
                cells.extend(str(x) for x in row)
            else:
                cells.append(str(row))
            if len(cells) >= max_cells:
                break
        suffix = " ..." if len(cells) >= max_cells else ""
        return " | ".join(cells[:max_cells]) + suffix
    return str(value)


def evidence_text(item: dict[str, Any], evidence_map: dict[str, Any]) -> str:
    merged = dict(item)
    for key in (evidence_key(item), str(item.get("imgname", "")), Path(str(item.get("imgname", ""))).stem):
        if key in evidence_map and isinstance(evidence_map[key], dict):
            merged.update(evidence_map[key])

    text = first_text(
        merged,
        (
            "privileged_evidence",
            "evidence",
            "table_text",
            "table",
            "data_table",
            "chart_table",
            "ocr",
            "annotations",
            "summary",
        ),
    )
    if text:
        return text

    for key in ("table", "data_table", "chart_table", "ocr", "annotations", "metadata"):
        rendered = flatten_table(merged.get(key))
        if rendered:
            return rendered
    return ""


def evidence_terms(evidence: str, question: str) -> set[str]:
    text = f"{evidence} {question}".lower()
    terms = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_%.-]*|\d+(?:\.\d+)?%?", text))
    return {term.strip(".,:;()[]{}") for term in terms if len(term.strip(".,:;()[]{}")) >= 2}


def apply_chat_template(processor, messages: list[dict[str, Any]]) -> str:
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_messages(question: str, image_path: Path | None, evidence: str | None, mode: str) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    if image_path is not None:
        content.append({"type": "image", "image": str(image_path)})

    if mode == "student":
        prompt = (
            f"{question}\n\n"
            "Answer the chart question. Give a concise rationale only if needed, "
            "then end with 'Final answer: <answer>'."
        )
    elif mode == "evidence":
        prompt = (
            f"{question}\n\n"
            "Privileged chart evidence available only during training:\n"
            "=== Begin Evidence ===\n"
            f"{evidence or 'No structured chart evidence is available.'}\n"
            "=== End Evidence ===\n\n"
            "Use the chart image and the privileged evidence to answer. Do not copy the evidence verbatim. "
            "End with 'Final answer: <answer>'."
        )
    elif mode == "text_only":
        prompt = (
            f"{question}\n\n"
            "Answer without seeing the chart image. End with 'Final answer: <answer>'."
        )
    else:
        raise ValueError(f"Unknown message mode: {mode}")

    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def import_qwen_vision_utils():
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError as exc:
        raise ImportError(
            "qwen_vl_utils is required for Qwen2.5-VL image preprocessing. "
            "Install it in the training environment with `pip install qwen-vl-utils`."
        ) from exc
    return process_vision_info


def move_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def extract_generic_images(messages: list[dict[str, Any]]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for message in messages:
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image" and part.get("image"):
                images.append(Image.open(part["image"]).convert("RGB"))
    return images


def encode_prompt(processor, messages: list[dict[str, Any]], device: torch.device, backend: str) -> dict[str, Any]:
    if backend == "qwen":
        return encode_qwen_prompt(processor, messages, device)
    if backend != "generic":
        raise ValueError(f"Unknown VLM backend: {backend}")
    text = apply_chat_template(processor, messages)
    images = extract_generic_images(messages)
    batch = processor(
        text=[text],
        images=images if images else None,
        padding=True,
        return_tensors="pt",
    )
    return move_to_device(batch, device)


def encode_qwen_prompt(processor, messages: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    process_vision_info = import_qwen_vision_utils()
    text = apply_chat_template(processor, messages)
    image_inputs, video_inputs = process_vision_info(messages)
    batch = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    return move_to_device(batch, device)


def tokenizer_from_processor(processor):
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise AttributeError("Processor does not expose a tokenizer")
    return tokenizer


@torch.no_grad()
def generate_completion(model, processor, messages: list[dict[str, Any]], args, device: torch.device) -> torch.Tensor:
    inputs = encode_prompt(processor, messages, device, args.backend)
    input_len = int(inputs["input_ids"].shape[1])
    output = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.temperature > 0,
        pad_token_id=tokenizer_from_processor(processor).pad_token_id,
        eos_token_id=tokenizer_from_processor(processor).eos_token_id,
        use_cache=True,
    )
    return output[0, input_len:].detach()


def completion_from_item(item: dict[str, Any], processor, device: torch.device) -> torch.Tensor | None:
    tokenizer = tokenizer_from_processor(processor)
    for key in ("completion", "response", "rationale", "target"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return tokenizer(value.strip(), return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
    ans = answer_text(item)
    if ans:
        text = f"Final answer: {ans}"
        return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
    return None


@torch.no_grad()
def logits_for_completion(
    model,
    processor,
    messages: list[dict[str, Any]],
    completion_ids: torch.Tensor,
    device: torch.device,
    max_prompt_length: int,
) -> torch.Tensor:
    inputs = encode_prompt(processor, messages, device, args.backend)
    prompt_ids = inputs["input_ids"]
    prompt_attn = inputs.get("attention_mask", torch.ones_like(prompt_ids))
    if prompt_ids.shape[1] > max_prompt_length:
        prompt_ids = prompt_ids[:, -max_prompt_length:]
        prompt_attn = prompt_attn[:, -max_prompt_length:]

    comp = completion_ids.unsqueeze(0).to(device)
    comp_attn = torch.ones_like(comp, device=device)
    full_ids = torch.cat([prompt_ids, comp], dim=1)
    full_attn = torch.cat([prompt_attn, comp_attn], dim=1)

    model_inputs = dict(inputs)
    model_inputs["input_ids"] = full_ids
    model_inputs["attention_mask"] = full_attn
    output = model(**model_inputs)
    start = prompt_ids.shape[1] - 1
    end = start + comp.shape[1]
    return output.logits[:, start:end, :][0]


def logprobs_at_tokens(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(1, token_ids.to(logits.device).unsqueeze(1)).squeeze(1).detach().cpu()


def decode_token(tokenizer, token_id: int) -> str:
    try:
        text = tokenizer.decode([token_id], skip_special_tokens=False)
    except Exception:
        text = tokenizer.convert_ids_to_tokens([token_id])[0]
    return text


def normalize_token_text(text: str) -> str:
    return text.strip().lower().strip(".,:;()[]{}<>\"'")


def classify_chart_token(token: str, token_id: int, eos_id: int | None, terms: set[str]) -> str:
    stripped = token.strip()
    norm = normalize_token_text(stripped)
    if eos_id is not None and token_id == eos_id:
        return "eos"
    if not stripped:
        return "whitespace"
    if "final answer" in norm or norm in {"final", "answer", ":", "<answer>"}:
        return "answer_marker"
    if stripped in {"{", "}", "\\", "$", "```", "|"} or norm in {"</s>", "<|endoftext|>"}:
        return "format_artifact"
    if re.fullmatch(r"[-+]?\d+(?:[.,]\d+)*(?:\.\d+)?%?", norm):
        return "numeric_value"
    if norm in DEFAULT_UNIT_TERMS:
        return "unit"
    if norm in DEFAULT_OPERATOR_TERMS or any(ch in stripped for ch in "+-*/=<>"):
        return "comparison_operator"
    if norm in DEFAULT_VISUAL_TERMS:
        return "visual_attribute"
    if norm in terms:
        return "axis_or_legend_label"
    if norm.isalpha() and len(norm) > 1:
        return "chart_entity" if norm in terms else "language_scaffold"
    return "other"


def top_rows(rows: list[dict[str, Any]], metric: str, k: int) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: float(row.get(metric, 0.0)), reverse=True)[: min(k, len(rows))]


def share(counts: Counter, keys: set[str]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return sum(counts[key] for key in keys) / total


def write_report(path: Path, records: list[dict[str, Any]], args) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["sample_idx"])].append(rec)

    metrics = ["evidence_gap", "image_gap", "signed_evidence_gap"]
    counts_by_metric: dict[str, Counter] = {}
    for metric in metrics:
        counts = Counter()
        for rows in grouped.values():
            for row in top_rows(rows, metric, args.top_k):
                counts[row.get("token_type", "unknown")] += 1
        counts_by_metric[metric] = counts

    lines = [
        "# ChartQA Evidence-Gap Diagnostic Report",
        "",
        f"- samples: {len(grouped)}",
        f"- token rows: {len(records)}",
        f"- top_k per sample: {args.top_k}",
        f"- completion_source: `{args.completion_source}`",
        "",
        "## Top-K Shares",
        "",
        "| metric | useful evidence share | artifact share | top token types |",
        "|---|---:|---:|---|",
    ]
    for metric in metrics:
        counts = counts_by_metric[metric]
        top_types = ", ".join(f"{key}:{value}" for key, value in counts.most_common(8))
        lines.append(
            f"| {metric} | {share(counts, USEFUL_TYPES):.1%} | "
            f"{share(counts, ARTIFACT_TYPES):.1%} | {top_types} |"
        )

    lines.extend([
        "",
        "## Qualitative Examples",
        "",
    ])
    for sample_idx, rows in list(grouped.items())[: args.report_examples]:
        first = rows[0]
        lines.extend([
            f"### Sample {sample_idx}",
            "",
            f"- image: `{first.get('image_path', '')}`",
            f"- question: {first.get('question', '')}",
            f"- gold answer: `{first.get('answer', '')}`",
            f"- evidence preview: {first.get('evidence_preview', '')}",
            "",
            "| rank | pos | token | type | evidence_gap | signed | image_gap |",
            "|---:|---:|---|---|---:|---:|---:|",
        ])
        for rank, row in enumerate(top_rows(rows, "evidence_gap", args.top_k), start=1):
            token = str(row.get("token", "")).replace("|", "\\|").replace("\n", "\\n")
            lines.append(
                f"| {rank} | {int(row.get('token_pos', -1))} | `{token}` | "
                f"{row.get('token_type', 'unknown')} | "
                f"{float(row.get('evidence_gap', 0.0)):.4f} | "
                f"{float(row.get('signed_evidence_gap', 0.0)):.4f} | "
                f"{float(row.get('image_gap', 0.0)):.4f} |"
            )
        lines.append("")

    decision = "PROMOTE_TO_200_STEP_DENSE_VS_MPGTM"
    reasons = []
    evidence_counts = counts_by_metric["evidence_gap"]
    useful = share(evidence_counts, USEFUL_TYPES)
    artifact = share(evidence_counts, ARTIFACT_TYPES)
    if useful < args.min_useful_share:
        decision = "DO_NOT_TRAIN_YET"
        reasons.append(f"useful evidence share {useful:.1%} < threshold {args.min_useful_share:.1%}")
    else:
        reasons.append(f"useful evidence share {useful:.1%} >= threshold {args.min_useful_share:.1%}")
    if artifact > args.max_artifact_share:
        decision = "DO_NOT_TRAIN_YET"
        reasons.append(f"artifact share {artifact:.1%} > threshold {args.max_artifact_share:.1%}")
    else:
        reasons.append(f"artifact share {artifact:.1%} <= threshold {args.max_artifact_share:.1%}")

    lines.extend([
        "## Gate Decision",
        "",
        f"- verdict: **{decision}**",
        *[f"- {reason}" for reason in reasons],
        "",
        "If promoted, run a matched 200-step comparison between dense evidence OPSD and M-PGTM floor/schedule on the same ChartQA subset.",
        "",
    ])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def load_model_and_processor(args, device: torch.device):
    from transformers import AutoProcessor

    if args.backend == "qwen":
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration
            model_cls = Qwen2_5_VLForConditionalGeneration
        except ImportError:
            from transformers import AutoModelForVision2Seq
            model_cls = AutoModelForVision2Seq
    else:
        from transformers import AutoModelForVision2Seq
        model_cls = AutoModelForVision2Seq

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    tokenizer = tokenizer_from_processor(processor)
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.type == "cuda" and args.dtype == "bf16" else None
    if dtype is None:
        dtype = torch.float16 if device.type == "cuda" and args.dtype == "fp16" else torch.float32

    model = model_cls.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=None,
    ).to(device)
    model.eval()
    return model, processor


def run(args) -> None:
    data_path = Path(args.data_path)
    image_root = Path(args.image_root)
    evidence_map = load_evidence(Path(args.evidence_path)) if args.evidence_path else {}

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, processor = load_model_and_processor(args, device)
    tokenizer = tokenizer_from_processor(processor)

    rows = load_rows(data_path, args.num_samples)
    out_records: list[dict[str, Any]] = []
    skipped = Counter()

    for sample_pos, item in enumerate(rows):
        try:
            question = question_text(item)
            answer = answer_text(item)
            image_path = locate_image(item, image_root)
            evidence = evidence_text(item, evidence_map)
            if not evidence and not args.allow_missing_evidence:
                skipped["missing_evidence"] += 1
                continue

            student_messages = build_messages(question, image_path, None, "student")
            evidence_messages = build_messages(question, image_path, evidence, "evidence")
            text_messages = build_messages(question, None, None, "text_only")

            if args.completion_source == "generate":
                completion_ids = generate_completion(model, processor, student_messages, args, device)
            else:
                completion_ids = completion_from_item(item, processor, device)
                if completion_ids is None:
                    completion_ids = generate_completion(model, processor, student_messages, args, device)
            completion_ids = completion_ids[: args.max_completion_tokens].to(device)
            if completion_ids.numel() == 0:
                skipped["empty_completion"] += 1
                continue

            logits_student = logits_for_completion(
                model, processor, student_messages, completion_ids, device, args.max_prompt_length
            )
            logits_evidence = logits_for_completion(
                model, processor, evidence_messages, completion_ids, device, args.max_prompt_length
            )
            logits_text = logits_for_completion(
                model, processor, text_messages, completion_ids, device, args.max_prompt_length
            )

            lp_student = logprobs_at_tokens(logits_student, completion_ids)
            lp_evidence = logprobs_at_tokens(logits_evidence, completion_ids)
            lp_text = logprobs_at_tokens(logits_text, completion_ids)
            signed_evidence_gap = lp_evidence - lp_student
            evidence_gap = signed_evidence_gap.abs()
            image_gap = (lp_student - lp_text).abs()
            terms = evidence_terms(evidence, question)

            for token_pos, token_id in enumerate(completion_ids.detach().cpu().tolist()):
                token = decode_token(tokenizer, int(token_id))
                out_records.append({
                    "sample_idx": item.get("id", item.get("qid", item.get("_row_idx", sample_pos))),
                    "sample_pos": sample_pos,
                    "token_pos": token_pos,
                    "token_id": int(token_id),
                    "token": token,
                    "token_type": classify_chart_token(token, int(token_id), tokenizer.eos_token_id, terms),
                    "evidence_gap": float(evidence_gap[token_pos]),
                    "signed_evidence_gap": float(signed_evidence_gap[token_pos]),
                    "image_gap": float(image_gap[token_pos]),
                    "lp_student": float(lp_student[token_pos]),
                    "lp_evidence": float(lp_evidence[token_pos]),
                    "lp_text_only": float(lp_text[token_pos]),
                    "question": question,
                    "answer": answer,
                    "image_path": str(image_path),
                    "evidence_preview": evidence[: args.evidence_preview_chars].replace("\n", " "),
                })
        except Exception as exc:
            skipped[type(exc).__name__] += 1
            if args.strict:
                raise
            print(f"[warn] skipped row {item.get('_row_idx', sample_pos)}: {type(exc).__name__}: {exc}")

    if not out_records:
        raise RuntimeError(f"No token records produced. Skipped counts: {dict(skipped)}")

    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write_report(Path(args.report_md), out_records, args)
    print(f"Wrote {len(out_records)} token rows to {output_jsonl}")
    print(f"Wrote report to {args.report_md}")
    if skipped:
        print(f"Skipped rows: {dict(skipped)}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True, help="Local path or HF id for Qwen2.5-VL-like model")
    p.add_argument("--data_path", required=True, help="ChartQA JSON/JSONL/CSV annotation file")
    p.add_argument("--image_root", required=True, help="Directory containing chart images")
    p.add_argument("--evidence_path", default="", help="Optional JSON/JSONL/CSV with table/OCR/annotation evidence")
    p.add_argument("--num_samples", type=int, default=64)
    p.add_argument("--completion_source", choices=["generate", "target"], default="target")
    p.add_argument("--max_new_tokens", type=int, default=96)
    p.add_argument("--max_completion_tokens", type=int, default=128)
    p.add_argument("--max_prompt_length", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--report_examples", type=int, default=8)
    p.add_argument("--min_useful_share", type=float, default=0.25)
    p.add_argument("--max_artifact_share", type=float, default=0.10)
    p.add_argument("--min_pixels", type=int, default=256 * 28 * 28)
    p.add_argument("--max_pixels", type=int, default=768 * 28 * 28)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--backend", choices=["generic", "qwen"], default="generic")
    p.add_argument("--allow_missing_evidence", action="store_true")
    p.add_argument("--evidence_preview_chars", type=int, default=220)
    p.add_argument("--output_jsonl", default="data/diagnostics/chartqa_evidence_gap_64.jsonl")
    p.add_argument("--report_md", default="to_human/chartqa_evidence_gap_report.md")
    p.add_argument("--device", default=None)
    p.add_argument("--strict", action="store_true", help="Raise on the first bad row instead of skipping")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
