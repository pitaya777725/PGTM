"""
On-Policy Self-Distillation (OPSD) training on NuminaMath data.

Core idea (from siyan-zhao/OPSD):
  Each training step:
    1. Student generates on-policy completion from [question] prompt
    2. Teacher forward on [question + expert_cot + completion] (privileged context)
    3. Student forward on [question + completion]
    4. JSD loss on completion tokens: match student distribution to teacher's

Why this fixes offline SD failures (SELFDISTILL.md §12):
  - No train/test distribution mismatch: student always generates from the same
    clean prompt it will see at evaluation time
  - JSD loss is token-level distribution matching, not NLL → no "lazy correct" collapse
  - Teacher's privileged context (expert CoT) provides soft supervisory signal
    without ever appearing in the student's input

Usage:
    accelerate launch --config_file configs/opsd_accelerate.yaml train_opsd.py [args]
    OR (single GPU, no config needed):
    python train_opsd.py [args]

Requirements (verl conda env):
    torch, transformers, accelerate, peft, datasets
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from torch.utils.data import DataLoader, Sampler, Dataset as TorchDataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


# =============================================================================
# Prompt templates — must match z_guided's math_evaluation qwen-boxed format
# =============================================================================

STUDENT_PROMPT = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)

TEACHER_TRANSITION = (
    "\n\nThe reference answer above is provided for context. "
    "Now solve this problem step by step using your own reasoning. "
    "Do not simply repeat the reference — think it through independently. "
    "Put your final answer within \\boxed{{}}."
)


# =============================================================================
# JSD Loss (self-contained, no external dep)
# =============================================================================

def generalized_jsd_loss(
    student_logits: torch.Tensor,   # (B, T, V)
    teacher_logits: torch.Tensor,   # (B, T, V)
    labels: torch.Tensor | None = None,  # (B, T), -100 for mask
    beta: float = 0.5,
    temperature: float = 1.0,
    token_clip: float | None = None,
) -> torch.Tensor:
    """
    Generalized Jensen-Shannon Divergence.
      beta=0   → forward KL:  KL(teacher || student)
      beta=0.5 → standard JSD (symmetric)
      beta=1   → reverse KL:  KL(student || teacher)

    token_clip: per-token KL clip (OPSD §5.4). Style tokens like 'wait'/'think'
    can have 6-15× higher KL than math tokens, dominating the gradient.
    Clipping to 0.05 stabilizes training significantly on Qwen models.
    """
    s = student_logits / temperature
    t = teacher_logits / temperature
    s_log = F.log_softmax(s, dim=-1)   # (B, T, V)
    t_log = F.log_softmax(t, dim=-1)   # (B, T, V)

    if beta == 0.0:
        # Forward KL: KL(teacher || student) = sum_v p_t * (log p_t - log p_s)
        div = F.kl_div(s_log, t_log, reduction="none", log_target=True).sum(-1)
    elif beta == 1.0:
        # Reverse KL: KL(student || teacher)
        div = F.kl_div(t_log, s_log, reduction="none", log_target=True).sum(-1)
    else:
        b = torch.tensor(beta, dtype=s_log.dtype, device=s_log.device)
        mix = torch.logaddexp(s_log + torch.log1p(-b), t_log + torch.log(b))
        kl_t = F.kl_div(mix, t_log, reduction="none", log_target=True).sum(-1)
        kl_s = F.kl_div(mix, s_log, reduction="none", log_target=True).sum(-1)
        div = b * kl_t + (1.0 - b) * kl_s        # (B, T)

    # Per-token clipping (must clip *before* masking to avoid denominator shrinkage)
    if token_clip is not None:
        div = div.clamp(max=token_clip)

    # Mask prompt / padding tokens
    if labels is not None:
        mask = labels != -100
        n_tokens = mask.sum().float().clamp(min=1)
        return div[mask].sum() / n_tokens

    return div.mean()


# =============================================================================
# Data collator
# =============================================================================

class NuminaOPSDCollator:
    """
    Builds tokenized student and teacher prompt tensors for each batch.

    Student prompt: question in z_guided eval format (matches math_evaluation)
    Teacher prompt: question + expert_cot + transition (privileged context)

    The actual completions are generated during training_step and appended.
    """

    def __init__(
        self,
        tokenizer,
        max_prompt_length: int = 1024,
        include_control_prompts: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.include_control_prompts = include_control_prompts
        self.tokenizer.padding_side = "right"

    def _build_student_text(self, question: str) -> str:
        user_msg = STUDENT_PROMPT.format(question=question)
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _build_teacher_text(self, question: str, ground_truth: str | None, expert_cot: str | None) -> str:
        gt_text = (ground_truth or "").strip()
        cot_text = (expert_cot or "").strip()

        if gt_text:
            reference = gt_text
            label = "Reference answer"
        elif cot_text:
            reference = cot_text
            label = "Reference solution"
        else:
            reference = (
                "No reference answer is available for this problem. "
                "Solve it from scratch using your own reasoning."
            )
            label = "Reference answer"

        user_msg = (
            f"{question}\n\n"
            f"{label}:\n"
            f"=== Begin ===\n{reference}\n=== End ==={TEACHER_TRANSITION}"
        )
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _reference_text(self, ground_truth: str | None, expert_cot: str | None) -> tuple[str, str]:
        gt_text = (ground_truth or "").strip()
        cot_text = (expert_cot or "").strip()
        if gt_text:
            return "Reference answer", gt_text
        if cot_text:
            return "Reference solution", cot_text
        return "Reference answer", "No reference answer is available."

    def _build_reference_only_text(self, ground_truth: str | None, expert_cot: str | None) -> str:
        label, reference = self._reference_text(ground_truth, expert_cot)
        user_msg = (
            f"{label}:\n"
            f"=== Begin ===\n{reference}\n=== End ===\n\n"
            "Use the reference above as context and continue with a step-by-step "
            "solution style. Put the final answer within \\boxed{}."
        )
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _build_empty_control_text(self) -> str:
        return self.tokenizer.apply_chat_template(
            [{
                "role": "user",
                "content": "Solve the problem step by step and put the final answer within \\boxed{}.",
            }],
            tokenize=False,
            add_generation_prompt=True,
        )

    def __call__(self, features: list[dict]) -> dict:
        student_texts = [self._build_student_text(f["question"]) for f in features]
        teacher_texts = [
            self._build_teacher_text(
                f["question"],
                f.get("ground_truth", ""),
                f.get("expert_cot", ""),
            )
            for f in features
        ]
        # Blind teacher prompt is identical to student prompt for PGTM gap calculation
        blind_teacher_texts = student_texts

        def _tokenize_batch(texts):
            raw = self.tokenizer(
                texts, padding=False, truncation=True,
                max_length=self.max_prompt_length,
            )
            lengths = [len(ids) for ids in raw["input_ids"]]
            enc = self.tokenizer(
                texts, padding="max_length", truncation=True,
                max_length=max(lengths), return_tensors="pt",
            )
            return enc["input_ids"], enc["attention_mask"], lengths

        s_ids, s_mask, s_lens = _tokenize_batch(student_texts)
        t_ids, t_mask, t_lens = _tokenize_batch(teacher_texts)
        b_ids, b_mask, b_lens = _tokenize_batch(blind_teacher_texts)
        pass_rates = []
        for f in features:
            try:
                pass_rates.append(float(f.get("pass_rate", float("nan"))))
            except (TypeError, ValueError):
                pass_rates.append(float("nan"))

        batch = {
            "student_prompts": s_ids,           # (B, S_max)
            "student_attn_mask": s_mask,
            "student_prompt_lengths": torch.tensor(s_lens),  # (B,) actual lengths
            "teacher_prompts": t_ids,           # (B, T_max)
            "teacher_attn_mask": t_mask,
            "teacher_prompt_lengths": torch.tensor(t_lens),
            "blind_teacher_prompts": b_ids,     # (B, B_max) - same as student
            "blind_teacher_attn_mask": b_mask,
            "blind_teacher_prompt_lengths": torch.tensor(b_lens),
            "pass_rates": torch.tensor(pass_rates, dtype=torch.float32),
        }

        if self.include_control_prompts:
            reference_only_texts = [
                self._build_reference_only_text(
                    f.get("ground_truth", ""),
                    f.get("expert_cot", ""),
                )
                for f in features
            ]
            empty_control_texts = [self._build_empty_control_text() for _ in features]
            r_ids, r_mask, r_lens = _tokenize_batch(reference_only_texts)
            e_ids, e_mask, e_lens = _tokenize_batch(empty_control_texts)
            batch.update({
                "reference_only_prompts": r_ids,
                "reference_only_attn_mask": r_mask,
                "reference_only_prompt_lengths": torch.tensor(r_lens),
                "empty_control_prompts": e_ids,
                "empty_control_attn_mask": e_mask,
                "empty_control_prompt_lengths": torch.tensor(e_lens),
            })

        return batch


# =============================================================================
# Curriculum dataset & sampler utilities
# =============================================================================


@dataclass
class CurriculumStage:
    easy_ratio: float
    medium_ratio: float
    hard_ratio: float
    steps: int | None = None

    def normalized(self) -> Dict[str, float]:
        total = self.easy_ratio + self.medium_ratio + self.hard_ratio
        if total <= 0:
            raise ValueError("CurriculumStage ratios must sum to > 0")
        return {
            "easy": self.easy_ratio / total,
            "medium": self.medium_ratio / total,
            "hard": self.hard_ratio / total,
        }


class CurriculumDataset(TorchDataset):
    """Wraps prompt records and attaches difficulty buckets (if available)."""

    def __init__(self, records: list[dict], difficulty: pd.DataFrame | None = None):
        self.records: list[dict] = []
        self.bucket_indices: Dict[str, list[int]] = {
            "easy": [],
            "medium": [],
            "hard": [],
        }

        lookup: Dict[int, dict] = {}
        if difficulty is not None and not difficulty.empty:
            required_cols = {"idx", "difficulty_bucket"}
            if not required_cols.issubset(set(difficulty.columns)):
                raise ValueError(
                    f"Difficulty table missing required columns {required_cols}"
                )
            for row in difficulty.itertuples(index=False):
                idx = getattr(row, "idx")
                lookup[idx] = {
                    "difficulty_bucket": getattr(row, "difficulty_bucket", "unknown"),
                    "pass_rate": getattr(row, "pass_rate", float("nan")),
                }

        for i, item in enumerate(records):
            rec = dict(item)
            info = lookup.get(rec.get("idx"), {})
            bucket = info.get("difficulty_bucket", "unknown")
            pass_rate = info.get("pass_rate", float("nan"))
            rec["difficulty_bucket"] = bucket
            rec["pass_rate"] = pass_rate
            self.records.append(rec)
            if bucket in self.bucket_indices:
                self.bucket_indices[bucket].append(i)

        self.has_curriculum = any(len(v) > 0 for v in self.bucket_indices.values())

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return dict(self.records[idx])


class CurriculumBatchSampler(Sampler[list[int]]):
    """Batch sampler enforcing curriculum ratios across stages."""

    def __init__(
        self,
        dataset: CurriculumDataset,
        stages: list[CurriculumStage],
        batch_size: int,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.stages = stages
        self.batch_size = batch_size
        self.seed = seed
        self.total_batches = sum(stage.steps or 0 for stage in stages)

    def __len__(self) -> int:
        return self.total_batches

    def __iter__(self):
        rng = random.Random(self.seed)
        bucket_indices = {
            name: self.dataset.bucket_indices.get(name, []).copy()
            for name in ("easy", "medium", "hard")
        }
        available = [
            name for name, idxs in bucket_indices.items() if len(idxs) > 0
        ] or [None]

        for stage_idx, stage in enumerate(self.stages):
            steps = stage.steps or 0
            if steps <= 0:
                continue
            ratios = stage.normalized()
            stage_rng = random.Random(rng.randint(0, 1 << 32))

            for _ in range(steps):
                counts = {}
                base_total = 0
                for bucket in ("easy", "medium", "hard"):
                    count = int(ratios.get(bucket, 0.0) * self.batch_size)
                    counts[bucket] = count
                    base_total += count

                remainder = self.batch_size - base_total
                order = [b for b, _ in sorted(ratios.items(), key=lambda x: x[1], reverse=True)]
                order = [b for b in order if ratios.get(b, 0.0) > 0] or [available[0]]
                idx = 0
                while remainder > 0 and order:
                    bucket = order[idx % len(order)]
                    counts[bucket] = counts.get(bucket, 0) + 1
                    remainder -= 1
                    idx += 1

                batch = []
                spill = 0
                for bucket in ("easy", "medium", "hard"):
                    need = counts.get(bucket, 0)
                    if need <= 0:
                        continue
                    indices = bucket_indices.get(bucket, [])
                    if indices:
                        batch.extend(stage_rng.choices(indices, k=need))
                    else:
                        spill += need

                if spill > 0:
                    fallback_pool = [
                        idx for name in ("easy", "medium", "hard")
                        for idx in bucket_indices.get(name, [])
                    ]
                    if not fallback_pool:
                        fallback_pool = list(range(len(self.dataset)))
                    batch.extend(stage_rng.choices(fallback_pool, k=spill))

                if len(batch) < self.batch_size:
                    fallback_pool = list(range(len(self.dataset)))
                    batch.extend(stage_rng.choices(
                        fallback_pool, k=self.batch_size - len(batch)
                    ))
                elif len(batch) > self.batch_size:
                    stage_rng.shuffle(batch)
                    batch = batch[:self.batch_size]

                yield batch
# =============================================================================
# Data loading
# =============================================================================

def load_numina_jsonl(path: str) -> list[dict]:
    """Load selfdistill_hint_prompts_*.jsonl → list of prompt records."""
    records: list[dict] = []
    with open(path) as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rec = {
                "idx": item.get("idx", line_idx),
                "question": item["question"],
                "expert_cot": item["expert_cot"],
                "ground_truth": item.get("ground_truth", ""),
                "source": item.get("source", "numina"),
            }
            records.append(rec)
    print(f"  Loaded {len(records)} records from {path}")
    return records


# =============================================================================
# Training utilities
# =============================================================================

@torch.no_grad()
def generate_completions(model, student_prompts, student_attn_mask,
                         student_prompt_lengths, args, tokenizer):
    """
    Generate on-policy student completions from student prompts.

    Generates one example at a time (using actual prompt length, no right-padding)
    to avoid Flash Attention's batched-generation + right-padding constraint.
    Returns: completion token ids (B, max_comp_len), right-padded with pad_token_id.
    """
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    device = student_prompts.device
    all_completions = []

    for i in range(student_prompts.shape[0]):
        actual_len = student_prompt_lengths[i].item()
        prompt_ids = student_prompts[i, :actual_len].unsqueeze(0)   # (1, L)
        prompt_mask = student_attn_mask[i, :actual_len].unsqueeze(0)

        output = model.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            max_new_tokens=args.max_completion_length,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            do_sample=True,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        all_completions.append(output[0, actual_len:])   # completion tokens only

    # Right-pad completions to batch max length
    max_comp_len = max(c.shape[0] for c in all_completions)
    comp_ids = torch.full((len(all_completions), max_comp_len), pad_id,
                          dtype=torch.long, device=device)
    for i, c in enumerate(all_completions):
        comp_ids[i, :c.shape[0]] = c
    return comp_ids


from ecsd.pgtm_v2 import (
    compute_gap_frontier_sample_weights,
    fire_opd_loss,
    pgtm_loss_v2,
    purified_opsd_loss,
    antisigned_loss,
)
from ecsd.pgtm_utils import pgtm_loss


def scheduled_pgtm_weights(args, global_step: int | None, total_steps: int | None) -> tuple[float, float]:
    """Return (pgtm_weight, jsd_weight) for the current optimizer step."""
    base_pgtm = float(getattr(args, "pgtm_weight", 1.0))
    base_jsd = float(getattr(args, "pgtm_weight_jsd", 0.0))
    schedule = getattr(args, "pgtm_schedule", "none")
    if schedule == "none":
        return base_pgtm, base_jsd

    if global_step is None:
        step = 0
    else:
        step = max(0, int(global_step) + 1)
    horizon = int(getattr(args, "pgtm_schedule_steps", 0) or (total_steps or 1))
    horizon = max(1, horizon)
    progress = min(1.0, step / horizon)

    start = getattr(args, "pgtm_weight_start", None)
    start = base_pgtm if start is None else float(start)
    end = float(getattr(args, "pgtm_weight_end", 0.0))

    if schedule == "linear_decay":
        pgtm_weight = start + (end - start) * progress
    elif schedule == "cosine_decay":
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        pgtm_weight = end + (start - end) * cosine
    elif schedule == "early_then_off":
        pgtm_weight = start if progress < 1.0 else end
    elif schedule == "linear_warmup":
        pgtm_weight = start + (end - start) * progress
    else:
        raise ValueError(f"Unknown PGTM schedule: {schedule}")

    return max(0.0, float(pgtm_weight)), base_jsd


def build_pgtm_artifact_token_ids(tokenizer, gate: str):
    """Build a conservative token-id taxonomy for PGTM artifact gating."""
    if gate == "none":
        return None

    template_tokens = [
        " ",
        "\t",
        "\n",
        "\n\n",
        "\\boxed",
        "\\boxed{",
        "boxed",
        "{",
        "}",
        "####",
        "```",
        "```python",
    ]
    format_tokens = template_tokens + [
        ".",
        ",",
        ":",
        ";",
        "[",
        "]",
        "(",
        ")",
    ]
    candidates = template_tokens if gate == "template" else format_tokens
    token_ids = set()

    for text in candidates:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        token_ids.update(int(token_id) for token_id in encoded)

    for token_id in (tokenizer.eos_token_id, tokenizer.pad_token_id):
        if token_id is not None:
            token_ids.add(int(token_id))

    if not token_ids:
        return None
    return sorted(token_ids)


def compute_paced_sample_weights(
    pass_rates: torch.Tensor,
    alpha: float = 0.5,
    beta: float = 0.5,
    eps: float = 0.05,
    norm: str = "none",
    missing: str = "one",
) -> torch.Tensor:
    """Compute PACED-style sample weights from pass rates."""
    if missing not in ("one", "error"):
        raise ValueError(f"Unknown PACED missing policy: {missing}")
    weights_dtype = pass_rates.dtype
    pass_rates = pass_rates.float()
    finite = torch.isfinite(pass_rates)
    if not finite.all():
        if missing == "error":
            raise ValueError(
                "PACED sample weighting requires finite pass_rate values. "
                "Pass --difficulty_path with a pass_rate column or disable "
                "--pgtm_sample_weighting paced."
            )
        pass_rates = torch.where(finite, pass_rates, torch.full_like(pass_rates, 0.5))

    p_rate = pass_rates.clamp(0.0, 1.0)
    weights = (p_rate + float(eps)).pow(float(alpha))
    weights = weights * (1.0 - p_rate + float(eps)).pow(float(beta))
    if not finite.all() and missing == "one":
        weights = torch.where(finite, weights, torch.ones_like(weights))

    if norm == "batch_mean":
        weights = weights / weights.mean().clamp(min=1e-6)
    elif norm != "none":
        raise ValueError(f"Unknown PACED sample weight norm: {norm}")

    return weights.to(dtype=weights_dtype)


def _tensor_stats(values: torch.Tensor, prefix: str) -> dict:
    """Return compact scalar stats for a 1D diagnostic tensor."""
    if values.numel() == 0:
        return {}
    values = values.detach().float().reshape(-1)
    qs = torch.quantile(
        values,
        torch.tensor([0.0, 0.1, 0.5, 0.9, 0.95, 1.0], device=values.device),
    )
    return {
        f"{prefix}_mean": float(values.mean().item()),
        f"{prefix}_std": float(values.std(unbiased=False).item()) if values.numel() > 1 else 0.0,
        f"{prefix}_min": float(qs[0].item()),
        f"{prefix}_p10": float(qs[1].item()),
        f"{prefix}_p50": float(qs[2].item()),
        f"{prefix}_p90": float(qs[3].item()),
        f"{prefix}_p95": float(qs[4].item()),
        f"{prefix}_max": float(qs[5].item()),
    }


def _ess_ratio(values: torch.Tensor) -> float | None:
    """Effective sample size divided by N for non-negative weights."""
    if values.numel() == 0:
        return None
    values = values.detach().float().reshape(-1)
    denom = values.pow(2).sum().clamp(min=1e-12)
    ess = values.sum().pow(2) / denom
    return float((ess / max(values.numel(), 1)).item())


def summarize_pgtm_training_diagnostics(
    gaps: torch.Tensor | None,
    token_weights: torch.Tensor | None,
    labels: torch.Tensor,
    comp_ids: torch.Tensor,
    sample_weights: torch.Tensor | None,
    pad_id: int | None,
) -> dict:
    """Summarize PGTM batch diagnostics without keeping graph tensors alive."""
    if gaps is None or token_weights is None:
        return {}

    mask = labels != -100
    valid = mask.to(dtype=token_weights.dtype)
    token_count = valid.sum(dim=-1).clamp(min=1.0)
    gap_mass = (gaps.detach() * valid).sum(dim=-1) / token_count
    weight_mass = (token_weights.detach() * valid).sum(dim=-1) / token_count
    valid_gaps = gaps.detach()[mask]
    valid_weights = token_weights.detach()[mask]

    if sample_weights is None:
        sample_weights = torch.ones_like(gap_mass)
    sample_weights = sample_weights.detach().to(device=gap_mass.device, dtype=gap_mass.dtype)

    if pad_id is None:
        completion_lengths = torch.full_like(gap_mass, comp_ids.shape[1], dtype=torch.float)
    else:
        completion_lengths = (comp_ids != pad_id).sum(dim=-1).float()

    stats = {
        "batch_size": int(labels.shape[0]),
        "valid_tokens": int(mask.sum().item()),
        "avg_completion_length": float(completion_lengths.mean().item()),
        "token_weight_ess_ratio": _ess_ratio(valid_weights),
        "sample_weight_ess_ratio": _ess_ratio(sample_weights),
    }
    stats.update(_tensor_stats(gap_mass, "gap_mass"))
    stats.update(_tensor_stats(weight_mass, "token_weight_mass"))
    stats.update(_tensor_stats(valid_gaps, "token_gap"))
    stats.update(_tensor_stats(valid_weights, "token_weight"))
    stats.update(_tensor_stats(sample_weights, "sample_weight"))
    return stats


def merge_diagnostic_summaries(items: list[dict]) -> dict:
    """Average scalar diagnostics across gradient-accumulation micro-batches."""
    items = [item for item in items if item]
    if not items:
        return {}
    keys = sorted({key for item in items for key in item})
    merged = {"micro_batches": len(items)}
    for key in keys:
        vals = [item[key] for item in items if item.get(key) is not None]
        if not vals:
            continue
        if key in {"batch_size", "valid_tokens"}:
            merged[key] = int(sum(vals))
        else:
            merged[key] = float(sum(float(v) for v in vals) / len(vals))
    return merged


def append_jsonl(path: str, row: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def opsd_training_step(
    model,
    batch,
    args,
    tokenizer,
    accelerator,
    global_step: int | None = None,
    total_steps: int | None = None,
    return_diagnostics: bool = False,
):
    """
    Full OPSD training step (with optional PGTM support):
      1. Generate student on-policy completion (no grad)
      2. Student forward on [student_prompt + completion]
      3. Teacher-without-hint (blind) forward on [blind_prompt + completion] (no grad)
      4. Teacher-with-hint forward on [teacher_prompt + completion] (no grad)
      5. Compute JSD or PGTM loss on completion tokens
    """
    # ── Phase 1: On-policy generation (no grad) ──────────────────────────────
    model.eval()
    unwrapped = accelerator.unwrap_model(model)
    with torch.no_grad():
        comp_ids = generate_completions(
            unwrapped,
            batch["student_prompts"],
            batch["student_attn_mask"],
            batch["student_prompt_lengths"],
            args,
            tokenizer,
        )
    model.train()

    B, comp_len = comp_ids.shape
    pad_id = tokenizer.pad_token_id

    # ── Phase 2: Build full sequences ──────────────────────────────────────
    s_prompt = batch["student_prompts"]   # (B, S)
    t_prompt = batch["teacher_prompts"]   # (B, T)
    b_prompt = batch.get("blind_teacher_prompts", s_prompt) # (B, B)
    pgtm_gap_metric = getattr(args, 'pgtm_gap_metric', 'abs_kl')
    pgtm_loss_type = getattr(args, 'pgtm_loss_type', 'pgtm')
    needs_control_teacher = (
        getattr(args, 'use_purified_opsd', False)
        or (
            getattr(args, 'pgtm_v2', False)
            and pgtm_loss_type in ('pgtm', 'combined', 'jsd_gap_scale')
            and pgtm_gap_metric in ('purified_subtract', 'question_conditioned')
        )
    )

    # [student_prompt | completion]
    s_full = torch.cat([s_prompt, comp_ids], dim=1)
    s_attn = (s_full != pad_id).long() if pad_id is not None else torch.ones_like(s_full)

    # [teacher_prompt | completion]
    t_full = torch.cat([t_prompt, comp_ids], dim=1)
    t_attn = (t_full != pad_id).long() if pad_id is not None else torch.ones_like(t_full)

    # [blind_teacher_prompt | completion]
    b_full = torch.cat([b_prompt, comp_ids], dim=1)
    b_attn = (b_full != pad_id).long() if pad_id is not None else torch.ones_like(b_full)

    if needs_control_teacher:
        r_prompt = batch["reference_only_prompts"]
        e_prompt = batch["empty_control_prompts"]
        r_full = torch.cat([r_prompt, comp_ids], dim=1)
        e_full = torch.cat([e_prompt, comp_ids], dim=1)
        r_attn = (r_full != pad_id).long() if pad_id is not None else torch.ones_like(r_full)
        e_attn = (e_full != pad_id).long() if pad_id is not None else torch.ones_like(e_full)

    # Labels: -100 for prompt + padding, actual ids for completion
    labels = s_full.clone()
    labels[:, :s_prompt.shape[1]] = -100    # mask prompt
    if pad_id is not None:
        labels[labels == pad_id] = -100

    # ── Phase 3: Student forward (with gradient) ───────────────────────────
    s_out = model(input_ids=s_full, attention_mask=s_attn)
    # logits[i] predicts token i+1, so logits at positions [S-1 : S+L-1] predict comp[0..L-1]
    s_logits = s_out.logits[:, s_prompt.shape[1] - 1: -1, :]  # (B, comp_len, V)
    del s_out

    # ── Phase 4: Teacher forwards (no gradient) ──────────────────────────────
    with torch.no_grad():
        # Blind teacher (without hint)
        b_out = model(input_ids=b_full, attention_mask=b_attn)
        b_logits = b_out.logits[:, b_prompt.shape[1] - 1: -1, :]  # (B, comp_len, V)
        del b_out

        # Privileged teacher (with hint)
        t_out = model(input_ids=t_full, attention_mask=t_attn)
        t_logits = t_out.logits[:, t_prompt.shape[1] - 1: -1, :]  # (B, comp_len, V)
        del t_out

        r_logits, e_logits = None, None
        if needs_control_teacher:
            # Reference-only and empty-control teachers support Purified OPSD.
            r_out = model(input_ids=r_full, attention_mask=r_attn)
            r_logits = r_out.logits[:, r_prompt.shape[1] - 1: -1, :]
            del r_out

            e_out = model(input_ids=e_full, attention_mask=e_attn)
            e_logits = e_out.logits[:, e_prompt.shape[1] - 1: -1, :]
            del e_out

    # ── Phase 5: Loss computation ───────────────────────────────────────────
    comp_labels = labels[:, s_prompt.shape[1]:]   # (B, comp_len)
    
    # PGTM v2 (Enhanced)
    if getattr(args, 'pgtm_v2', False):
        pgtm_weight, jsd_weight = scheduled_pgtm_weights(args, global_step, total_steps)
        artifact_gate = getattr(args, 'pgtm_artifact_gate', 'none')
        artifact_token_ids = None
        if artifact_gate != 'none':
            if not hasattr(args, '_pgtm_artifact_token_ids'):
                args._pgtm_artifact_token_ids = build_pgtm_artifact_token_ids(tokenizer, artifact_gate)
            cached_ids = args._pgtm_artifact_token_ids
            if cached_ids:
                artifact_token_ids = torch.tensor(cached_ids, device=comp_labels.device, dtype=comp_labels.dtype)
        sample_weights = None
        if getattr(args, 'pgtm_sample_weighting', 'none') == 'paced':
            sample_weights = compute_paced_sample_weights(
                batch["pass_rates"].to(device=comp_labels.device),
                alpha=getattr(args, 'pgtm_sample_alpha', 0.5),
                beta=getattr(args, 'pgtm_sample_beta', 0.5),
                eps=getattr(args, 'pgtm_sample_eps', 0.05),
                norm=getattr(args, 'pgtm_sample_weight_norm', 'none'),
                missing=getattr(args, 'pgtm_sample_missing', 'one'),
            )
        elif getattr(args, 'pgtm_sample_weighting', 'none') not in ('none', 'gap_frontier'):
            raise ValueError(f"Unknown PGTM sample weighting: {args.pgtm_sample_weighting}")
        loss, gaps, token_weights = pgtm_loss_v2(
            student_logits=s_logits,
            teacher_hint_logits=t_logits,
            teacher_blind_logits=b_logits,
            teacher_ref_logits=r_logits,
            teacher_empty_logits=e_logits,
            labels=comp_labels,
            gap_metric=pgtm_gap_metric,
            weight_mode=getattr(args, 'pgtm_weight_mode', 'exp_saturate'),
            tau=getattr(args, 'pgtm_tau', 1.0),
            token_clip=args.jsd_token_clip,
            loss_type=getattr(args, 'pgtm_loss_type', 'pgtm'),
            pgtm_weight=pgtm_weight,
            jsd_weight=jsd_weight,
            weight_norm=getattr(args, 'pgtm_weight_norm', 'none'),
            artifact_gate=artifact_gate,
            artifact_token_ids=artifact_token_ids,
            artifact_weight=getattr(args, 'pgtm_artifact_weight', 1.0),
            weight_floor=getattr(args, 'pgtm_weight_floor', 0.0),
            sample_weights=sample_weights,
            sample_weighting=getattr(args, 'pgtm_sample_weighting', 'none'),
            gap_frontier_center=getattr(args, 'pgtm_gap_frontier_center', 0.35),
            gap_frontier_width=getattr(args, 'pgtm_gap_frontier_width', 0.20),
            gap_frontier_min_weight=getattr(args, 'pgtm_gap_frontier_min_weight', 0.25),
            gap_frontier_norm=getattr(args, 'pgtm_gap_frontier_norm', 'batch_mean'),
            purification_lambda=getattr(args, 'purification_lambda', 1.0),
            permute_weights_within_completion=getattr(args, 'pgtm_permute_weights_within_completion', False),
        )
        if return_diagnostics:
            diag_sample_weights = sample_weights
            if getattr(args, 'pgtm_sample_weighting', 'none') == 'gap_frontier' and token_weights is not None:
                diag_sample_weights = compute_gap_frontier_sample_weights(
                    token_weights.detach(),
                    comp_labels != -100,
                    center=getattr(args, 'pgtm_gap_frontier_center', 0.35),
                    width=getattr(args, 'pgtm_gap_frontier_width', 0.20),
                    min_weight=getattr(args, 'pgtm_gap_frontier_min_weight', 0.25),
                    norm=getattr(args, 'pgtm_gap_frontier_norm', 'batch_mean'),
                )
            diagnostics = summarize_pgtm_training_diagnostics(
                gaps,
                token_weights,
                comp_labels,
                comp_ids,
                diag_sample_weights,
                pad_id,
            )
    elif getattr(args, 'use_purified_opsd', False):
        if r_logits is None or e_logits is None:
            raise ValueError("Purified OPSD requires reference-only and empty-control teacher logits")
        loss = purified_opsd_loss(
            student_logits=s_logits,
            teacher_hint_logits=t_logits,
            teacher_blind_logits=b_logits,
            teacher_ref_logits=r_logits,
            teacher_empty_logits=e_logits,
            labels=comp_labels,
            mode=getattr(args, 'purified_opsd_mode', 'subtract'),
            purification_lambda=getattr(args, 'purification_lambda', 1.0),
            beta=args.beta,
            token_clip=args.jsd_token_clip,
        )
    elif getattr(args, 'use_fire_opd', False):
        loss, token_weights, sample_weights = fire_opd_loss(
            student_logits=s_logits,
            teacher_logits=t_logits,
            labels=comp_labels,
            token_weight_mode=getattr(args, 'fire_token_weight_mode', 'teacher_confidence'),
            token_alpha=getattr(args, 'fire_token_alpha', 1.0),
            token_weight_norm=getattr(args, 'fire_token_weight_norm', 'valid_mean'),
            min_teacher_logprob=getattr(args, 'fire_min_teacher_logprob', float("-inf")),
            keep_top_quantile=getattr(args, 'fire_keep_top_quantile', 0.0),
            filter_weight=getattr(args, 'fire_filter_weight', 0.0),
            beta=args.beta,
            token_clip=args.jsd_token_clip,
        )
        if return_diagnostics:
            diagnostics = summarize_pgtm_training_diagnostics(
                None,
                token_weights,
                comp_labels,
                comp_ids,
                sample_weights,
                pad_id,
            )
    elif getattr(args, 'use_antisigned', False):
        loss = antisigned_loss(
            student_logits=s_logits,
            teacher_hint_logits=t_logits,
            teacher_blind_logits=b_logits,
            labels=comp_labels,
            token_clip=args.jsd_token_clip,
        )
    elif getattr(args, 'use_pgtm', False):

        loss = pgtm_loss(
            student_logits=s_logits,
            teacher_hint_logits=t_logits,
            teacher_blind_logits=b_logits,
            labels=comp_labels,
            tau=getattr(args, 'pgtm_tau', 1.0),
            mode=getattr(args, 'pgtm_mode', 'exp_saturate'),
            token_clip=args.jsd_token_clip,
        )
    else:
        loss = generalized_jsd_loss(
            student_logits=s_logits,
            teacher_logits=t_logits,
            labels=comp_labels,
            beta=args.beta,
            temperature=args.temperature,
            token_clip=args.jsd_token_clip,
        )

    del s_logits, t_logits, b_logits
    if r_logits is not None:
        del r_logits
    if e_logits is not None:
        del e_logits
    torch.cuda.empty_cache()
    if return_diagnostics:
        return loss, diagnostics if 'diagnostics' in locals() else {}
    return loss


# =============================================================================
# Argument parsing
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="OPSD Training on NuminaMath")

    # Paths
    p.add_argument("--model_path", type=str,
                   default="/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B")
    p.add_argument("--data_dir", type=str,
                   default="/home/gwj_sdc/zyh/z_guided/data/numina_hint")
    p.add_argument("--output_dir", type=str,
                   default="/home/gwj_sdc/zyh/z_guided/checkpoints/numina_opsd")

    # Training schedule
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=-1,
                   help="Override epochs if > 0")
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=5e-6)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.01)

    # Generation (student rollout)
    p.add_argument("--max_completion_length", type=int, default=2048)
    p.add_argument("--max_prompt_length", type=int, default=1024,
                   help="Max token length for student/teacher prompts")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Sampling temperature for student generation")
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=20)

    # OPSD loss
    p.add_argument("--beta", type=float, default=0.5,
                   help="JSD beta: 0=fwd KL, 0.5=JSD, 1=rev KL")
    p.add_argument("--jsd_token_clip", type=float, default=0.05,
                   help="Per-token JSD clip (prevents style-token KL spikes)")

    # PGTM (Privileged-Gap Token Masking)
    p.add_argument("--use_pgtm", action="store_true",
                   help="Enable Privileged-Gap Token Masking")
    p.add_argument("--pgtm_tau", type=float, default=1.0,
                   help="Temperature parameter for PGTM weight mapping")
    p.add_argument("--pgtm_mode", type=str, default='exp_saturate',
                   choices=['linear', 'exp_saturate', 'rank'],
                   help="Weight mapping function for PGTM gaps")

    # PGTM v2 (Enhanced options)
    p.add_argument("--pgtm_v2", action="store_true", help="Enable enhanced PGTM v2")
    p.add_argument(
        "--pgtm_gap_metric",
        type=str,
        default="abs_kl",
        choices=[
            "abs_kl",
            "kl_div",
            "js_div",
            "maxprob_shift",
            "purified_subtract",
            "question_conditioned",
        ],
        help="Gap metric",
    )
    p.add_argument("--pgtm_weight_mode", type=str, default="exp_saturate", choices=["linear","exp_saturate","sigmoid","topk","rank","norm"], help="Weight function")
    p.add_argument("--pgtm_loss_type", type=str, default="pgtm", choices=["pgtm","jsd","combined","jsd_gap_scale"], help="Loss type")
    p.add_argument("--pgtm_weight", type=float, default=1.0, help="PGTM coeff for PGTM/combined loss")
    p.add_argument("--pgtm_weight_jsd", type=float, default=0.0, help="JSD coeff for combined loss")
    p.add_argument("--pgtm_weight_norm", type=str, default="none", choices=["none","valid_mean","batch_mean"], help="Normalize mapped PGTM weights over valid tokens")
    p.add_argument("--pgtm_artifact_gate", type=str, default="none", choices=["none","template","format"], help="Downweight known formatting/template artifact tokens in PGTM weights")
    p.add_argument("--pgtm_artifact_weight", type=float, default=1.0, help="Multiplier for artifact-token PGTM weights when artifact gate is enabled")
    p.add_argument("--pgtm_weight_floor", type=float, default=0.0, help="Minimum PGTM token weight, giving low-gap tokens a dense JSD floor without adding a separate combined term")
    p.add_argument("--pgtm_permute_weights_within_completion", action="store_true", help="Permute final PGTM weights within each completion as a position-control ablation")
    p.add_argument("--pgtm_sample_weighting", type=str, default="none", choices=["none","paced","gap_frontier"], help="Optional sample-level weighting multiplied into PGTM token loss")
    p.add_argument("--pgtm_sample_alpha", type=float, default=0.5, help="PACED sample weight alpha for (p+eps)^alpha")
    p.add_argument("--pgtm_sample_beta", type=float, default=0.5, help="PACED sample weight beta for (1-p+eps)^beta")
    p.add_argument("--pgtm_sample_eps", type=float, default=0.05, help="PACED sample weight epsilon")
    p.add_argument("--pgtm_sample_weight_norm", type=str, default="none", choices=["none","batch_mean"], help="Optional normalization for PACED sample weights")
    p.add_argument("--pgtm_sample_missing", type=str, default="one", choices=["one","error"], help="How PACED handles missing pass_rate values")
    p.add_argument("--pgtm_gap_frontier_center", type=float, default=0.35, help="Gap-Frontier PGTM center for per-sample privileged-gap mass")
    p.add_argument("--pgtm_gap_frontier_width", type=float, default=0.20, help="Gap-Frontier PGTM Gaussian bandwidth")
    p.add_argument("--pgtm_gap_frontier_min_weight", type=float, default=0.25, help="Gap-Frontier PGTM lower bound before normalization")
    p.add_argument("--pgtm_gap_frontier_norm", type=str, default="batch_mean", choices=["none","batch_mean"], help="Optional normalization for Gap-Frontier sample weights")
    p.add_argument("--purification_lambda", type=float, default=1.0, help="Reference-only control strength for purified OPSD/PGTM")
    p.add_argument("--use_purified_opsd", action="store_true", help="Use Purified OPSD baseline with a reference-only control teacher")
    p.add_argument("--purified_opsd_mode", type=str, default="subtract", choices=["subtract","question_conditioned"], help="Purified OPSD target construction")
    p.add_argument("--use_fire_opd", action="store_true", help="Use FiRe-OPD baseline: trajectory filter plus token soft reweighting")
    p.add_argument("--fire_token_weight_mode", type=str, default="teacher_confidence", choices=["none","teacher_confidence","confidence_gap"], help="FiRe token weighting rule")
    p.add_argument("--fire_token_alpha", type=float, default=1.0, help="FiRe token weight exponent")
    p.add_argument("--fire_token_weight_norm", type=str, default="valid_mean", choices=["none","valid_mean","batch_mean"], help="FiRe token weight normalization")
    p.add_argument("--fire_min_teacher_logprob", type=float, default=float("-inf"), help="Drop trajectories below this average teacher target log-prob")
    p.add_argument("--fire_keep_top_quantile", type=float, default=0.0, help="Keep only this top-quality fraction per batch when >0")
    p.add_argument("--fire_filter_weight", type=float, default=0.0, help="Residual weight for FiRe-filtered trajectories")
    p.add_argument(
        "--pgtm_schedule",
        type=str,
        default="none",
        choices=["none", "linear_decay", "cosine_decay", "early_then_off", "linear_warmup"],
        help="Schedule for the PGTM coeff; use with combined loss to make PGTM an auxiliary loss",
    )
    p.add_argument("--pgtm_schedule_steps", type=int, default=0, help="Schedule horizon; 0 means total training steps")
    p.add_argument("--pgtm_weight_start", type=float, default=None, help="Scheduled PGTM start coeff; default uses --pgtm_weight")
    p.add_argument("--pgtm_weight_end", type=float, default=0.0, help="Scheduled PGTM final coeff")
    p.add_argument("--use_antisigned", action="store_true", help="Use AntiSD signed baseline")
    # Logging / saving
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--logging_steps", type=int, default=5)
    p.add_argument("--eval_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pgtm_log_path", type=str, default="",
                   help="Optional JSONL path for PGTM training diagnostics")
    p.add_argument("--pgtm_log_every", type=int, default=1,
                   help="Write PGTM diagnostics every N optimizer steps when --pgtm_log_path is set")

    # Curriculum learning
    p.add_argument("--difficulty_path", type=str, default=None,
                   help="Path to difficulty parquet/jsonl from step_difficulty_bucket")
    p.add_argument("--easy_ratio", type=float, default=1.0)
    p.add_argument("--medium_ratio", type=float, default=0.0)
    p.add_argument("--hard_ratio", type=float, default=0.0)
    p.add_argument("--stage2_steps", type=int, default=0,
                   help="Optional stage2 steps using ratios easy:medium:hard = 0.7:0.3:0")
    p.add_argument("--stage3_steps", type=int, default=0,
                   help="Optional stage3 steps using ratios easy:medium:hard = 0.5:0.3:0.2")

    # WandB
    p.add_argument("--wandb_project", type=str, default="z_guided_opsd")
    p.add_argument("--run_name", type=str, default="numina_opsd_1.5b")
    p.add_argument("--no_wandb", action="store_true")

    return p.parse_args()


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    set_seed(args.seed)

    # ── Accelerator setup ────────────────────────────────────────────────────
    use_wandb = not args.no_wandb and os.environ.get("WANDB_DISABLED", "").lower() not in ("true", "1")
    log_with = ["wandb"] if use_wandb else []
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with=log_with,
        mixed_precision="bf16",
    )

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        if use_wandb:
            accelerator.init_trackers(
                project_name=args.wandb_project,
                config=vars(args),
                init_kwargs={"wandb": {"name": args.run_name}},
            )

    accelerator.print("\n" + "=" * 70)
    accelerator.print("OPSD Training — NuminaMath")
    accelerator.print(f"  Model:   {args.model_path}")
    accelerator.print(f"  Output:  {args.output_dir}")
    accelerator.print(f"  beta={args.beta}, token_clip={args.jsd_token_clip}, "
                      f"temp={args.temperature}")
    accelerator.print("=" * 70 + "\n")

    # ── Load tokenizer & model ───────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.config.use_cache = False   # disable KV cache during training
    model.gradient_checkpointing_enable()

    # ── Dataset & DataLoader ─────────────────────────────────────────────────
    data_dir = Path(args.data_dir)
    train_records = load_numina_jsonl(str(data_dir / "selfdistill_hint_prompts_train.jsonl"))
    eval_records = load_numina_jsonl(str(data_dir / "selfdistill_hint_prompts_val.jsonl"))

    difficulty_df = None
    if args.difficulty_path:
        diff_path = Path(args.difficulty_path)
        if diff_path.suffix == ".parquet":
            difficulty_df = pd.read_parquet(diff_path)
        elif diff_path.suffix in {".json", ".jsonl"}:
            difficulty_df = pd.read_json(diff_path, lines=True)
        else:
            raise ValueError(f"Unsupported difficulty file: {diff_path}")
        accelerator.print(f"  Loaded difficulty table from {diff_path} ({len(difficulty_df)})")

    train_dataset = CurriculumDataset(train_records, difficulty=difficulty_df)
    eval_dataset = CurriculumDataset(eval_records, difficulty=difficulty_df)

    include_control_prompts = (
        getattr(args, "use_purified_opsd", False)
        or (
            getattr(args, "pgtm_v2", False)
            and getattr(args, "pgtm_loss_type", "pgtm") in {"pgtm", "combined", "jsd_gap_scale"}
            and getattr(args, "pgtm_gap_metric", "abs_kl") in {"purified_subtract", "question_conditioned"}
        )
    )
    collator = NuminaOPSDCollator(
        tokenizer,
        max_prompt_length=args.max_prompt_length,
        include_control_prompts=include_control_prompts,
    )

    # Curriculum stages
    stages: list[CurriculumStage] = []
    steps_per_epoch = math.ceil(len(train_dataset) / args.per_device_train_batch_size)
    base_stage = CurriculumStage(
        easy_ratio=args.easy_ratio,
        medium_ratio=args.medium_ratio,
        hard_ratio=args.hard_ratio,
        steps=steps_per_epoch,
    )
    stages.append(base_stage)

    if args.stage2_steps > 0:
        stages.append(CurriculumStage(0.7, 0.3, 0.0, steps=args.stage2_steps))
    if args.stage3_steps > 0:
        stages.append(CurriculumStage(0.5, 0.3, 0.2, steps=args.stage3_steps))

    if train_dataset.has_curriculum:
        batch_sampler = CurriculumBatchSampler(
            train_dataset,
            stages=stages,
            batch_size=args.per_device_train_batch_size,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=collator,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.per_device_train_batch_size,
            shuffle=True,
            collate_fn=collator,
            drop_last=True,
        )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    # ── Optimizer & Scheduler ────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        total_steps = steps_per_epoch * args.num_train_epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Accelerate prepare ───────────────────────────────────────────────────
    model, optimizer, train_loader, eval_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, eval_loader, scheduler
    )

    accelerator.print(f"  Train batches/epoch: {len(train_loader)}")
    accelerator.print(f"  Optimizer steps:     {total_steps}")
    accelerator.print(f"  Warmup steps:        {warmup_steps}")
    accelerator.print(f"  Effective batch:     "
                      f"{args.per_device_train_batch_size * args.gradient_accumulation_steps * accelerator.num_processes}\n")

    # ── Training loop ────────────────────────────────────────────────────────
    global_step = 0
    best_eval_loss = float("inf")
    pgtm_diag_buffer = []
    pgtm_log_enabled = bool(getattr(args, "pgtm_log_path", ""))

    for epoch in range(args.num_train_epochs):
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

        model.train()
        accum_loss = 0.0
        step_start = time.time()
        last_grad_norm = None
        last_grad_clip_applied = None

        for micro_step, batch in enumerate(train_loader):
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

            with accelerator.accumulate(model):
                if pgtm_log_enabled:
                    loss, pgtm_diag = opsd_training_step(
                        model, batch, args, tokenizer, accelerator,
                        global_step=global_step,
                        total_steps=total_steps,
                        return_diagnostics=True,
                    )
                    if pgtm_diag:
                        pgtm_diag_buffer.append(pgtm_diag)
                else:
                    loss = opsd_training_step(
                        model, batch, args, tokenizer, accelerator,
                        global_step=global_step,
                        total_steps=total_steps,
                    )
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    last_grad_norm = float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm)
                    last_grad_clip_applied = bool(last_grad_norm > args.max_grad_norm)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            accum_loss += loss.item()

            # Optimizer step completed (after full accumulation cycle)
            if accelerator.sync_gradients:
                global_step += 1
                avg_loss = accum_loss / args.gradient_accumulation_steps
                accum_loss = 0.0
                step_diag_summary = merge_diagnostic_summaries(pgtm_diag_buffer)
                pgtm_diag_buffer = []
                if (
                    pgtm_log_enabled
                    and step_diag_summary
                    and accelerator.is_main_process
                    and global_step % max(1, args.pgtm_log_every) == 0
                ):
                    lr_now = scheduler.get_last_lr()[0]
                    pgtm_w, jsd_w = scheduled_pgtm_weights(args, global_step - 1, total_steps)
                    append_jsonl(args.pgtm_log_path, {
                        "step": global_step,
                        "epoch": epoch + micro_step / len(train_loader),
                        "loss": float(avg_loss),
                        "lr": float(lr_now),
                        "pgtm_weight": float(pgtm_w),
                        "jsd_weight": float(jsd_w),
                        "run_name": args.run_name,
                        "grad_norm_preclip": last_grad_norm,
                        "grad_clip_applied": last_grad_clip_applied,
                        **step_diag_summary,
                    })

                if global_step % args.logging_steps == 0:
                    elapsed = time.time() - step_start
                    lr_now = scheduler.get_last_lr()[0]
                    pgtm_w, jsd_w = scheduled_pgtm_weights(args, global_step - 1, total_steps)
                    accelerator.print(
                        f"  [step {global_step:5d}/{total_steps}] "
                        f"loss={avg_loss:.4f}  lr={lr_now:.2e}  "
                        f"pgtm_w={pgtm_w:.3f}  jsd_w={jsd_w:.3f}  "
                        f"t={elapsed:.1f}s"
                    )
                    if use_wandb:
                        log_payload = {
                            "train/loss": avg_loss,
                            "train/lr": lr_now,
                            "train/pgtm_weight": pgtm_w,
                            "train/jsd_weight": jsd_w,
                            "train/epoch": epoch + micro_step / len(train_loader),
                        }
                        for key, value in step_diag_summary.items():
                            if isinstance(value, (int, float)):
                                log_payload[f"pgtm_diag/{key}"] = value
                        accelerator.log(log_payload, step=global_step)
                    step_start = time.time()

                # ── Eval ──────────────────────────────────────────────────
                if global_step % args.eval_steps == 0:
                    model.eval()
                    eval_losses = []
                    with torch.no_grad():
                        for eval_batch in eval_loader:
                            el = opsd_training_step(
                                model, eval_batch, args, tokenizer, accelerator,
                                global_step=global_step - 1,
                                total_steps=total_steps,
                            )
                            eval_losses.append(el.item())
                    eval_loss = sum(eval_losses) / max(len(eval_losses), 1)
                    accelerator.print(f"  [eval  step {global_step}] val_loss={eval_loss:.4f}")
                    if use_wandb:
                        accelerator.log({"eval/loss": eval_loss}, step=global_step)
                    model.train()

                    if eval_loss < best_eval_loss and accelerator.is_main_process:
                        best_eval_loss = eval_loss
                        best_dir = os.path.join(args.output_dir, "best")
                        accelerator.unwrap_model(model).save_pretrained(best_dir)
                        tokenizer.save_pretrained(best_dir)
                        accelerator.print(f"  ✓ Best checkpoint saved → {best_dir}")

                # ── Periodic save ─────────────────────────────────────────
                if global_step % args.save_steps == 0 and accelerator.is_main_process:
                    ckpt_dir = os.path.join(args.output_dir, f"global_step_{global_step}")
                    accelerator.unwrap_model(model).save_pretrained(ckpt_dir)
                    tokenizer.save_pretrained(ckpt_dir)
                    accelerator.print(f"  ✓ Checkpoint saved → {ckpt_dir}")

        accelerator.print(f"\n[Epoch {epoch + 1}/{args.num_train_epochs} done]")

    # ── Final save ───────────────────────────────────────────────────────────
    if accelerator.is_main_process:
        final_dir = os.path.join(args.output_dir, f"global_step_{global_step}")
        accelerator.unwrap_model(model).save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        accelerator.print(f"\n[DONE] Final checkpoint → {final_dir}")
        accelerator.print(f"       Best val_loss={best_eval_loss:.4f}")
        accelerator.print(
            f"\nEvaluate with:\n"
            f"  CUDA_VISIBLE_DEVICES=3 bash scripts/step5_eval.sh "
            f"{final_dir} numina_opsd"
        )

    if use_wandb:
        accelerator.end_training()


if __name__ == "__main__":
    main()
