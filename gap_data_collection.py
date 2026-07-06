"""
gap_data_collection.py
======================
Collect per-token privileged gap data from a trained PGTM model.

Runs OPSD forward pass on n validation samples, saves:
  - Per-token gap values (4 metrics)
  - Per-token weight values (6 modes)
  - Per-token JSD values
  - Tokenized text and metadata

Usage (on server):
  /home/gwj_sdc/zyh/GFT/opt/conda/envs/DFT/bin/python gap_data_collection.py \
      --checkpoint /home/gwj_sdc/zyh/z_guided/checkpoints/ablation_pgtm_weighted/best \
      --data_dir /home/gwj_sdc/zyh/z_guided/data/numina_hint \
      --output /tmp/gap_data.json \
      --n_samples 50
"""

import json
import os
import time
import argparse

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ═══════════════════════════════════════════════════════════════════════════════
# Prompt templates (must match train_opsd.py)
# ═══════════════════════════════════════════════════════════════════════════════

STUDENT_PROMPT = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)

TEACHER_TRANSITION = (
    "\n\nThe reference answer above is provided for context. "
    "Now solve this problem step by step using your own reasoning. "
    "Do not simply repeat the reference — think it through independently. "
    "Put your final answer within \\boxed{{}}."
)


# ═══════════════════════════════════════════════════════════════════════════════
# PGTM helper functions (copied from pgtm_v2.py for self-containment)
# ═══════════════════════════════════════════════════════════════════════════════

def _log_prob_at_tokens(logits, token_ids):
    target_logits = logits.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    lse = torch.logsumexp(logits, dim=-1)
    return target_logits - lse


def compute_token_gap(target_tokens, teacher_hint_logits, teacher_blind_logits, metric="abs_kl"):
    """Compute per-token privileged gap with multiple metrics."""
    if metric == "abs_kl":
        lp_hint = _log_prob_at_tokens(teacher_hint_logits, target_tokens)
        lp_blind = _log_prob_at_tokens(teacher_blind_logits, target_tokens)
        return torch.abs(lp_hint - lp_blind)
    elif metric == "kl_div":
        p_hint = F.softmax(teacher_hint_logits, dim=-1)
        log_p_blind = F.log_softmax(teacher_blind_logits, dim=-1)
        kl = (p_hint * (torch.log(p_hint + 1e-8) - log_p_blind)).sum(dim=-1)
        return kl.abs()
    elif metric == "js_div":
        p_hint = F.softmax(teacher_hint_logits, dim=-1)
        p_blind = F.softmax(teacher_blind_logits, dim=-1)
        m = 0.5 * (p_hint + p_blind + 1e-8)
        kl_h2m = (p_hint * (torch.log(p_hint + 1e-8) - torch.log(m))).sum(-1)
        kl_b2m = (p_blind * (torch.log(p_blind + 1e-8) - torch.log(m))).sum(-1)
        return 0.5 * (kl_h2m.abs() + kl_b2m.abs())
    elif metric == "maxprob_shift":
        ph = F.softmax(teacher_hint_logits, dim=-1)
        pb = F.softmax(teacher_blind_logits, dim=-1)
        return (ph.max(dim=-1).values - pb.max(dim=-1).values).abs()
    else:
        raise ValueError(f"Unknown gap metric: {metric}")


def map_weights(gaps, tau=1.0, mode="exp_saturate"):
    """Map gaps to distillation weights."""
    if mode == "linear":
        return gaps / tau
    elif mode == "exp_saturate":
        return 1.0 - torch.exp(-gaps / tau)
    elif mode == "sigmoid":
        alpha = max(1.0, 4.0 / (tau + 1e-8))
        return torch.sigmoid(alpha * (gaps - 0.1 * tau))
    elif mode == "topk":
        k = max(1, int(0.3 * gaps.size(-1)))
        thr = torch.topk(gaps, k, dim=-1).values[:, -1:]
        return (gaps >= thr).float()
    elif mode == "rank":
        ranks = gaps.argsort(dim=1).argsort(dim=1).float() + 1.0
        return ranks / gaps.size(-1)
    elif mode == "norm":
        return gaps / (gaps.mean(dim=-1, keepdim=True) + 1e-8)
    else:
        raise ValueError(f"Unknown weight mode: {mode}")


def compute_per_token_jsd(student_logits, teacher_hint_logits):
    """Compute per-token JSD between student and teacher_hint."""
    s_log = F.log_softmax(student_logits, dim=-1)
    t_log = F.log_softmax(teacher_hint_logits, dim=-1)
    b = torch.tensor(0.5, dtype=s_log.dtype, device=s_log.device)
    mix = torch.logaddexp(s_log + torch.log1p(-b), t_log + torch.log(b))
    kl_t = F.kl_div(mix, t_log, reduction="none", log_target=True).sum(-1)
    kl_s = F.kl_div(mix, s_log, reduction="none", log_target=True).sum(-1)
    return 0.5 * kl_t + 0.5 * kl_s


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading and collation
# ═══════════════════════════════════════════════════════════════════════════════

def load_data(data_dir):
    """Load validation set from JSONL."""
    val_path = os.path.join(data_dir, "selfdistill_hint_prompts_val.jsonl")
    records = []
    with open(val_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"  Loaded {len(records)} validation records")
    return records


def build_student_text(tokenizer, question):
    user_msg = STUDENT_PROMPT.format(question=question)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_teacher_text(tokenizer, question, ground_truth, expert_cot):
    gt_text = (ground_truth or "").strip()
    cot_text = (expert_cot or "").strip()
    if gt_text:
        reference = gt_text
        label = "Reference answer"
    elif cot_text:
        reference = cot_text
        label = "Reference solution"
    else:
        reference = "No reference answer is available for this problem. Solve it from scratch."
        label = "Reference answer"
    user_msg = (
        f"{question}\n\n"
        f"{label}:\n"
        f"=== Begin ===\n{reference}\n=== End ==={TEACHER_TRANSITION}"
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Generation + forward pass
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def generate_completion(model, tokenizer, prompt_ids, prompt_mask, max_new_tokens):
    """Generate a single completion."""
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    output = model.generate(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        do_sample=True,
        pad_token_id=pad_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    comp = output[0, prompt_ids.shape[1]:]
    return comp


def analyze_sample(model, tokenizer, record, args):
    """Run full forward pass on one sample and collect gap data."""
    device = next(model.parameters()).device
    # Build prompts
    s_text = build_student_text(tokenizer, record["question"])
    t_text = build_teacher_text(
        tokenizer, record["question"],
        record.get("ground_truth", ""),
        record.get("expert_cot", ""),
    )
    s_enc = tokenizer(s_text, truncation=True, max_length=1024, return_tensors="pt")
    t_enc = tokenizer(t_text, truncation=True, max_length=1024, return_tensors="pt")
    s_ids, s_mask = s_enc["input_ids"].to(device), s_enc["attention_mask"].to(device)
    t_ids, t_mask = t_enc["input_ids"].to(device), t_enc["attention_mask"].to(device)
    b_ids, b_mask = s_ids.clone(), s_mask.clone()
    # Generate completion
    comp = generate_completion(model, tokenizer, s_ids, s_mask, args.max_completion_length)
    comp = comp.unsqueeze(0)
    comp_len = comp.shape[1]
    if comp_len == 0:
        return None
    # Full sequences
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    s_full = torch.cat([s_ids, comp], dim=1)
    t_full = torch.cat([t_ids, comp], dim=1)
    b_full = torch.cat([b_ids, comp], dim=1)
    s_attn = torch.ones_like(s_full)
    t_attn = torch.ones_like(t_full)
    b_attn = torch.ones_like(b_full)
    # Student forward
    s_out = model(input_ids=s_full, attention_mask=s_attn)
    s_logits = s_out.logits[:, s_ids.shape[1] - 1: -1, :]
    del s_out
    # Teacher forwards (no grad)
    with torch.no_grad():
        b_out = model(input_ids=b_full, attention_mask=b_attn)
        b_logits = b_out.logits[:, b_ids.shape[1] - 1: -1, :]
        del b_out
        t_out = model(input_ids=t_full, attention_mask=t_attn)
        t_logits = t_out.logits[:, t_ids.shape[1] - 1: -1, :]
        del t_out
    # Compute gap for all metrics
    gaps = {}
    for metric in ["abs_kl", "kl_div", "js_div", "maxprob_shift"]:
        g = compute_token_gap(comp, t_logits, b_logits, metric=metric)
        gaps[metric] = [float(v) for v in g[0].cpu()]
    # Weights for all modes with current abs_kl gap
    base_gap = torch.tensor(gaps["abs_kl"]).unsqueeze(0)
    weights = {}
    for mode in ["linear", "exp_saturate", "sigmoid", "topk", "rank", "norm"]:
        w = map_weights(base_gap, tau=1.0, mode=mode)
        weights[mode] = [float(v) for v in w[0].cpu()]
    # Per-token JSD
    jsd = compute_per_token_jsd(s_logits, t_logits)
    jsd_vals = [float(v) for v in jsd[0].cpu()]
    # Decode tokens
    token_strs = [tokenizer.decode([tid.item()]) for tid in comp[0]]
    full_completion = tokenizer.decode(comp[0])
    del s_logits, t_logits, b_logits
    torch.cuda.empty_cache()
    return {
        "idx": record.get("idx", -1),
        "question": record["question"][:200],
        "full_completion": full_completion,
        "completion_length": comp_len,
        "tokens": token_strs,
        "gaps": gaps,
        "weights": weights,
        "jsd": jsd_vals,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output", default="/tmp/gap_data.json")
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--max_completion_length", type=int, default=512)
    args = parser.parse_args()
    print(f"[{time.strftime('%H:%M:%S')}] Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    model.eval()
    model.config.use_cache = True
    print(f"  Model loaded on {next(model.parameters()).device}")
    print(f"[{time.strftime('%H:%M:%S')}] Loading data...")
    records = load_data(args.data_dir)
    records = records[:min(args.n_samples, len(records))]
    print(f"  Processing {len(records)} samples")
    results = []
    start_t = time.time()
    for i, rec in enumerate(records):
        t0 = time.time()
        result = analyze_sample(model, tokenizer, rec, args)
        if result is None:
            print(f"  [{i+1}/{len(records)}] idx={rec.get('idx','?')} SKIP (empty completion)")
            continue
        elapsed = time.time() - t0
        results.append(result)
        mean_gap = sum(result["gaps"]["abs_kl"]) / len(result["gaps"]["abs_kl"])
        print(f"  [{i+1}/{len(records)}] idx={rec.get('idx','?')} "
              f"len={result['completion_length']} "
              f"mean_gap={mean_gap:.4f} ({elapsed:.0f}s)")
    total = time.time() - start_t
    print(f"\n[{time.strftime('%H:%M:%S')}] All done in {total:.0f}s")
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f"  Saved to {args.output}")
    # Summary
    all_gaps = [g for r in results for g in r["gaps"]["abs_kl"]]
    all_jsds = [j for r in results for j in r["jsd"]]
    import numpy as np
    arr_g = np.array(all_gaps)
    arr_j = np.array(all_jsds)
    print("\nStatistic     gap(abs_kl)  JSD")
    print(f"  mean         {arr_g.mean():.4f}      {arr_j.mean():.4f}")
    print(f"  median       {np.median(arr_g):.4f}      {np.median(arr_j):.4f}")
    print(f"  std          {arr_g.std():.4f}      {arr_j.std():.4f}")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        print(f"  P{p:02d}          {np.percentile(arr_g, p):.4f}      {np.percentile(arr_j, p):.4f}")
    # Gap-JSD correlation
    corr = np.corrcoef(arr_g, arr_j)[0, 1]
    print(f"\n  Gap-JSD correlation: {corr:.4f}")


if __name__ == "__main__":
    main()
