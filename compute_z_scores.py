"""
Step 2: Compute Z scores (fitting confidence) for each sample.

Z = Z_diff * Z_ratio
  Z_diff  = mean(1/prob) over hard tokens
  Z_ratio = |hard_tokens| / |valid_tokens|

Hard token: prob < tau_low
Valid token: prob <= tau_high (excludes trivial tokens like connectives)

Multiple forward passes (K times) for stable estimation.
"""

import os
import argparse
import math

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


def build_chat_text(row, tokenizer):
    """Build full text (prompt + response) and determine where the answer starts."""
    prompt = row["extra_info"]["question"]
    answer = row["extra_info"]["answer"]

    prompt_chat = [{"role": "user", "content": prompt}]
    prompt_str = tokenizer.apply_chat_template(prompt_chat, add_generation_prompt=True, tokenize=False)
    response_str = answer + tokenizer.eos_token

    prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    full_text = prompt_str + response_str
    answer_start = len(prompt_ids)

    return full_text, answer_start


@torch.no_grad()
def compute_z_batch(
    texts,
    answer_starts,
    tokenizer,
    model,
    device,
    max_length=2048,
    tau_low=0.3,
    tau_high=0.9,
    eps=1e-8,
):
    """Compute Z_diff, Z_ratio, Z for a batch of samples."""
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    log_probs = F.log_softmax(logits, dim=-1)

    # causal shift: predict t+1 from position t
    log_probs = log_probs[:, :-1, :]
    target_ids = input_ids[:, 1:]
    att = attention_mask[:, 1:]

    target_logp = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    target_prob = target_logp.exp()

    results = []
    for i in range(target_prob.size(0)):
        probs_i = target_prob[i]
        att_i = att[i].bool()

        # only answer region
        answer_mask = torch.zeros_like(att_i)
        ans_start = max(answer_starts[i] - 1, 0)  # shift by 1 due to causal shift
        answer_mask[ans_start:] = True
        valid_mask = att_i & answer_mask

        probs_valid = probs_i[valid_mask]

        # valid tokens: prob <= tau_high
        valid_token_mask = probs_valid <= tau_high
        probs_valid_filtered = probs_valid[valid_token_mask]
        N_valid = valid_token_mask.sum().item()

        # hard tokens: prob < tau_low
        hard_token_mask = probs_valid < tau_low
        probs_hard = probs_valid[hard_token_mask]
        M_hard = hard_token_mask.sum().item()

        N_total = valid_mask.sum().item()

        if N_valid == 0 or M_hard == 0:
            results.append({
                "Z_diff": 0.0,
                "Z_ratio": 0.0,
                "Z": 0.0,
                "N_total": N_total,
                "N_valid": N_valid,
                "M_hard": M_hard,
            })
        else:
            Z_diff = torch.mean(1.0 / (probs_hard + eps)).item()
            Z_ratio = M_hard / N_valid
            Z = Z_diff * Z_ratio

            results.append({
                "Z_diff": float(Z_diff),
                "Z_ratio": float(Z_ratio),
                "Z": float(Z),
                "N_total": int(N_total),
                "N_valid": int(N_valid),
                "M_hard": int(M_hard),
            })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B")
    parser.add_argument("--data_path", type=str, default="/home/gwj_sdc/zyh/z_guided/data/train_all.parquet")
    parser.add_argument("--output_path", type=str, default="/home/gwj_sdc/zyh/z_guided/data/z_scores.parquet")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--tau_low", type=float, default=0.3)
    parser.add_argument("--tau_high", type=float, default=0.9)
    parser.add_argument("--num_passes", type=int, default=3, help="Number of forward passes for averaging")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    print(f"[INFO] Loading model from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16
    ).to(args.device)
    model.eval()

    print(f"[INFO] Loading data from {args.data_path}")
    df = pd.read_parquet(args.data_path)
    print(f"[INFO] Total samples: {len(df)}")

    # Build texts and answer starts
    texts = []
    answer_starts = []
    valid_indices = []

    for idx, row in df.iterrows():
        ei = row.get("extra_info", None)
        if not isinstance(ei, dict) or "answer" not in ei or "question" not in ei:
            continue
        if not ei["answer"] or not ei["question"]:
            continue
        try:
            full_text, ans_start = build_chat_text(row, tokenizer)
            texts.append(full_text)
            answer_starts.append(ans_start)
            valid_indices.append(idx)
        except Exception as e:
            print(f"[WARN] Skip idx={idx}: {e}")
            continue

    print(f"[INFO] Valid samples for Z computation: {len(texts)}")

    # Multiple passes for averaging
    all_pass_results = []  # list of list[dict]

    for pass_id in range(args.num_passes):
        print(f"[INFO] Forward pass {pass_id + 1}/{args.num_passes}")
        pass_results = {}
        num_batches = math.ceil(len(texts) / args.batch_size)

        for b in tqdm(range(num_batches), desc=f"Pass {pass_id + 1}"):
            start = b * args.batch_size
            end = start + args.batch_size

            batch_texts = texts[start:end]
            batch_starts = answer_starts[start:end]
            batch_idxs = valid_indices[start:end]

            scores = compute_z_batch(
                texts=batch_texts,
                answer_starts=batch_starts,
                tokenizer=tokenizer,
                model=model,
                device=args.device,
                max_length=args.max_length,
                tau_low=args.tau_low,
                tau_high=args.tau_high,
            )

            for orig_idx, s in zip(batch_idxs, scores):
                pass_results[orig_idx] = s

        all_pass_results.append(pass_results)

    # Average across passes
    print("[INFO] Averaging Z scores across passes...")
    final_results = {}
    for idx in valid_indices:
        z_diffs = [all_pass_results[p][idx]["Z_diff"] for p in range(args.num_passes)]
        z_ratios = [all_pass_results[p][idx]["Z_ratio"] for p in range(args.num_passes)]

        avg_z_diff = np.mean(z_diffs)
        avg_z_ratio = np.mean(z_ratios)
        avg_z = avg_z_diff * avg_z_ratio

        final_results[idx] = {
            "Z_diff": float(avg_z_diff),
            "Z_ratio": float(avg_z_ratio),
            "Z": float(avg_z),
            "N_total": all_pass_results[0][idx]["N_total"],
            "N_valid": all_pass_results[0][idx]["N_valid"],
            "M_hard": all_pass_results[0][idx]["M_hard"],
        }

    # Save
    scores_df = pd.DataFrame.from_dict(final_results, orient="index")
    scores_df.index.name = "row_idx"
    scores_df = scores_df.reset_index()
    scores_df.to_parquet(args.output_path, index=False)

    print(f"[INFO] Saved Z scores to {args.output_path}")
    print(f"[INFO] Z statistics:")
    print(scores_df["Z"].describe(percentiles=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]))


if __name__ == "__main__":
    main()
