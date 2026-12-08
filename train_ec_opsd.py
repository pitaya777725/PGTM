"""
EC-OPSD: Error-Conditioned On-Policy Self-Distillation.

Key difference from train_opsd.py:
  - Teacher context = question + one of the student's OWN previous error trajectories
                      + correct final answer (just the boxed number, NOT full expert_cot)
  - Information asymmetry is small: teacher knows WHERE the student went wrong
    and what the final answer is, but not the full step-by-step solution.
  - Only trains on all_wrong (pass_rate==0) and partial (0<pass_rate<1) questions.
    All-correct questions are skipped (model already knows these).

Usage:
    python -u train_ec_opsd.py \
        --model_path /path/to/model \
        --data_dir /path/to/numina_hint \
        --rollout_dir /path/to/numina_rollouts \
        --output_dir /path/to/checkpoints/numina_ec_opsd
"""

import argparse
import json
import math
import os
import random

import pandas as pd
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


# ── Prompt builders ────────────────────────────────────────────────────────────

def build_student_prompt(question: str, tokenizer) -> str:
    messages = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
        {"role": "user",   "content": question + "\nLet's think step by step and output the final answer within \\boxed{}."},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_ec_teacher_prompt(question: str, error_trajectory: str, ground_truth: str, tokenizer) -> str:
    """
    Teacher prompt with error conditioning.

    Teacher sees:
      1. The problem (same as student)
      2. One of the student's own incorrect attempts (truncated)
         → "Here is where you went wrong"
      3. The correct final answer (just the boxed number)
         → "Here is the right answer"
    
    Teacher does NOT see the full expert_cot (that would be too much privilege).
    """
    teacher_context = (
        f"{question}\n\n"
        f"=== A Previous Incorrect Attempt ===\n"
        f"{error_trajectory}\n"
        f"=== Correct Final Answer ===\n"
        f"\\boxed{{{ground_truth}}}\n\n"
        f"Based on the above experience, carefully solve this problem step by step. "
        f"Avoid the mistakes shown above. Put your final answer within \\boxed{{}}."
    )
    messages = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
        {"role": "user",   "content": teacher_context},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ── JSD loss ──────────────────────────────────────────────────────────────────

def generalized_jsd_loss(student_logits, teacher_logits, labels,
                          beta=0.5, temperature=1.0, token_clip=0.05):
    """Generalized JSD loss on completion tokens only (labels != -100)."""
    if temperature != 1.0:
        student_logits = student_logits / temperature
        teacher_logits = teacher_logits / temperature

    log_ps = F.log_softmax(student_logits, dim=-1)
    log_pt = F.log_softmax(teacher_logits, dim=-1)
    ps = log_ps.exp()
    pt = log_pt.exp()

    m = beta * pt + (1.0 - beta) * ps
    log_m = m.clamp(min=1e-10).log()

    jsd_per_token = beta * (pt * (log_pt - log_m)).sum(-1) \
                  + (1.0 - beta) * (ps * (log_ps - log_m)).sum(-1)
    jsd_per_token = jsd_per_token.clamp(min=0.0)

    if token_clip > 0:
        jsd_per_token = jsd_per_token.clamp(max=token_clip)

    mask = (labels != -100).float()
    if mask.sum() == 0:
        return jsd_per_token.mean()
    return (jsd_per_token * mask).sum() / mask.sum()


# ── Dataset ───────────────────────────────────────────────────────────────────

class ECOPSDDataset(Dataset):
    """
    Dataset for EC-OPSD training.

    Each item is a dict with:
      question, ground_truth, error_trajectory (one incorrect rollout, truncated)
    
    Only includes all_wrong (pass_rate==0) and partial (0<pass_rate<1) questions.
    All-correct questions are excluded.
    """

    def __init__(self, data_dir: str, rollout_dir: str, split: str = "train",
                 max_error_tokens: int = 300):
        # Load NuminaMath source data for expert_cot lookup (not used for teacher here)
        fname = "selfdistill_hint_prompts_train.jsonl" if split == "train" \
                else "selfdistill_hint_prompts_val.jsonl"
        source_path = os.path.join(data_dir, fname)

        self.records = []
        if split == "val":
            # For validation, we need rollout data; load val rollouts if available
            val_rollout = os.path.join(rollout_dir, "val_rollouts.parquet")
            if os.path.exists(val_rollout):
                df = pd.read_parquet(val_rollout)
                df = df[df["pass_rate"] < 1.0]
            else:
                # Fallback: use source val data without error trajectories
                with open(source_path) as f:
                    rows = [json.loads(l) for l in f]
                for r in rows:
                    self.records.append({
                        "question": r["question"],
                        "ground_truth": r.get("ground_truth", ""),
                        "error_trajectory": "(no previous attempt available)",
                        "pass_rate": 0.5,
                    })
                return

        # Load rollout parquet
        rollout_path = os.path.join(rollout_dir, "rollouts_0_-1.parquet")
        if not os.path.exists(rollout_path):
            # Try to find any parquet
            import glob
            candidates = glob.glob(os.path.join(rollout_dir, "rollouts_*.parquet"))
            if not candidates:
                raise FileNotFoundError(f"No rollout parquet found in {rollout_dir}")
            # Merge all
            df = pd.concat([pd.read_parquet(c) for c in sorted(candidates)], ignore_index=True)
        else:
            df = pd.read_parquet(rollout_path)

        # Only train on questions where model doesn't always get it right
        df_train = df[df["pass_rate"] < 1.0].reset_index(drop=True)
        print(f"  EC-OPSD training data: {len(df_train)} / {len(df)} questions "
              f"(excluded {len(df) - len(df_train)} all-correct)")

        for _, row in df_train.iterrows():
            completions = row["completions"]
            rewards     = row["rewards"]

            # Pick one incorrect completion as error trajectory
            wrong_idxs = [i for i, r in enumerate(rewards) if r == 0.0]
            if wrong_idxs:
                error_traj = completions[random.choice(wrong_idxs)]
            else:
                # Partial: use any completion (some are wrong)
                error_traj = completions[0]

            # Truncate error trajectory to max_error_tokens words (rough)
            words = error_traj.split()
            if len(words) > max_error_tokens:
                error_traj = " ".join(words[:max_error_tokens]) + " ..."

            self.records.append({
                "question":        row["question"],
                "ground_truth":    row["ground_truth"],
                "error_trajectory": error_traj,
                "pass_rate":       row["pass_rate"],
            })

        print(f"  all_wrong: {sum(1 for r in self.records if r['pass_rate']==0)}, "
              f"partial: {sum(1 for r in self.records if 0<r['pass_rate']<1)}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


class ECOPSDCollator:
    def __init__(self, tokenizer, max_prompt_length: int = 1024):
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    def __call__(self, batch):
        student_prompts, teacher_prompts = [], []
        student_lengths = []

        for item in batch:
            sp = build_student_prompt(item["question"], self.tokenizer)
            tp = build_ec_teacher_prompt(
                item["question"],
                item["error_trajectory"],
                item["ground_truth"],
                self.tokenizer,
            )
            student_prompts.append(sp)
            teacher_prompts.append(tp)

        # Tokenize student prompts (right-padded)
        s_enc = self.tokenizer(
            student_prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_prompt_length,
        )
        t_enc = self.tokenizer(
            teacher_prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_prompt_length,
        )

        # Actual lengths (without padding)
        for i in range(len(batch)):
            mask = s_enc["attention_mask"][i]
            student_lengths.append(mask.sum().item())

        return {
            "student_prompts":        s_enc["input_ids"],
            "student_attn_mask":      s_enc["attention_mask"],
            "teacher_prompts":        t_enc["input_ids"],
            "teacher_attn_mask":      t_enc["attention_mask"],
            "student_prompt_lengths": torch.tensor(student_lengths, dtype=torch.long),
        }


# ── Generation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_completions(model, student_prompts, student_attn_mask,
                          student_prompt_lengths, args, tokenizer):
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    device = student_prompts.device
    all_completions = []

    for i in range(student_prompts.shape[0]):
        actual_len = student_prompt_lengths[i].item()
        prompt_ids  = student_prompts[i, :actual_len].unsqueeze(0)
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
        all_completions.append(output[0, actual_len:])

    max_comp_len = max(c.shape[0] for c in all_completions)
    comp_ids = torch.full((len(all_completions), max_comp_len), pad_id,
                           dtype=torch.long, device=device)
    for i, c in enumerate(all_completions):
        comp_ids[i, :c.shape[0]] = c
    return comp_ids


# ── Training step ─────────────────────────────────────────────────────────────

def ec_opsd_training_step(model, batch, args, tokenizer, accelerator):
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    # Phase 1: on-policy generation
    model.eval()
    unwrapped = accelerator.unwrap_model(model)
    with torch.no_grad():
        comp_ids = generate_completions(
            unwrapped,
            batch["student_prompts"],
            batch["student_attn_mask"],
            batch["student_prompt_lengths"],
            args, tokenizer,
        )
    model.train()

    B, comp_len = comp_ids.shape

    # Phase 2: build full sequences
    s_prompt = batch["student_prompts"]
    t_prompt = batch["teacher_prompts"]

    s_full = torch.cat([s_prompt, comp_ids], dim=1)
    t_full = torch.cat([t_prompt, comp_ids], dim=1)

    s_attn = (s_full != pad_id).long()
    t_attn = (t_full != pad_id).long()

    # Labels: -100 on prompt tokens, actual token ids on completion tokens
    labels = torch.full_like(s_full, -100)
    s_len  = s_prompt.shape[1]
    labels[:, s_len:] = comp_ids
    labels[:, s_len:][comp_ids == pad_id] = -100   # mask padding in completion slice

    # Phase 3: student forward (with grad)
    s_out = model(input_ids=s_full, attention_mask=s_attn)
    student_logits = s_out.logits[:, s_len - 1: s_len - 1 + comp_len, :]

    # Phase 4: teacher forward (no grad)
    t_len = t_prompt.shape[1]
    with torch.no_grad():
        t_out = model(input_ids=t_full, attention_mask=t_attn)
        teacher_logits = t_out.logits[:, t_len - 1: t_len - 1 + comp_len, :]

    # Phase 5: JSD loss
    comp_labels = labels[:, s_len:]
    loss = generalized_jsd_loss(
        student_logits, teacher_logits, comp_labels,
        beta=args.beta,
        temperature=args.temperature,
        token_clip=args.jsd_token_clip,
    )
    return loss


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path",   type=str, required=True)
    p.add_argument("--data_dir",     type=str, required=True)
    p.add_argument("--rollout_dir",  type=str, required=True,
                   help="Directory containing rollout parquet files")
    p.add_argument("--output_dir",   type=str, required=True)

    # Training
    p.add_argument("--num_train_epochs",         type=int,   default=1)
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate",            type=float, default=5e-6)
    p.add_argument("--warmup_ratio",             type=float, default=0.05)
    p.add_argument("--max_grad_norm",            type=float, default=0.1)
    p.add_argument("--weight_decay",             type=float, default=0.0)

    # Generation
    p.add_argument("--max_completion_length",    type=int,   default=1024)
    p.add_argument("--max_prompt_length",        type=int,   default=1024)
    p.add_argument("--temperature",              type=float, default=1.0)
    p.add_argument("--top_p",                    type=float, default=0.95)
    p.add_argument("--top_k",                    type=int,   default=20)

    # JSD
    p.add_argument("--beta",                     type=float, default=0.5)
    p.add_argument("--jsd_token_clip",           type=float, default=0.05)

    # Logging / saving
    p.add_argument("--logging_steps",            type=int,   default=1)
    p.add_argument("--eval_steps",               type=int,   default=50)
    p.add_argument("--save_steps",               type=int,   default=50)
    p.add_argument("--max_error_tokens",         type=int,   default=300,
                   help="Max words to keep from error trajectory in teacher context")
    p.add_argument("--seed",                     type=int,   default=42)
    p.add_argument("--no_wandb",                 action="store_true")
    p.add_argument("--wandb_project",            type=str,   default="z_guided_ec_opsd")
    p.add_argument("--run_name",                 type=str,   default="ec_opsd")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    use_wandb = (not args.no_wandb and
                 os.environ.get("WANDB_DISABLED", "").lower() not in ("true", "1"))
    log_with = ["wandb"] if use_wandb else []

    accelerator = Accelerator(mixed_precision="bf16", log_with=log_with)
    if use_wandb:
        accelerator.init_trackers(args.wandb_project, config=vars(args),
                                   init_kwargs={"wandb": {"name": args.run_name}})

    print("=" * 60)
    print("EC-OPSD Training — NuminaMath")
    print(f"  Model:       {args.model_path}")
    print(f"  Rollouts:    {args.rollout_dir}")
    print(f"  Output:      {args.output_dir}")
    print(f"  beta={args.beta}, token_clip={args.jsd_token_clip}, temp={args.temperature}")
    print("=" * 60)

    # Load tokenizer + model
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # Datasets
    train_ds = ECOPSDDataset(args.data_dir, args.rollout_dir, split="train",
                              max_error_tokens=args.max_error_tokens)
    val_ds   = ECOPSDDataset(args.data_dir, args.rollout_dir, split="val",
                              max_error_tokens=args.max_error_tokens)

    collator = ECOPSDCollator(tokenizer, max_prompt_length=args.max_prompt_length)

    train_loader = DataLoader(train_ds, batch_size=args.per_device_train_batch_size,
                               shuffle=True, collate_fn=collator, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.per_device_train_batch_size,
                               shuffle=False, collate_fn=collator, drop_last=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    batches_per_epoch = len(train_loader)
    total_opt_steps = math.ceil(batches_per_epoch / args.gradient_accumulation_steps) \
                      * args.num_train_epochs
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))

    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    print(f"\n  Train batches/epoch:  {batches_per_epoch}")
    print(f"  Optimizer steps:      {total_opt_steps}")
    print(f"  Warmup steps:         {warmup_steps}")
    print(f"  Effective batch:      {args.per_device_train_batch_size * args.gradient_accumulation_steps}\n")

    best_val_loss = float("inf")
    opt_step = 0
    import time

    for epoch in range(args.num_train_epochs):
        model.train()
        accum_loss = 0.0
        t0 = time.time()

        for micro_step, batch in enumerate(train_loader):
            loss = ec_opsd_training_step(model, batch, args, tokenizer, accelerator)
            loss = loss / args.gradient_accumulation_steps
            accelerator.backward(loss)
            accum_loss += loss.item()

            if (micro_step + 1) % args.gradient_accumulation_steps == 0:
                accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % args.logging_steps == 0:
                    elapsed = time.time() - t0
                    lr = scheduler.get_last_lr()[0]
                    print(f"  [step {opt_step:5d}/{total_opt_steps}] "
                          f"loss={accum_loss:.4f}  lr={lr:.2e}  t={elapsed:.1f}s",
                          flush=True)
                    if use_wandb:
                        accelerator.log({"train/loss": accum_loss,
                                          "train/lr": lr}, step=opt_step)
                    accum_loss = 0.0
                    t0 = time.time()

                # Eval
                if opt_step % args.eval_steps == 0:
                    model.eval()
                    val_losses = []
                    for vbatch in val_loader:
                        with torch.no_grad():
                            vl = ec_opsd_training_step(
                                model, vbatch, args, tokenizer, accelerator
                            )
                        val_losses.append(vl.item())
                    val_loss = sum(val_losses) / len(val_losses) if val_losses else float("nan")
                    print(f"  [eval  step {opt_step}] val_loss={val_loss:.4f}", flush=True)
                    if use_wandb:
                        accelerator.log({"eval/val_loss": val_loss}, step=opt_step)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_dir = os.path.join(args.output_dir, "best")
                        os.makedirs(best_dir, exist_ok=True)
                        accelerator.unwrap_model(model).save_pretrained(best_dir)
                        tokenizer.save_pretrained(best_dir)
                    model.train()

                # Save checkpoint
                if opt_step % args.save_steps == 0:
                    ckpt_dir = os.path.join(args.output_dir, f"global_step_{opt_step}")
                    os.makedirs(ckpt_dir, exist_ok=True)
                    accelerator.unwrap_model(model).save_pretrained(ckpt_dir)
                    tokenizer.save_pretrained(ckpt_dir)

        print(f"\n[Epoch {epoch+1}/{args.num_train_epochs} done]\n")

    # Final save
    final_dir = os.path.join(args.output_dir, f"global_step_{opt_step}")
    os.makedirs(final_dir, exist_ok=True)
    accelerator.unwrap_model(model).save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\n[DONE] Final checkpoint → {final_dir}")
    print(f"       Best val_loss={best_val_loss:.4f}")
    if use_wandb:
        accelerator.end_training()


if __name__ == "__main__":
    main()
