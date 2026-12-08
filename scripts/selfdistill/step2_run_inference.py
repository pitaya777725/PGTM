"""
Step 2: Offline self-distillation inference using vLLM.

For each prompt in selfdistill_prompts_*.jsonl (question + expert CoT hint),
we ask the 1.5B model to generate its own solution. The model sees the expert
CoT only during this generation step — the resulting (question, model_response)
pairs are used for SFT without the expert CoT hint.

With --n_samples > 1 (rejection-sampling mode), multiple responses are
generated per question and saved as a list. Step 3 will then pick the best
correct one per question.

Output (single): data/numina/selfdistill_responses_{split}.jsonl
Output (multi):  data/numina/selfdistill_responses_rs_{split}.jsonl
"""

import argparse
import json
from pathlib import Path

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


def load_prompts(path: str) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def build_prompt_strings(items: list[dict], tokenizer, max_prompt_len: int = None) -> list[str]:
    """Apply chat template to convert messages to strings.

    If max_prompt_len is set, prompts longer than this limit are truncated by
    keeping the first (max_prompt_len - 256) tokens plus the last 256 tokens,
    so that the question at the end of hint prompts is always preserved.
    """
    prompts = []
    n_truncated = 0
    for item in items:
        text = tokenizer.apply_chat_template(
            item["messages"],
            add_generation_prompt=True,
            tokenize=False,
        )
        if max_prompt_len is not None:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) > max_prompt_len:
                keep_end = min(256, max_prompt_len // 4)
                keep_start = max_prompt_len - keep_end
                ids = ids[:keep_start] + ids[-keep_end:]
                text = tokenizer.decode(ids, skip_special_tokens=False)
                n_truncated += 1
        prompts.append(text)
    if n_truncated:
        print(f"[WARN] Truncated {n_truncated}/{len(items)} prompts to fit within {max_prompt_len} tokens.")
    return prompts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str,
                        default="/home/gwj_sdc/zyh/GFT/models/Qwen2.5-Math-1.5B")
    parser.add_argument("--input_dir", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/numina")
    parser.add_argument("--output_dir", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/numina")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Temperature for generation (>0 for diversity)")
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    parser.add_argument("--max_model_len", type=int, default=4096,
                        help="Maximum sequence length for the model (prompt + generation). "
                             "Increase to 8192 when using hint prompts that include expert CoT.")
    parser.add_argument("--batch_size", type=int, default=512,
                        help="Number of prompts to send per vLLM batch")
    parser.add_argument("--n_samples", type=int, default=1,
                        help="Number of responses to generate per prompt (>1 = rejection-sampling mode)")
    parser.add_argument("--input_prefix", type=str, default="selfdistill_prompts",
                        help="Prefix for input prompt files (and derived output files). "
                             "e.g. 'selfdistill_prompts' or 'selfdistill_hint_prompts'")
    parser.add_argument("--output_prefix", type=str, default=None,
                        help="Override the output file prefix (default: derived from input_prefix "
                             "by replacing '_prompts' with '_responses'). "
                             "Use to avoid overwriting results from a different model, "
                             "e.g. 'selfdistill_hint_7b_responses' for 7B model.")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading tokenizer from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)

    print(f"[INFO] Loading vLLM model {args.model_path}")
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
    )

    eos = tokenizer.eos_token or "<|im_end|>"
    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop=[eos],
        n=args.n_samples,
    )
    multi = args.n_samples > 1
    if multi:
        print(f"[INFO] Rejection-sampling mode: generating {args.n_samples} responses per prompt")

    output_prefix = args.output_prefix if args.output_prefix else args.input_prefix.replace("_prompts", "_responses")

    for split in args.splits:
        prompt_file = in_dir / f"{args.input_prefix}_{split}.jsonl"
        if not prompt_file.exists():
            print(f"[WARN] {prompt_file} not found, skipping.")
            continue

        items = load_prompts(str(prompt_file))
        print(f"\n[INFO] Split={split}: {len(items)} prompts")

        max_prompt_len = args.max_model_len - args.max_tokens
        prompt_strings = build_prompt_strings(items, tokenizer, max_prompt_len=max_prompt_len)

        all_outputs = []
        for start in range(0, len(prompt_strings), args.batch_size):
            end = min(start + args.batch_size, len(prompt_strings))
            batch_prompts = prompt_strings[start:end]
            print(f"  Batch {start}-{end} / {len(prompt_strings)} ...")
            outputs = llm.generate(batch_prompts, sampling_params)
            for item, out in zip(items[start:end], outputs):
                record = {
                    "idx": item["idx"],
                    "question": item["question"],
                    "ground_truth": item["ground_truth"],
                    "source": item["source"],
                }
                if "expert_cot" in item:
                    record["expert_cot"] = item["expert_cot"]
                if multi:
                    record["responses"] = [o.text.strip() for o in out.outputs]
                else:
                    record["response"] = out.outputs[0].text.strip()
                all_outputs.append(record)

        suffix = "_rs" if multi else ""
        out_path = out_dir / f"{output_prefix}{suffix}_{split}.jsonl"
        with open(out_path, "w") as f:
            for item in all_outputs:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[INFO] Saved {len(all_outputs)} responses to {out_path}")

    print("\n[DONE] Step 2 complete.")
    print("Next: run step3_build_sft_data.py to filter and build SFT parquets.")


if __name__ == "__main__":
    main()

