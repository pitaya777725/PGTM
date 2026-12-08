"""
Step 2: Generate experience summaries via vLLM.

For each hard question, use the model to generate an experience summary
from its own error trajectories. This is the "reflection" step — the model
analyzes its own mistakes before attempting to solve again.

Input:
  data/ec_validation/hard_questions_{train,val}.jsonl
  Fields: {idx, question, ground_truth, expert_cot, error_trajectories,
           experience_summary_prompt}

Output:
  data/ec_validation/experience_summaries_{train,val}.jsonl
  Adds: {experience_summary: str, summary_quality: "pass"|"fail", fail_reason: str}

Quality filter (ECSD §5.3):
  - length >= 30 words
  - 4-gram overlap with ground_truth < 0.5  (not just copying answer)
"""

import argparse
import json
import re
from pathlib import Path

from vllm import LLM, SamplingParams


# ---------------------------------------------------------------------------
# Quality filter
# ---------------------------------------------------------------------------

def ngram_overlap(a: str, b: str, n: int = 4) -> float:
    wa, wb = a.lower().split(), b.lower().split()
    if len(wa) < n or len(wb) < n:
        return 0.0
    ga = {tuple(wa[i:i+n]) for i in range(len(wa)-n+1)}
    gb = {tuple(wb[i:i+n]) for i in range(len(wb)-n+1)}
    return len(ga & gb) / len(ga) if ga else 0.0


def filter_summary(summary: str, ground_truth: str, min_words: int = 30) -> tuple[bool, str]:
    words = summary.split()
    if len(words) < min_words:
        return False, f"too_short ({len(words)} words)"
    overlap = ngram_overlap(summary, str(ground_truth))
    if overlap > 0.5:
        return False, f"high_overlap (bleu4={overlap:.3f})"
    return True, "pass"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_dir", default="data/ec_validation")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--input_prefix", default="hard_questions",
                        help="Input file prefix: {input_prefix}_{split}.jsonl")
    parser.add_argument("--output_prefix", default="experience_summaries",
                        help="Output file prefix: {output_prefix}_{split}.jsonl")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    print(f"[INFO] Loading model: {args.model_path}")
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        n=1,
    )

    for split in args.splits:
        inp = data_dir / f"{args.input_prefix}_{split}.jsonl"
        out = data_dir / f"{args.output_prefix}_{split}.jsonl"
        if not inp.exists():
            print(f"[WARN] {inp} not found, skipping.")
            continue

        items = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]
        print(f"\n[{split}] {len(items)} hard questions")

        # Build prompts (use chat template)
        tokenizer = llm.get_tokenizer()
        prompts = []
        for it in items:
            messages = [
                {"role": "user", "content": it["experience_summary_prompt"]}
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts.append(prompt)

        # Batch inference
        results = []
        for i in range(0, len(prompts), args.batch_size):
            batch = prompts[i:i + args.batch_size]
            outputs = llm.generate(batch, sampling_params)
            for out_obj in outputs:
                results.append(out_obj.outputs[0].text.strip())
            print(f"  [{split}] {min(i+args.batch_size, len(prompts))}/{len(prompts)}")

        # Write output with quality filter
        n_pass, n_fail = 0, 0
        with open(out, "w") as f:
            for it, summary in zip(items, results):
                ok, reason = filter_summary(summary, it["ground_truth"])
                record = {**it, "experience_summary": summary,
                          "summary_quality": "pass" if ok else "fail",
                          "fail_reason": "" if ok else reason}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                if ok:
                    n_pass += 1
                else:
                    n_fail += 1

        print(f"  [{split}] summary quality: pass={n_pass}, fail={n_fail} "
              f"({n_pass/(n_pass+n_fail)*100:.1f}% pass rate)")
        print(f"  → saved to {out}")


if __name__ == "__main__":
    main()
