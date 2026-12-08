"""
Step 3: Generate EC teacher solutions conditioned on experience summary.

For questions with quality experience summaries, the teacher (same model)
solves the problem guided by the summary. We keep questions where at least
one solution is correct.

Input:
  data/ec_validation/experience_summaries_{train,val}.jsonl

Output:
  data/ec_validation/ec_solutions_{train,val}.jsonl
  Fields: {idx, question, ground_truth, expert_cot,
           experience_summary, ec_solutions: [str,...],
           best_ec_solution: str,  # longest correct solution
           ec_correct_count: int}

Only questions with ec_correct_count >= 1 are written.
"""

import argparse
import json
import re
from pathlib import Path

from vllm import LLM, SamplingParams


# ---------------------------------------------------------------------------
# Answer verification (simple boxed match — fast filter)
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str:
    idx = text.rfind(r"\boxed")
    if idx < 0:
        return ""
    i, depth, right = idx, 0, None
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                right = j
                break
    if right is None:
        return ""
    return text[idx + len(r"\boxed{"):right]


def is_correct(response: str, ground_truth: str) -> bool:
    pred = extract_boxed(response).strip().replace(" ", "").lower()
    gt = str(ground_truth).strip().replace(" ", "").lower()
    return bool(pred) and pred == gt


def has_code(text: str) -> bool:
    return "```python" in text or "import " in text or "def " in text


# ---------------------------------------------------------------------------
# EC teacher prompt (ECSD §4.2.1 Step 2)
# ---------------------------------------------------------------------------

def build_ec_teacher_prompt(question: str, experience_summary: str) -> str:
    return (
        f"Problem: {question}\n\n"
        f"=== Problem-Solving Experience ===\n"
        f"{experience_summary}\n\n"
        f"Based on the experience above, solve this problem step by step using your "
        f"own reasoning. Put your final answer within \\boxed{{}}."
    )


# ---------------------------------------------------------------------------
# Standard student prompt (same as eval — used as SFT input)
# ---------------------------------------------------------------------------

STUDENT_PROMPT = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_dir", default="data/ec_validation")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--input_prefix", default="experience_summaries",
                        help="Input file prefix: {input_prefix}_{split}.jsonl")
    parser.add_argument("--output_suffix", default="",
                        help="Suffix appended to ec_solutions output: ec_solutions{output_suffix}_{split}.jsonl")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--n_samples", type=int, default=8)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Questions per vLLM batch (total seqs = batch*n_samples)")
    parser.add_argument("--skip_failed_summaries", action="store_true", default=True,
                        help="Skip questions where summary quality=fail")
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
        n=args.n_samples,
    )

    for split in args.splits:
        inp = data_dir / f"{args.input_prefix}_{split}.jsonl"
        out = data_dir / f"ec_solutions{args.output_suffix}_{split}.jsonl"
        if not inp.exists():
            print(f"[WARN] {inp} not found, skipping.")
            continue

        items = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]
        if args.skip_failed_summaries:
            items = [it for it in items if it.get("summary_quality") == "pass"]
        print(f"\n[{split}] {len(items)} questions with quality summaries")

        tokenizer = llm.get_tokenizer()

        # Build teacher prompts (with experience summary)
        prompts = []
        for it in items:
            msg = [{"role": "user",
                    "content": build_ec_teacher_prompt(it["question"], it["experience_summary"])}]
            prompt = tokenizer.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True
            )
            prompts.append(prompt)

        # Batch inference
        all_outputs = []  # list of list[str]
        for i in range(0, len(prompts), args.batch_size):
            batch = prompts[i:i + args.batch_size]
            outputs = llm.generate(batch, sampling_params)
            for out_obj in outputs:
                all_outputs.append([o.text.strip() for o in out_obj.outputs])
            print(f"  [{split}] {min(i+args.batch_size, len(prompts))}/{len(prompts)}")

        # Filter and write
        n_covered = 0
        n_total = 0
        n_correct_total = 0
        with open(out, "w") as f:
            for it, solutions in zip(items, all_outputs):
                n_total += 1
                gt = it["ground_truth"]
                correct_sols = [
                    s for s in solutions
                    if is_correct(s, gt) and not has_code(s)
                ]
                if not correct_sols:
                    continue
                # Best = longest correct solution
                best = max(correct_sols, key=len)
                record = {
                    "idx": it["idx"],
                    "question": it["question"],
                    "ground_truth": gt,
                    "source": it["source"],
                    "expert_cot": it["expert_cot"],
                    "experience_summary": it["experience_summary"],
                    "ec_solutions": solutions,
                    "best_ec_solution": best,
                    "ec_correct_count": len(correct_sols),
                    "ec_pass_rate": len(correct_sols) / len(solutions),
                    # SFT fields (standard prompt, no hint)
                    "prompt": STUDENT_PROMPT.format(question=it["question"]),
                }
                # Preserve SD-specific fields from partial questions if present
                if "best_sd_solution" in it:
                    record["best_sd_solution"] = it["best_sd_solution"]
                if "pass_rate" in it:
                    record["pass_rate"] = it["pass_rate"]
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_covered += 1
                n_correct_total += len(correct_sols)

        print(f"  [{split}] coverage: {n_covered}/{n_total} "
              f"({n_covered/n_total*100:.1f}%) questions have ≥1 correct EC solution")
        if n_covered > 0:
            print(f"  [{split}] avg correct per covered question: "
                  f"{n_correct_total/n_covered:.2f}/{args.n_samples}")
        print(f"  → saved to {out}")


if __name__ == "__main__":
    main()
