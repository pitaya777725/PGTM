"""Generate multi-sample rollouts (n=K) for each problem and split by correctness.

This script is a small-scale utility to validate ECSD's "learn from mistakes" pipeline.
It:
  1) loads the expert dataset parquet
  2) generates K answers per question using vLLM
  3) verifies correctness via ecsd.utils.reward.verify_answer
  4) saves raw rollouts + three splits: all_wrong / partial / all_correct

All outputs are written under the provided --out_dir (recommend under ECSD/).
"""

import argparse
import json
import os
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


def _get_prompt_templates() -> dict[str, tuple[str, str, str]]:
    # Keep aligned with GFT/data_preprocess/data_generation.py
    return {
        "qwen25-math-cot": (
            "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
            "<|im_start|>user\n{input}<|im_end|>\n"
            "<|im_start|>assistant\n",
            "{output}",
            "\n\n",
        ),
    }


def _iter_parquet_range(dataset_path: str, start: int, end: int):
    pf = pq.ParquetFile(dataset_path)
    seen = 0
    for rg in range(pf.num_row_groups):
        table = pf.read_row_group(rg)
        n = table.num_rows
        rg_start = seen
        rg_end = seen + n
        seen = rg_end

        # no overlap
        if rg_end <= start:
            continue
        if rg_start >= end:
            break

        # slice inside row group
        slice_start = max(0, start - rg_start)
        slice_end = min(n, end - rg_start)
        yield table.slice(slice_start, slice_end - slice_start)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)

    p.add_argument("--gpus", type=int, default=1, help="vLLM tensor_parallel_size")
    p.add_argument("--sample_num", type=int, default=8)
    p.add_argument("--prompt_type", type=str, default="qwen25-math-cot")

    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_tokens", type=int, default=4096)

    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--st", type=int, default=0)
    p.add_argument("--en", type=int, default=512)

    p.add_argument(
        "--save_jsonl",
        action="store_true",
        help="Also save raw jsonl in addition to parquet.",
    )
    p.add_argument(
        "--write_back_to_extra_info",
        action="store_true",
        help="Write generated answers back into parquet as extra_info.model_answer.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    from vllm import LLM, SamplingParams
    from ecsd.utils.reward import verify_answer

    templates = _get_prompt_templates()
    if args.prompt_type not in templates:
        raise ValueError(f"Unknown prompt_type={args.prompt_type}. Available: {list(templates.keys())}")

    prefix, _, _suffix = templates[args.prompt_type]

    # Init vLLM
    llm = LLM(
        model=args.model_path,
        tokenizer=args.model_path,
        tensor_parallel_size=args.gpus,
        gpu_memory_utilization=0.9,
        max_model_len=max(4096, args.max_tokens),
        trust_remote_code=True,
    )

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        n=1,
    )

    raw_jsonl_path = os.path.join(args.out_dir, "rollouts.jsonl")

    rows: list[dict[str, Any]] = []

    # Iterate parquet in range without pandas
    pending_prompts: list[str] = []
    pending_meta: list[dict[str, Any]] = []

    def flush_batch():
        if not pending_prompts:
            return

        # Repeat prompts sample_num times (same as your师兄脚本)
        prompts_repeated = [p for p in pending_prompts for _ in range(args.sample_num)]

        outputs = llm.generate(prompts_repeated, sampling)
        outputs = sorted(outputs, key=lambda x: int(x.request_id))
        texts = [o.outputs[0].text for o in outputs]

        # regroup
        for i, meta in enumerate(pending_meta):
            completions = texts[i * args.sample_num : (i + 1) * args.sample_num]
            rewards = [float(verify_answer(c, meta["ground_truth"])) for c in completions]
            correct = sum(1 for r in rewards if r > 0)
            pass_rate = correct / max(1, len(rewards))

            row = {
                "index": meta["index"],
                "question": meta["question"],
                "ground_truth": meta["ground_truth"],
                "completions": completions,
                "rewards": rewards,
                "pass_rate": pass_rate,
            }
            rows.append(row)

            if args.save_jsonl:
                with open(raw_jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        pending_prompts.clear()
        pending_meta.clear()

    total_target = max(0, args.en - args.st)
    processed = 0

    for table in _iter_parquet_range(args.dataset, args.st, args.en):
        extra_info = table.column("extra_info")
        for i in range(table.num_rows):
            ei = extra_info[i].as_py()
            q = ei.get("question", "")
            a = ei.get("answer", "")
            idx = int(ei.get("index", args.st + processed))

            prompt = prefix.format(input=q)
            pending_prompts.append(prompt)
            pending_meta.append({"index": idx, "question": q, "ground_truth": a})

            if len(pending_prompts) >= args.batch_size:
                flush_batch()

            processed += 1

    flush_batch()

    # Save parquet outputs
    raw_parquet = os.path.join(args.out_dir, "rollouts.parquet")
    all_wrong_parquet = os.path.join(args.out_dir, "all_wrong.parquet")
    partial_parquet = os.path.join(args.out_dir, "partial.parquet")
    all_correct_parquet = os.path.join(args.out_dir, "all_correct.parquet")
    merged_parquet = os.path.join(args.out_dir, "merged_with_model_answer.parquet")

    raw_table = pa.Table.from_pylist(rows)
    pq.write_table(raw_table, raw_parquet)

    all_wrong = [r for r in rows if r["pass_rate"] == 0.0]
    partial = [r for r in rows if 0.0 < r["pass_rate"] < 1.0]
    all_correct = [r for r in rows if r["pass_rate"] >= 1.0]

    if all_wrong:
        pq.write_table(pa.Table.from_pylist(all_wrong), all_wrong_parquet)
    if partial:
        pq.write_table(pa.Table.from_pylist(partial), partial_parquet)
    if all_correct:
        pq.write_table(pa.Table.from_pylist(all_correct), all_correct_parquet)

    # Optionally write back into extra_info.model_answer for the selected slice
    if args.write_back_to_extra_info:
        merged_rows: list[dict[str, Any]] = []
        idx_to_answers = {r["index"]: r["completions"] for r in rows}

        for table in _iter_parquet_range(args.dataset, args.st, args.en):
            table_py = table.to_pylist()
            for rec in table_py:
                ei = rec.get("extra_info") or {}
                idx = int(ei.get("index", -1))
                if idx in idx_to_answers:
                    ei = dict(ei)
                    ei["model_answer"] = idx_to_answers[idx]
                    rec["extra_info"] = ei
                merged_rows.append(rec)

        pq.write_table(pa.Table.from_pylist(merged_rows), merged_parquet)
        print(f"saved merged dataset slice with extra_info.model_answer: {merged_parquet}")

    print("\n==== Done ====")
    print(f"model: {args.model_path}")
    print(f"dataset: {args.dataset}")
    print(f"range: [{args.st}, {args.en})  (processed={len(rows)})")
    print(f"out_dir: {args.out_dir}")
    print(f"saved: {raw_parquet}")
    print(f"all_wrong: {len(all_wrong)}")
    print(f"partial: {len(partial)}")
    print(f"all_correct: {len(all_correct)}")


if __name__ == "__main__":
    main()
