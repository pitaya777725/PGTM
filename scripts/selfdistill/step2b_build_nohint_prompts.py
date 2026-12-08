"""
Method A - Step 2b: Build standard (no-hint) prompt files from existing hint prompt data.

Reads:  data/numina_hint/selfdistill_hint_prompts_{train,val}.jsonl
Writes: data/numina_hint/selfdistill_nohint_prompts_{train,val}.jsonl

Each output item keeps the same fields (idx, question, ground_truth, source, expert_cot)
but 'messages' uses the standard math question template (no expert CoT), so that
Stage B vLLM inference exactly mirrors evaluation conditions.

This is Method A of the hint-decoupling strategy: verify that Stage A's high-quality
hint-guided solutions are actually reproducible without the hint before using them for SFT.
"""

import argparse
import json
from pathlib import Path


MATH_USER_TEMPLATE = (
    "{question} Let's think step by step and output the final answer within \\boxed{{}}."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/numina_hint")
    parser.add_argument("--output_dir", type=str,
                        default="/home/gwj_sdc/zyh/z_guided/data/numina_hint")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        in_path = in_dir / f"selfdistill_hint_prompts_{split}.jsonl"
        if not in_path.exists():
            print(f"[WARN] {in_path} not found, skipping.")
            continue

        items = []
        with open(in_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))

        out_items = []
        for item in items:
            user_content = MATH_USER_TEMPLATE.format(question=item["question"])
            out_items.append({
                "idx": item["idx"],
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "source": item["source"],
                "expert_cot": item.get("expert_cot", ""),
                "messages": [{"role": "user", "content": user_content}],
            })

        out_path = out_dir / f"selfdistill_nohint_prompts_{split}.jsonl"
        with open(out_path, "w") as f:
            for item in out_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[{split}] {len(out_items)} prompts -> {out_path}")

    print("[DONE] Standard (no-hint) prompts created.")
    print("Next: run Stage B inference (same questions, no hint):")
    print("  python scripts/selfdistill/step2_run_inference.py \\")
    print("    --input_dir data/numina_hint --output_dir data/numina_hint \\")
    print("    --input_prefix selfdistill_nohint_prompts \\")
    print("    --n_samples 5 --temperature 0.4 --batch_size 64")


if __name__ == "__main__":
    main()
