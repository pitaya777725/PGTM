"""
Step 1: Build EC prompts for experience summary generation.

Reads Stage B no-hint rollouts, identifies hard questions (pass@5=0),
selects representative error trajectories per question (ECSD §5.1 logic),
and writes experience-summary prompts + metadata to JSONL.

Input:
  data/numina_hint/selfdistill_nohint_responses_rs_{train,val}.jsonl
  Format per line: {idx, question, ground_truth, source, expert_cot, responses: [str, ...]}

Output:
  data/ec_validation/hard_questions_{train,val}.jsonl
    {idx, question, ground_truth, source, expert_cot,
     error_trajectories: [str, ...],   # selected error trajectories
     experience_summary_prompt: str}   # ready-to-use prompt for step2
"""

import argparse
import json
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Answer extraction (simple boxed, fallback to last number)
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


def normalize_answer(s: str) -> str:
    return s.strip().replace(" ", "").lower()


def is_correct(response: str, ground_truth: str) -> bool:
    pred = normalize_answer(extract_boxed(response))
    gt = normalize_answer(str(ground_truth))
    return bool(pred) and pred == gt


# ---------------------------------------------------------------------------
# Error trajectory selection (ECSD §5.1)
# ---------------------------------------------------------------------------

def select_error_trajectories(
    wrong_responses: list[str],
    max_trajectories: int = 2,
    max_chars: int = 2000,
) -> list[str]:
    """
    Group by final wrong answer, pick the longest from each group, keep top-k.
    Uses char-level truncation (no tokenizer dependency at this stage).
    """
    if not wrong_responses:
        return []

    # Group by wrong answer
    groups: dict[str, list[str]] = {}
    for resp in wrong_responses:
        ans = normalize_answer(extract_boxed(resp)) or "NO_ANSWER"
        # Use full response as trajectory (reasoning is all of it)
        reasoning = resp.strip()
        if ans not in groups:
            groups[ans] = []
        groups[ans].append(reasoning)

    # Pick longest from each group
    representatives = [max(g, key=len) for g in groups.values()]

    # Sort by length desc, take top-k
    representatives.sort(key=len, reverse=True)
    representatives = representatives[:max_trajectories]

    # Truncate
    return [r[:max_chars] + ("..." if len(r) > max_chars else "") for r in representatives]


# ---------------------------------------------------------------------------
# Experience summary prompt (ECSD prompts.py style)
# ---------------------------------------------------------------------------

EXPERIENCE_SUMMARY_SYSTEM = (
    "You are an expert math tutor. Analyze the student's incorrect attempt(s), "
    "compare with the correct answer, and provide a concise summary of the key "
    "mistakes and correct insights. Do NOT simply restate the correct solution steps."
)


def build_experience_summary_prompt(
    question: str,
    error_trajectories: list[str],
    ground_truth: str,
) -> str:
    attempts = ""
    for i, traj in enumerate(error_trajectories, 1):
        if len(error_trajectories) > 1:
            attempts += f"\n--- Attempt {i} ---\n{traj}\n"
        else:
            attempts += f"\n{traj}\n"

    return (
        f"Problem: {question}\n\n"
        f"=== Student's Incorrect Attempt(s) ===\n{attempts}\n"
        f"=== Correct Answer ===\n{ground_truth}\n\n"
        f"Please analyze where the attempt(s) went wrong and what the correct "
        f"approach should be. Summarize the key mistake(s) and insight(s) in your "
        f"own words. Do NOT simply restate specific steps of the correct solution."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process_split(
    input_path: Path,
    output_path: Path,
    max_trajectories: int,
    max_chars: int,
):
    items = [json.loads(l) for l in input_path.read_text().splitlines() if l.strip()]

    hard_items = []
    skipped_easy = 0

    for it in items:
        responses = it["responses"]  # list[str]
        gt = it["ground_truth"]

        wrong = [r for r in responses if not is_correct(r, gt)]
        correct = [r for r in responses if is_correct(r, gt)]

        # Only keep hard questions (pass@k=0)
        if correct:
            skipped_easy += 1
            continue

        error_trajs = select_error_trajectories(
            wrong, max_trajectories=max_trajectories, max_chars=max_chars
        )
        if not error_trajs:
            skipped_easy += 1
            continue

        summary_prompt = build_experience_summary_prompt(
            question=it["question"],
            error_trajectories=error_trajs,
            ground_truth=str(gt),
        )

        hard_items.append({
            "idx": it["idx"],
            "question": it["question"],
            "ground_truth": it["ground_truth"],
            "source": it["source"],
            "expert_cot": it["expert_cot"],
            "error_trajectories": error_trajs,
            "experience_summary_prompt": summary_prompt,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for item in hard_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[{input_path.name}] total={len(items)}, hard={len(hard_items)}, "
          f"skipped_easy={skipped_easy}")
    print(f"  → saved to {output_path}")
    return len(hard_items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/numina_hint")
    parser.add_argument("--output_dir", default="data/ec_validation")
    parser.add_argument("--max_trajectories", type=int, default=2)
    parser.add_argument("--max_chars", type=int, default=2000,
                        help="Max chars per error trajectory (rough token limit ~500t)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)

    for split in ("train", "val"):
        inp = data_dir / f"selfdistill_nohint_responses_rs_{split}.jsonl"
        out = out_dir / f"hard_questions_{split}.jsonl"
        if not inp.exists():
            print(f"[WARN] {inp} not found, skipping.")
            continue
        process_split(inp, out, args.max_trajectories, args.max_chars)


if __name__ == "__main__":
    main()
