"""
Step 1b: Build EC prompts for PARTIAL questions (0 < pass@5 < 1).

For questions where the model sometimes succeeds and sometimes fails,
we can use the wrong responses as error trajectories to build experience
summaries — then compare EC teacher solution vs standard SD solution.

Input:
  data/numina_hint/selfdistill_nohint_responses_rs_{train,val}.jsonl

Output:
  data/ec_validation/partial_questions_{train,val}.jsonl
  Added fields vs hard_questions:
    - correct_responses: list[str]   (Stage B correct responses)
    - best_sd_solution: str          (longest correct Stage B response → SD-SFT target)
    - pass_rate: float               (fraction correct out of 5)
    - experience_summary_prompt: str (same format, uses wrong responses)
"""

import argparse
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Answer extraction helpers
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


# ---------------------------------------------------------------------------
# Error trajectory selection (same as step1)
# ---------------------------------------------------------------------------

def select_error_trajectories(
    wrong_responses: list[str],
    max_trajectories: int = 2,
    max_chars: int = 2000,
) -> list[str]:
    if not wrong_responses:
        return []
    groups: dict[str, list[str]] = {}
    for resp in wrong_responses:
        ans = extract_boxed(resp).strip().replace(" ", "").lower() or "NO_ANSWER"
        if ans not in groups:
            groups[ans] = []
        groups[ans].append(resp.strip())
    representatives = [max(g, key=len) for g in groups.values()]
    representatives.sort(key=len, reverse=True)
    representatives = representatives[:max_trajectories]
    return [r[:max_chars] + ("..." if len(r) > max_chars else "") for r in representatives]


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

    partial_items = []
    skipped_all_wrong = 0
    skipped_all_correct = 0

    for it in items:
        responses = it["responses"]
        gt = it["ground_truth"]

        correct = [r for r in responses if is_correct(r, gt)]
        wrong = [r for r in responses if not is_correct(r, gt)]

        # Only keep partial questions (both correct and wrong exist)
        if not correct:
            skipped_all_wrong += 1
            continue
        if not wrong:
            skipped_all_correct += 1
            continue

        error_trajs = select_error_trajectories(
            wrong, max_trajectories=max_trajectories, max_chars=max_chars
        )

        summary_prompt = build_experience_summary_prompt(
            question=it["question"],
            error_trajectories=error_trajs,
            ground_truth=str(gt),
        )

        # Best SD solution = longest correct Stage B response
        best_sd = max(correct, key=len)

        partial_items.append({
            "idx": it["idx"],
            "question": it["question"],
            "ground_truth": gt,
            "source": it["source"],
            "expert_cot": it["expert_cot"],
            "pass_rate": len(correct) / len(responses),
            "correct_responses": correct,
            "best_sd_solution": best_sd,
            "error_trajectories": error_trajs,
            "experience_summary_prompt": summary_prompt,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for item in partial_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[{input_path.name}]")
    print(f"  total={len(items)}, partial={len(partial_items)}, "
          f"skipped_all_wrong={skipped_all_wrong}, skipped_all_correct={skipped_all_correct}")
    pass_dist = {}
    for it in partial_items:
        k = f"{round(it['pass_rate']*5)}/5"
        pass_dist[k] = pass_dist.get(k, 0) + 1
    for k in sorted(pass_dist):
        print(f"    correct={k}: {pass_dist[k]} questions")
    print(f"  → saved to {output_path}")
    return len(partial_items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/numina_hint")
    parser.add_argument("--output_dir", default="data/ec_validation")
    parser.add_argument("--max_trajectories", type=int, default=2)
    parser.add_argument("--max_chars", type=int, default=2000)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)

    for split in ("train", "val"):
        inp = data_dir / f"selfdistill_nohint_responses_rs_{split}.jsonl"
        out = out_dir / f"partial_questions_{split}.jsonl"
        if not inp.exists():
            print(f"[WARN] {inp} not found, skipping.")
            continue
        process_split(inp, out, args.max_trajectories, args.max_chars)


if __name__ == "__main__":
    main()
