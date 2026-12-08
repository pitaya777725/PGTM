"""
Custom reward function for GRPO.
Routes to math_verify for correctness checking.
Compatible with verl's custom_reward_function interface.
"""

import re


def extract_boxed_answer(text: str) -> str:
    """Extract the last \\boxed{...} content from text."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return ""

    i = idx
    num_left = 0
    right_idx = None
    while i < len(text):
        if text[i] == "{":
            num_left += 1
        elif text[i] == "}":
            num_left -= 1
            if num_left == 0:
                right_idx = i
                break
        i += 1

    if right_idx is None:
        return ""

    boxed_str = text[idx:right_idx + 1]
    # remove \boxed{ and }
    if boxed_str.startswith("\\boxed{") and boxed_str.endswith("}"):
        return boxed_str[7:-1]
    elif boxed_str.startswith("\\boxed "):
        return boxed_str[7:].split("$")[0]
    return ""


def compute_score(data_source, solution_str, ground_truth, extra_info=None,
                  sandbox_fusion_url=None, concurrent_semaphore=None, memory_limit_mb=None):
    """
    Compute correctness reward.

    Returns 1.0 if the extracted answer matches ground_truth, else 0.0.
    Uses math_verify when available, falls back to string matching.
    """
    try:
        from verl.utils.reward_score.math_verify import compute_score as math_verify_score
        return float(math_verify_score(solution_str, ground_truth))
    except ImportError:
        pass

    # Fallback: extract \boxed{} and compare
    pred_answer = extract_boxed_answer(solution_str)
    if not pred_answer:
        # Try to extract number after ####
        match = re.search(r"####\s*(.+?)$", solution_str, re.MULTILINE)
        if match:
            pred_answer = match.group(1).strip()

    if not pred_answer:
        return 0.0

    # Normalize and compare
    pred_clean = pred_answer.strip().replace(" ", "")
    gt_clean = str(ground_truth).strip().replace(" ", "")

    if pred_clean == gt_clean:
        return 1.0

    # Try numeric comparison
    try:
        if abs(float(pred_clean) - float(gt_clean)) < 1e-6:
            return 1.0
    except (ValueError, TypeError):
        pass

    return 0.0
