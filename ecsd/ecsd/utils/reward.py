"""
Reward functions for answer verification.
Adapted from OPSD's grpo_train.py with improvements for robustness.
"""

import re
from typing import Optional

from math_verify import parse, verify


def extract_boxed_answer(text: str) -> Optional[str]:
    """
    Extract the answer from \\boxed{} format.
    For thinking models, only searches after </think> to avoid picking up
    intermediate answers from the thinking block.
    Handles nested braces correctly (e.g. \\boxed{\\frac{1}{2}}).
    """
    # For thinking models (e.g. Qwen3), only look after </think>
    think_end = text.rfind("</think>")
    search_text = text[think_end + len("</think>"):] if think_end != -1 else text

    idx = search_text.find(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(search_text) and depth > 0:
        if search_text[i] == "{":
            depth += 1
        elif search_text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return search_text[start: i - 1].strip()
    return None


def _preprocess_for_parse(answer: Optional[str]) -> Optional[str]:
    """Convert ratio notation a:b → \\frac{a}{b} so math_verify can parse it."""
    if answer is None:
        return None
    ratio_match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)\s*", answer)
    if ratio_match:
        return rf"\frac{{{ratio_match.group(1)}}}{{{ratio_match.group(2)}}}"
    return answer


def verify_answer(completion: str, ground_truth: str) -> float:
    """
    Verify if a completion's answer matches the ground truth.

    Args:
        completion: The model's full completion text.
        ground_truth: The ground truth answer string.

    Returns:
        1.0 if correct, 0.0 if incorrect.
    """
    pred_answer = extract_boxed_answer(completion)
    reward = 0.0

    # Try math_verify for mathematical equivalence
    gold_parsed = parse(ground_truth)
    pred_parsed = parse(_preprocess_for_parse(pred_answer))
    if gold_parsed is not None and pred_parsed is not None:
        try:
            reward = 1.0 if verify(gold_parsed, pred_parsed) else 0.0
        except Exception:
            pass

    # Fallback: whitespace-stripped string match
    if reward == 0.0:
        pred_norm = re.sub(r"\s+", "", pred_answer or "").lower()
        gt_norm = re.sub(r"\s+", "", ground_truth or "").lower()
        if pred_norm and pred_norm == gt_norm:
            reward = 1.0

    return reward


def reward_correctness_batch(completions: list[str], answers: list[str]) -> list[float]:
    """
    Batch version of answer verification.

    Args:
        completions: List of model completion texts.
        answers: List of ground truth answer strings.

    Returns:
        List of rewards (0.0 or 1.0).
    """
    return [verify_answer(c, a) for c, a in zip(completions, answers)]
