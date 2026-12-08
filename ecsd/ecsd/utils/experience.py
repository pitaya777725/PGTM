"""
Experience Summarization module (§4.2.1 of ECSD proposal).
Handles:
  1. Selecting representative error trajectories from rollouts
  2. Generating experience summaries via the model
  3. Quality filtering of generated summaries
"""

import re
from collections import defaultdict
from typing import Optional

from ecsd.utils.prompts import build_experience_summary_prompt
from ecsd.utils.reward import extract_boxed_answer


# =============================================================================
# Error Trajectory Selection (§5.1)
# =============================================================================

def select_error_trajectories(
    rollout_texts: list[str],
    max_trajectories: int = 2,
    max_tokens_per_trajectory: int = 512,
    tokenizer=None,
) -> list[str]:
    """
    Select representative error trajectories from failed rollouts.

    Strategy (§5.1):
      1. Group by final wrong answer (error-mode clustering)
      2. From each group, keep the longest reasoning (more analysis info)
      3. Keep at most `max_trajectories` groups
      4. Truncate each trajectory to `max_tokens_per_trajectory` tokens

    Args:
        rollout_texts: List of incorrect rollout completion texts.
        max_trajectories: Maximum number of distinct error trajectories to keep.
        max_tokens_per_trajectory: Maximum token length per trajectory.
        tokenizer: Tokenizer for truncation. If None, uses character-level approx.

    Returns:
        List of selected and truncated error trajectory strings.
    """
    if not rollout_texts:
        return []

    # Group rollouts by their final (wrong) answer
    answer_groups: dict[str, list[str]] = defaultdict(list)
    for text in rollout_texts:
        answer = extract_boxed_answer(text) or "NO_ANSWER"
        # Extract reasoning only (strip the final answer portion)
        reasoning = _extract_reasoning(text)
        answer_groups[answer].append(reasoning)

    # From each group, pick the longest reasoning
    representatives = []
    for answer, reasonings in answer_groups.items():
        longest = max(reasonings, key=len)
        representatives.append(longest)

    # Sort by length (descending) and take top-k
    representatives.sort(key=len, reverse=True)
    representatives = representatives[:max_trajectories]

    # Truncate each trajectory
    truncated = []
    for traj in representatives:
        truncated.append(_truncate_text(traj, max_tokens_per_trajectory, tokenizer))

    return truncated


def _extract_reasoning(text: str) -> str:
    """
    Extract the reasoning part from a completion, stripping the final answer.
    Removes content after the last \\boxed{} or </think> marker.
    """
    # Try to find the last \boxed{} and remove it
    idx = text.rfind(r"\boxed{")
    if idx != -1:
        return text[:idx].rstrip()

    # For thinking models, look for </think>
    think_end = text.rfind("</think>")
    if think_end != -1:
        # Return the thinking part only
        think_start = text.find("<think>")
        if think_start != -1:
            return text[think_start + len("<think>"):think_end].strip()
        return text[:think_end].strip()

    # Fallback: return full text
    return text.strip()


def _truncate_text(text: str, max_tokens: int, tokenizer=None) -> str:
    """Truncate text to max_tokens. Prefer keeping the first half (§5.1)."""
    if tokenizer is not None:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return text
        truncated_ids = token_ids[:max_tokens]
        return tokenizer.decode(truncated_ids, skip_special_tokens=True)
    else:
        # Rough character-level approximation (avg ~4 chars/token)
        max_chars = max_tokens * 4
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "..."


# =============================================================================
# Experience Summary Quality Filtering (§5.3)
# =============================================================================

def compute_ngram_overlap(text_a: str, text_b: str, n: int = 4) -> float:
    """
    Compute n-gram overlap ratio (similar to BLEU-n precision) between two texts.

    Returns:
        Overlap ratio in [0, 1].
    """
    tokens_a = text_a.lower().split()
    tokens_b = text_b.lower().split()

    if len(tokens_a) < n or len(tokens_b) < n:
        return 0.0

    ngrams_a = set()
    for i in range(len(tokens_a) - n + 1):
        ngrams_a.add(tuple(tokens_a[i:i + n]))

    ngrams_b = set()
    for i in range(len(tokens_b) - n + 1):
        ngrams_b.add(tuple(tokens_b[i:i + n]))

    if not ngrams_a:
        return 0.0

    overlap = len(ngrams_a & ngrams_b)
    return overlap / len(ngrams_a)


def filter_experience_summary(
    summary: str,
    ground_truth: str,
    tokenizer=None,
    min_tokens: int = 30,
    max_bleu4_overlap: float = 0.5,
) -> tuple[bool, str]:
    """
    Quality-filter an experience summary (§5.3).

    Checks:
      1. Length >= min_tokens (otherwise model didn't really understand the error)
      2. 4-gram overlap with ground truth <= max_bleu4_overlap (not just copying answer)

    Args:
        summary: The generated experience summary text.
        ground_truth: The reference solution text.
        tokenizer: Tokenizer for token counting. If None, uses word-level approx.
        min_tokens: Minimum token length threshold.
        max_bleu4_overlap: Maximum 4-gram overlap ratio with ground truth.

    Returns:
        (is_valid, reason): Whether the summary passes quality filter, and reason if not.
    """
    # Check length
    if tokenizer is not None:
        n_tokens = len(tokenizer.encode(summary, add_special_tokens=False))
    else:
        n_tokens = len(summary.split())

    if n_tokens < min_tokens:
        return False, f"too_short ({n_tokens} < {min_tokens} tokens)"

    # Check 4-gram overlap with ground truth
    overlap = compute_ngram_overlap(summary, ground_truth, n=4)
    if overlap > max_bleu4_overlap:
        return False, f"high_overlap (BLEU-4={overlap:.3f} > {max_bleu4_overlap})"

    return True, "passed"
