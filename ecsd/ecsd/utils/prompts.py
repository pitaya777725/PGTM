"""
Prompt templates for ECSD framework.
All prompt construction logic is centralized here for consistency.
"""


# =============================================================================
# Student Prompt (same as OPSD / evaluation format)
# =============================================================================

def build_student_prompt(problem: str) -> str:
    """Build the student prompt (problem only, no privileged info)."""
    return (
        f"Problem: {problem}\n\n"
        f"Please reason step by step, and put your final answer within \\boxed{{}}."
    )


# =============================================================================
# Experience Summarization Prompt (§4.2.1 Step 1)
# =============================================================================

EXPERIENCE_SUMMARY_SYSTEM = (
    "You are an expert math tutor. Your task is to analyze a student's incorrect "
    "attempt at solving a math problem, compare it with the correct solution, "
    "and provide a concise summary of the key mistakes and correct insights."
)

def build_experience_summary_prompt(
    problem: str,
    error_trajectories: list[str],
    ground_truth: str,
) -> str:
    """
    Build the experience summarization prompt.

    Args:
        problem: The math problem text.
        error_trajectories: List of (truncated) incorrect reasoning trajectories.
        ground_truth: The reference correct answer/solution.

    Returns:
        The prompt string for generating an experience summary.
    """
    # Format error trajectories
    attempts_text = ""
    for i, traj in enumerate(error_trajectories, 1):
        if len(error_trajectories) > 1:
            attempts_text += f"\n--- Attempt {i} ---\n{traj}\n"
        else:
            attempts_text += f"\n{traj}\n"

    prompt = (
        f"{problem}\n\n"
        f"=== My Attempts (Incorrect Reasoning) ===\n"
        f"{attempts_text}\n"
        f"=== Correct Solution ===\n"
        f"{ground_truth}\n\n"
        f"Please analyze where the above attempt(s) went wrong at which critical step, "
        f"and what the correct approach should be.\n"
        f"Summarize the problem-solving experience and key insights in your own words. "
        f"Do NOT simply restate the specific steps of the reference solution."
    )
    return prompt


# =============================================================================
# EC-OPSD Teacher Prompt (§4.2.1 Step 2)
# =============================================================================

def build_ec_teacher_prompt(problem: str, experience_summary: str) -> str:
    """
    Build the teacher prompt conditioned on experience summary (no raw answer).

    Args:
        problem: The math problem text.
        experience_summary: The generated experience summary.

    Returns:
        The teacher prompt string.
    """
    prompt = (
        f"Problem: {problem}\n\n"
        f"=== Problem-Solving Experience ===\n"
        f"{experience_summary}\n\n"
        f"Based on the experience above, solve this problem step by step using your "
        f"own reasoning approach. Put your final answer in \\boxed{{}}."
    )
    return prompt


# =============================================================================
# Standard OPSD Teacher Prompt (fallback / baseline)
# =============================================================================

STANDARD_TEACHER_TRANSITION = (
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n"
)

def build_standard_teacher_prompt(problem: str, solution: str) -> str:
    """
    Build a standard OPSD teacher prompt (with reference answer, no error context).
    Used as fallback when experience summary quality is low.

    Args:
        problem: The math problem text.
        solution: The reference solution.

    Returns:
        The standard teacher prompt string.
    """
    prompt = (
        f"Problem: {problem}\n\n"
        f"Here is a reference solution to this problem:\n"
        f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
        f"{STANDARD_TEACHER_TRANSITION}\n"
        f"Please reason step by step, and put your final answer within \\boxed{{}}."
    )
    return prompt


# =============================================================================
# TrSFT Prompt (Phase 0: uses shortest correct rollout as target)
# =============================================================================

def build_trsft_messages(problem: str, solution: str) -> list[dict]:
    """
    Build chat messages for TrSFT training.

    Args:
        problem: The math problem text.
        solution: The target solution (shortest correct rollout).

    Returns:
        List of chat message dicts.
    """
    return [
        {
            "role": "user",
            "content": build_student_prompt(problem),
        },
        {
            "role": "assistant",
            "content": solution,
        },
    ]
