"""
Generalized Jensen-Shannon Divergence loss for knowledge distillation.
Extracted from OPSD's opsd_trainer.py for reuse across ECSD components.
"""

import torch
import torch.nn.functional as F


def generalized_jsd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor | None = None,
    beta: float = 0.5,
    temperature: float = 1.0,
    reduction: str = "batchmean",
    top_k: int | None = None,
    token_clip: float | None = None,
) -> torch.Tensor:
    """
    Compute the generalized Jensen-Shannon Divergence loss.
    See Eq. (1) of https://huggingface.co/papers/2306.13649.

    Args:
        student_logits: (batch_size, seq_len, vocab_size)
        teacher_logits: (batch_size, seq_len, vocab_size)
        labels: (batch_size, seq_len), -100 for padding tokens to ignore
        beta: Interpolation coefficient. 0 = forward KL, 1 = reverse KL.
        temperature: Softmax temperature.
        reduction: 'batchmean', 'sum', 'mean', or 'none'.
        top_k: Restrict loss to top-k teacher tokens (None = full vocab).
        token_clip: Clip per-token divergence to this max value.

    Returns:
        Scalar loss tensor.
    """
    # Temperature scaling
    student_logits = student_logits / temperature
    teacher_logits = teacher_logits / temperature

    # Optional top-k restriction
    if top_k is not None and top_k > 0:
        _, top_k_indices = torch.topk(teacher_logits, k=top_k, dim=-1)
        student_logits = torch.gather(student_logits, dim=-1, index=top_k_indices)
        teacher_logits = torch.gather(teacher_logits, dim=-1, index=top_k_indices)

    # Log probabilities
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

    # Compute JSD
    if beta == 0:
        # Forward KL: KL(teacher || student)
        jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction="none", log_target=True)
    elif beta == 1:
        # Reverse KL: KL(student || teacher)
        jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction="none", log_target=True)
    else:
        beta_t = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
        mixture_log_probs = torch.logsumexp(
            torch.stack([
                student_log_probs + torch.log1p(-beta_t),
                teacher_log_probs + torch.log(beta_t),
            ]),
            dim=0,
        )
        kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction="none", log_target=True)
        kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction="none", log_target=True)
        jsd = beta_t * kl_teacher + (1 - beta_t) * kl_student

    # Per-token clipping (§5.4: prevents style tokens from dominating gradient)
    if token_clip is not None:
        jsd = jsd.clamp(max=token_clip)

    # Masking
    if labels is not None:
        mask = labels != -100
        jsd = jsd[mask]

    # Reduction
    if reduction == "batchmean":
        return jsd.sum() / (mask.sum() if labels is not None else jsd.size(0))
    elif reduction == "sum":
        return jsd.sum()
    elif reduction == "mean":
        return jsd.mean()
    else:
        return jsd
