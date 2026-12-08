"""
Trust-Region SFT (TrSFT) loss function (§3.2 of ECSD proposal).

TrSFT modifies standard SFT (Forward KL / NLL) by introducing a trust-region
parameter α that clips per-token gradient weights, preventing mode-covering
on tokens where p_θ << p_E.

    w_n = min(1, α · p_θ(y_n) / p_E(y_n))
    L_TrSFT = -Σ_n  w_n · log p_θ(y_n | x, y_{<n})

Reference: Su et al., "Trust-Region Adaptive Policy Optimization" (TRAPO), 2024.
"""

import torch
import torch.nn.functional as F


def trsft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.2,
    reference_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute the TrSFT loss with trust-region token weighting.

    Args:
        logits: Model logits, shape (batch_size, seq_len, vocab_size).
        labels: Target token IDs, shape (batch_size, seq_len). -100 for masked positions.
        alpha: Trust-region parameter in (0, 1]. Smaller α → stronger mode-seeking bias.
        reference_logits: If provided, used as p_E (expert distribution).
            If None, p_E is estimated as a uniform distribution over the target token
            (i.e., p_E(y_n) = 1 for the target token), which simplifies the weight
            to w_n = min(1, α · p_θ(y_n)).

    Returns:
        Scalar loss tensor.
    """
    # Shift logits and labels for next-token prediction
    # logits: [B, T, V] → we want logits[t] to predict labels[t]
    # Caller should handle the shifting if needed; here we assume aligned.

    # Create mask for valid (non-padding) positions
    mask = labels != -100
    if not mask.any():
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    # Replace -100 with 0 for gathering (masked positions won't affect loss)
    safe_labels = labels.clone()
    safe_labels[~mask] = 0

    # Compute log probabilities: log p_θ(y_n | x, y_{<n})
    log_probs = F.log_softmax(logits, dim=-1)
    # Gather log probs for target tokens: [B, T]
    token_log_probs = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)

    # Compute p_θ(y_n) for weight calculation
    token_probs = token_log_probs.exp()  # [B, T]

    # Compute trust-region weights
    if reference_logits is not None:
        # Use reference distribution as p_E
        ref_log_probs = F.log_softmax(reference_logits, dim=-1)
        ref_token_log_probs = ref_log_probs.gather(
            dim=-1, index=safe_labels.unsqueeze(-1)
        ).squeeze(-1)
        ref_token_probs = ref_token_log_probs.exp()  # p_E(y_n)

        # w_n = min(1, α · p_θ(y_n) / p_E(y_n))
        ratio = alpha * token_probs / (ref_token_probs + 1e-8)
    else:
        # Simplified: assume p_E(y_n) = 1 for target token
        # w_n = min(1, α · p_θ(y_n))
        ratio = alpha * token_probs

    weights = torch.clamp(ratio, max=1.0).detach()  # Detach weights from gradient

    # Weighted NLL loss
    # L = -Σ_n w_n · log p_θ(y_n | x, y_{<n})
    token_losses = -token_log_probs * weights

    # Apply mask and reduce
    token_losses = token_losses[mask]
    loss = token_losses.sum() / mask.sum()

    return loss
