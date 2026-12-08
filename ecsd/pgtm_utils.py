"""
Privileged-Gap Token Masking (PGTM) utilities.

Core idea: Use the per-token prediction gap between teacher-with-hint and 
teacher-without-hint as a proxy for token-level distillation importance.
"""

import torch
import torch.nn.functional as F


def _log_prob_at_tokens(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """
    Memory-efficient log p(token_ids) via logsumexp.
    
    log_softmax(logits)[token_ids] = logits[token_ids] - logsumexp(logits)
    This avoids materializing the full (B, T, V) softmax tensor.
    Only creates (B, T, 1) intermediates.
    """
    target_logits = logits.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)  # (B, T)
    lse = torch.logsumexp(logits, dim=-1)  # (B, T)
    return target_logits - lse


def compute_token_gap(
    target_tokens: torch.Tensor,        # (B, T) - target token indices
    teacher_hint_logits: torch.Tensor,  # (B, T, V) - with privileged info
    teacher_blind_logits: torch.Tensor, # (B, T, V) - without privileged info
) -> torch.Tensor:
    """
    Compute per-token privileged gap g_t = |log q^c_t(y_t) - log q^ø_t(y_t)|.
    
    Uses logsumexp to avoid materializing full (B, T, V) log-softmax tensors.
    """
    log_prob_hint = _log_prob_at_tokens(teacher_hint_logits, target_tokens)
    log_prob_blind = _log_prob_at_tokens(teacher_blind_logits, target_tokens)
    gaps = torch.abs(log_prob_hint - log_prob_blind)
    return gaps


def map_weights(gaps: torch.Tensor, tau: float = 1.0, mode: str = 'exp_saturate') -> torch.Tensor:
    """
    Map gaps to weights w_t = f(g_t).
    
    Args:
        gaps: (B, T) tensor of gaps.
        tau: Temperature parameter for scaling.
        mode: Weighting function ('linear', 'exp_saturate', 'rank').
        
    Returns:
        weights: (B, T) tensor of normalized weights.
    """
    if mode == 'linear':
        weights = gaps / tau
    elif mode == 'exp_saturate':
        weights = 1.0 - torch.exp(-gaps / tau)
    elif mode == 'rank':
        # Rank-based weighting: normalize by sequence length
        B, T = gaps.shape
        ranks = gaps.argsort(dim=1).argsort(dim=1).float() + 1.0
        weights = ranks / T
    else:
        raise ValueError(f"Unknown PGTM mode: {mode}")
        
    return weights


def pgtm_loss(
    student_logits: torch.Tensor,
    teacher_hint_logits: torch.Tensor,
    teacher_blind_logits: torch.Tensor,
    labels: torch.Tensor,
    tau: float = 1.0,
    mode: str = 'exp_saturate',
    token_clip: float | None = None,
) -> torch.Tensor:
    """
    Compute the PGTM weighted distillation loss.
    
    L_PGTM = - sum_t w_t * adv_t * log pi_theta(y_t | x, y_<t)
    where adv_t = (log q^c_t(y_t) - log pi_theta(y_t | x, y_<t)).detach()
    
    Memory-efficient: uses logsumexp instead of full log_softmax.
    """
    # Target tokens from student argmax (small: B, T)
    target_tokens = student_logits.argmax(dim=-1)  # (B, T)
    
    # 1. Compute gaps and weights (no full-vocab softmax needed)
    gaps = compute_token_gap(target_tokens, teacher_hint_logits, teacher_blind_logits)
    weights = map_weights(gaps, tau, mode)
    
    # 2. Compute log probs at target tokens only (memory-efficient)
    log_p_student = _log_prob_at_tokens(student_logits, target_tokens)   # (B, T)
    log_p_hint = _log_prob_at_tokens(teacher_hint_logits, target_tokens) # (B, T)
    
    # Advantage: how much better teacher-with-hint is than student
    advantages = (log_p_hint - log_p_student).detach()
    
    # 3. Compute weighted loss
    base_loss = -log_p_student
    weighted_loss = weights * advantages * base_loss
    
    # Mask prompt/padding tokens
    mask = labels != -100
    n_tokens = mask.sum().float().clamp(min=1)
    
    # Optional clipping
    if token_clip is not None:
        weighted_loss = weighted_loss.clamp(max=token_clip)
        
    return weighted_loss[mask].sum() / n_tokens
