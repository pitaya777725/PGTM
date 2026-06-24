"""
PGTM v2: Enhanced Privileged-Gap Token Masking for Self-Distillation

Extends the simple pgtm_utils.py with:
  - Multiple gap metrics (abs_kl, kl_div, js_div, maxprob_shift)
  - Multiple weighting functions (linear, exp, sigmoid, topk, rank, norm)
  - Optional EMA smoothing
  - Optional Schmitt trigger (AntiSD-style) for noise robustness
  - PGTM + JSD combined loss
  - AntiSD baseline loss (signed gap reversal)

Usage:
    from ecsd.pgtm_v2 import compute_token_gap, map_weights, pgtm_loss_v2, antisigned_loss
"""

import torch
import torch.nn.functional as F
from typing import Optional


def _log_prob_at_tokens(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Memory-efficient log p(token_ids) via logsumexp trick."""
    target_logits = logits.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    lse = torch.logsumexp(logits, dim=-1)
    return target_logits - lse


def compute_token_gap(
    target_tokens: torch.Tensor,
    teacher_hint_logits: torch.Tensor,
    teacher_blind_logits: torch.Tensor,
    metric: str = "abs_kl",
) -> torch.Tensor:
    """
    Compute per-token privileged gap with multiple metrics.
    
    Metrics:
      - abs_kl:        |log q^c(y_t) - log q^0(y_t)|
      - kl_div:         KL(q^c || q^0) per position
      - js_div:         Symmetrized JS divergence per position
      - maxprob_shift:  |max_prob(q^c) - max_prob(q^0)|
    """
    if metric == "abs_kl":
        lp_hint = _log_prob_at_tokens(teacher_hint_logits, target_tokens)
        lp_blind = _log_prob_at_tokens(teacher_blind_logits, target_tokens)
        return torch.abs(lp_hint - lp_blind)
    elif metric == "kl_div":
        p_hint = F.softmax(teacher_hint_logits, dim=-1)
        log_p_blind = F.log_softmax(teacher_blind_logits, dim=-1)
        kl = (p_hint * (torch.log(p_hint + 1e-8) - log_p_blind)).sum(dim=-1)
        return kl.abs()
    elif metric == "js_div":
        p_hint = F.softmax(teacher_hint_logits, dim=-1)
        p_blind = F.softmax(teacher_blind_logits, dim=-1)
        m = 0.5 * (p_hint + p_blind + 1e-8)
        kl_h2m = (p_hint * (torch.log(p_hint + 1e-8) - torch.log(m))).sum(-1)
        kl_b2m = (p_blind * (torch.log(p_blind + 1e-8) - torch.log(m))).sum(-1)
        return 0.5 * (kl_h2m.abs() + kl_b2m.abs())
    elif metric == "maxprob_shift":
        ph = F.softmax(teacher_hint_logits, dim=-1)
        pb = F.softmax(teacher_blind_logits, dim=-1)
        return (ph.max(dim=-1).values - pb.max(dim=-1).values).abs()
    else:
        raise ValueError(f"Unknown gap metric: {metric}")


def map_weights(
    gaps: torch.Tensor,
    tau: float = 1.0,
    mode: str = "exp_saturate",
    gap_buffer: Optional[torch.Tensor] = None,
    momentum: float = 0.0,
) -> torch.Tensor:
    """
    Map gaps to distillation weights w_t = f(g_t).
    
    Modes:
      - linear:        w = g / tau
      - exp_saturate:  w = 1 - exp(-g / tau)
      - sigmoid:       w = sigmoid(alpha * (g - beta))
      - topk:          w = 1 for top-k%% tokens else 0
      - rank:          w = rank / T
      - norm:          w = g / (mean(g) + eps)
    """
    if momentum > 0 and gap_buffer is not None:
        gaps = momentum * gap_buffer + (1 - momentum) * gaps
    if mode == "linear":
        return gaps / tau
    elif mode == "exp_saturate":
        return 1.0 - torch.exp(-gaps / tau)
    elif mode == "sigmoid":
        alpha = max(1.0, 4.0 / (tau + 1e-8))
        return torch.sigmoid(alpha * (gaps - 0.1 * tau))
    elif mode == "topk":
        k = max(1, int(0.3 * gaps.size(-1)))
        thr = torch.topk(gaps, k, dim=-1).values[:, -1:]
        return (gaps >= thr).float()
    elif mode == "rank":
        ranks = gaps.argsort(dim=1).argsort(dim=1).float() + 1.0
        return ranks / gaps.size(-1)
    elif mode == "norm":
        return gaps / (gaps.mean(dim=-1, keepdim=True) + 1e-8)
    else:
        raise ValueError(f"Unknown weight mode: {mode}")


def pgtm_loss_v2(
    student_logits: torch.Tensor,
    teacher_hint_logits: torch.Tensor,
    teacher_blind_logits: torch.Tensor,
    labels: torch.Tensor,
    gap_metric: str = "abs_kl",
    weight_mode: str = "exp_saturate",
    tau: float = 1.0,
    token_clip: Optional[float] = None,
    loss_type: str = "pgtm",
    pgtm_weight: float = 1.0,
    jsd_weight: float = 0.0,
) -> torch.Tensor:
    """
    Enhanced PGTM loss supporting multiple gap metrics, weight modes,
    and combined PGTM + JSD loss.
    """
    mask = labels != -100
    n_tokens = mask.sum().float().clamp(min=1)
    total_loss = 0.0
    
    # For logging
    gaps_out, weights_out = None, None
    
    if loss_type in ("pgtm", "combined"):
        target = labels.clamp(min=0)  # use completion tokens, not student argmax
        gaps = compute_token_gap(target, teacher_hint_logits, teacher_blind_logits, metric=gap_metric)
        weights = map_weights(gaps, tau=tau, mode=weight_mode)
        gaps_out, weights_out = gaps, weights
        
        # Weighted JSD: distill student toward teacher_hint,
        # weighted by per-token privilege gap (high gap = focus more)
        s_log = F.log_softmax(student_logits, dim=-1)
        t_log = F.log_softmax(teacher_hint_logits, dim=-1)
        b = torch.tensor(0.5, dtype=s_log.dtype, device=s_log.device)
        mix = torch.logaddexp(s_log + torch.log1p(-b), t_log + torch.log(b))
        kl_t = F.kl_div(mix, t_log, reduction="none", log_target=True).sum(-1)
        kl_s = F.kl_div(mix, s_log, reduction="none", log_target=True).sum(-1)
        jsd = 0.5 * kl_t + 0.5 * kl_s
        
        pgtm_l = weights * jsd
        if token_clip is not None:
            pgtm_l = pgtm_l.clamp(max=token_clip)
        total_loss += pgtm_weight * (pgtm_l[mask].sum() / n_tokens)
    
    if loss_type in ("jsd", "combined"):
        s_log = F.log_softmax(student_logits, dim=-1)
        t_log = F.log_softmax(teacher_hint_logits, dim=-1)
        b = torch.tensor(0.5, dtype=s_log.dtype, device=s_log.device)
        mix = torch.logaddexp(s_log + torch.log1p(-b), t_log + torch.log(b))
        kl_t = F.kl_div(mix, t_log, reduction="none", log_target=True).sum(-1)
        kl_s = F.kl_div(mix, s_log, reduction="none", log_target=True).sum(-1)
        jsd = 0.5 * kl_t + 0.5 * kl_s
        if token_clip is not None:
            jsd = jsd.clamp(max=token_clip)
        total_loss += jsd_weight * (jsd[mask].sum() / n_tokens)
    
    return total_loss, gaps_out, weights_out


def antisigned_loss(
    student_logits: torch.Tensor,
    teacher_hint_logits: torch.Tensor,
    teacher_blind_logits: torch.Tensor,
    labels: torch.Tensor,
    token_clip: Optional[float] = None,
) -> torch.Tensor:
    """
    AntiSD-style loss: signed gap * KL divergence.
    """
    target = labels.clamp(min=0)  # use completion tokens
    lp_hint = _log_prob_at_tokens(teacher_hint_logits, target)
    lp_blind = _log_prob_at_tokens(teacher_blind_logits, target)
    signed_gap = lp_hint - lp_blind
    
    s_log = F.log_softmax(student_logits, dim=-1)
    t_probs = F.softmax(teacher_hint_logits, dim=-1)
    kl = (t_probs * (torch.log(t_probs + 1e-8) - s_log)).sum(-1)
    
    loss = -(signed_gap.detach() * kl)
    if token_clip is not None:
        loss = loss.clamp(max=token_clip)
    
    mask = labels != -100
    n_tokens = mask.sum().float().clamp(min=1)
    return loss[mask].sum() / n_tokens


def add_pgtm_v2_args(parser):
    """Add PGTM v2 arguments to an argparse parser."""
    g = parser.add_argument_group("PGTM v2 (Enhanced)")
    g.add_argument("--pgtm_v2", action="store_true")
    g.add_argument("--pgtm_gap_metric", type=str, default="abs_kl",
                   choices=["abs_kl", "kl_div", "js_div", "maxprob_shift"])
    g.add_argument("--pgtm_weight_mode", type=str, default="exp_saturate",
                   choices=["linear", "exp_saturate", "sigmoid", "topk", "rank", "norm"])
    g.add_argument("--pgtm_tau", type=float, default=1.0)
    g.add_argument("--pgtm_loss_type", type=str, default="pgtm",
                   choices=["pgtm", "jsd", "combined"])
    g.add_argument("--pgtm_weight", type=float, default=1.0)
    g.add_argument("--pgtm_weight_jsd", type=float, default=0.0)
    g.add_argument("--pgtm_ema", type=float, default=0.0)
    g.add_argument("--use_antisigned", action="store_true")
    return g
