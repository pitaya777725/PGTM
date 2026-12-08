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

import math
import os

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
    teacher_ref_logits: Optional[torch.Tensor] = None,
    teacher_empty_logits: Optional[torch.Tensor] = None,
    purification_lambda: float = 1.0,
) -> torch.Tensor:
    """
    Compute per-token privileged gap with multiple metrics.
    
    Metrics:
      - abs_kl:        |log q^c(y_t) - log q^0(y_t)|
      - kl_div:         KL(q^c || q^0) per position
      - js_div:         Symmetrized JS divergence per position
      - maxprob_shift:  |max_prob(q^c) - max_prob(q^0)|
      - purified_subtract:
                         max(0, |log q^c(y_t)-log q^0(y_t)|
                                  - lambda |log q^r(y_t)-log q^e(y_t)|)
      - question_conditioned:
                         |(log q^c(y_t)-log q^r(y_t))
                           - (log q^0(y_t)-log q^e(y_t))|
    """
    if metric == "abs_kl":
        lp_hint = _log_prob_at_tokens(teacher_hint_logits, target_tokens)
        lp_blind = _log_prob_at_tokens(teacher_blind_logits, target_tokens)
        return torch.abs(lp_hint - lp_blind)
    elif metric in ("purified_subtract", "question_conditioned"):
        if teacher_ref_logits is None or teacher_empty_logits is None:
            raise ValueError(f"{metric} requires teacher_ref_logits and teacher_empty_logits")
        lp_hint = _log_prob_at_tokens(teacher_hint_logits, target_tokens)
        lp_blind = _log_prob_at_tokens(teacher_blind_logits, target_tokens)
        lp_ref = _log_prob_at_tokens(teacher_ref_logits, target_tokens)
        lp_empty = _log_prob_at_tokens(teacher_empty_logits, target_tokens)
        if metric == "purified_subtract":
            original = (lp_hint - lp_blind).abs()
            ref_only = (lp_ref - lp_empty).abs()
            return (original - float(purification_lambda) * ref_only).clamp(min=0.0)
        return ((lp_hint - lp_ref) - (lp_blind - lp_empty)).abs()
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


def normalize_weights(
    weights: torch.Tensor,
    mask: torch.Tensor,
    mode: str = "none",
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Normalize PGTM token weights after gap-to-weight mapping.

    Modes:
      - none:        keep the raw mapped weights.
      - valid_mean:  divide each sample by its mean over valid completion tokens.
      - batch_mean:  divide all weights by the batch mean over valid tokens.
    """
    if mode == "none":
        return weights

    valid = mask.to(dtype=weights.dtype)
    if mode == "valid_mean":
        denom = (weights * valid).sum(dim=-1, keepdim=True)
        denom = denom / valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
    elif mode == "batch_mean":
        denom = (weights * valid).sum() / valid.sum().clamp(min=1.0)
    else:
        raise ValueError(f"Unknown weight normalization mode: {mode}")

    return weights / denom.clamp(min=eps)


def apply_artifact_gate(
    weights: torch.Tensor,
    labels: torch.Tensor,
    artifact_token_ids: Optional[torch.Tensor] = None,
    gate: str = "none",
    artifact_weight: float = 1.0,
) -> torch.Tensor:
    """
    Downweight PGTM positions whose target token is a known formatting artifact.

    The gate is intentionally conservative: token taxonomy is built outside this
    loss function, and the default path leaves all weights unchanged.
    """
    if gate == "none" or artifact_token_ids is None:
        return weights
    if artifact_weight >= 1.0:
        return weights
    if gate not in ("template", "format"):
        raise ValueError(f"Unknown artifact gate: {gate}")

    artifact_token_ids = artifact_token_ids.to(device=labels.device)
    valid_labels = labels.clamp(min=0)
    artifact_mask = torch.isin(valid_labels, artifact_token_ids)
    gated = weights.clone()
    gated[artifact_mask] = gated[artifact_mask] * max(0.0, float(artifact_weight))
    return gated


def apply_weight_floor(weights: torch.Tensor, floor: float = 0.0) -> torch.Tensor:
    """
    Keep a dense JSD floor inside the PGTM-weighted branch.

    Unlike a separate combined JSD term, this only lifts low-weight tokens and
    leaves already high PGTM weights unchanged.
    """
    floor = max(0.0, float(floor))
    if floor <= 0.0:
        return weights
    return torch.maximum(weights, torch.full_like(weights, floor))


def masked_token_average(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average token values over valid positions."""
    valid = mask.to(dtype=values.dtype)
    return (values * valid).sum() / valid.sum().clamp(min=1.0)


def jsd_per_token_from_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """Per-token generalized JSD between student logits and teacher logits."""
    # Chunk over sequence positions to avoid materializing several full
    # [batch, sequence, vocabulary] intermediates at once.  This is
    # mathematically the same JSD and preserves gradients through the student
    # logits; it only lowers the peak memory needed by the vocabulary-wide
    # log-softmax/KL operations.
    chunk_size = max(1, int(os.environ.get("PGTM_JSD_CHUNK_SIZE", "128")))
    outputs = []
    for start in range(0, student_logits.size(1), chunk_size):
        end = min(start + chunk_size, student_logits.size(1))
        s_log = F.log_softmax(student_logits[:, start:end], dim=-1)
        t_log = F.log_softmax(teacher_logits[:, start:end], dim=-1)
        b = torch.tensor(beta, dtype=s_log.dtype, device=s_log.device)
        if beta == 0.0:
            part = F.kl_div(s_log, t_log, reduction="none", log_target=True).sum(-1)
        elif beta == 1.0:
            part = F.kl_div(t_log, s_log, reduction="none", log_target=True).sum(-1)
        else:
            mix = torch.logaddexp(s_log + torch.log1p(-b), t_log + torch.log(b))
            kl_t = F.kl_div(mix, t_log, reduction="none", log_target=True).sum(-1)
            kl_s = F.kl_div(mix, s_log, reduction="none", log_target=True).sum(-1)
            part = b * kl_t + (1.0 - b) * kl_s
        outputs.append(part)
    return torch.cat(outputs, dim=1)


def jsd_per_token_from_log_target(
    student_logits: torch.Tensor,
    target_log_probs: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """Per-token generalized JSD between student logits and log-normalized target probs."""
    s_log = F.log_softmax(student_logits, dim=-1)
    b = torch.tensor(beta, dtype=s_log.dtype, device=s_log.device)
    if beta == 0.0:
        return F.kl_div(s_log, target_log_probs, reduction="none", log_target=True).sum(-1)
    if beta == 1.0:
        return F.kl_div(target_log_probs, s_log, reduction="none", log_target=True).sum(-1)
    mix = torch.logaddexp(s_log + torch.log1p(-b), target_log_probs + torch.log(b))
    kl_t = F.kl_div(mix, target_log_probs, reduction="none", log_target=True).sum(-1)
    kl_s = F.kl_div(mix, s_log, reduction="none", log_target=True).sum(-1)
    return b * kl_t + (1.0 - b) * kl_s


def purified_target_log_probs(
    teacher_hint_logits: torch.Tensor,
    teacher_blind_logits: torch.Tensor,
    teacher_ref_logits: torch.Tensor,
    teacher_empty_logits: torch.Tensor,
    mode: str = "subtract",
    purification_lambda: float = 1.0,
) -> torch.Tensor:
    """
    Build a normalized Purified-OPSD target distribution.

    subtract removes the reference-only log-prob shift from the privileged
    teacher; question_conditioned uses the residual privileged shift conditioned
    on the question/control contrast.
    """
    hint_log = F.log_softmax(teacher_hint_logits, dim=-1)
    blind_log = F.log_softmax(teacher_blind_logits, dim=-1)
    ref_log = F.log_softmax(teacher_ref_logits, dim=-1)
    empty_log = F.log_softmax(teacher_empty_logits, dim=-1)
    lam = float(purification_lambda)

    if mode == "subtract":
        target_log = hint_log - lam * (ref_log - empty_log)
    elif mode == "question_conditioned":
        target_log = (hint_log - ref_log) - (blind_log - empty_log)
    else:
        raise ValueError(f"Unknown purified OPSD mode: {mode}")

    return target_log - torch.logsumexp(target_log, dim=-1, keepdim=True)


def compute_gap_frontier_sample_weights(
    weights: torch.Tensor,
    mask: torch.Tensor,
    center: float = 0.35,
    width: float = 0.20,
    min_weight: float = 0.25,
    norm: str = "batch_mean",
) -> torch.Tensor:
    """
    Derive sample weights from PGTM's own token weights.

    The frontier score is highest for samples with intermediate privileged-gap
    mass. Very low mass means the privileged context barely changes the
    teacher, while very high mass is treated as potentially noisy or unstable.
    """
    valid = mask.to(dtype=weights.dtype)
    token_count = valid.sum(dim=-1).clamp(min=1.0)
    gap_mass = (weights * valid).sum(dim=-1) / token_count

    width = max(float(width), 1e-6)
    min_weight = min(max(float(min_weight), 0.0), 1.0)
    frontier = torch.exp(-0.5 * ((gap_mass - float(center)) / width).pow(2))
    sample_weights = min_weight + (1.0 - min_weight) * frontier

    if norm == "batch_mean":
        sample_weights = sample_weights / sample_weights.mean().clamp(min=1e-6)
    elif norm != "none":
        raise ValueError(f"Unknown gap-frontier sample weight norm: {norm}")

    return sample_weights


def purified_opsd_loss(
    student_logits: torch.Tensor,
    teacher_hint_logits: torch.Tensor,
    teacher_blind_logits: torch.Tensor,
    teacher_ref_logits: torch.Tensor,
    teacher_empty_logits: torch.Tensor,
    labels: torch.Tensor,
    mode: str = "subtract",
    purification_lambda: float = 1.0,
    beta: float = 0.5,
    token_clip: Optional[float] = None,
) -> torch.Tensor:
    """Purified OPSD loss using a reference-only control teacher."""
    mask = labels != -100
    target_log = purified_target_log_probs(
        teacher_hint_logits,
        teacher_blind_logits,
        teacher_ref_logits,
        teacher_empty_logits,
        mode=mode,
        purification_lambda=purification_lambda,
    )
    jsd = jsd_per_token_from_log_target(student_logits, target_log, beta=beta)
    if token_clip is not None:
        jsd = jsd.clamp(max=token_clip)
    return masked_token_average(jsd, mask)


def compute_fire_token_weights(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    mode: str = "teacher_confidence",
    alpha: float = 1.0,
    norm: str = "valid_mean",
) -> torch.Tensor:
    """Token-level FiRe-OPD soft weights."""
    target = labels.clamp(min=0)
    if mode == "none":
        weights = torch.ones_like(labels, dtype=teacher_logits.dtype)
    elif mode == "teacher_confidence":
        weights = _log_prob_at_tokens(teacher_logits, target).exp().pow(float(alpha))
    elif mode == "confidence_gap":
        teacher_prob = _log_prob_at_tokens(teacher_logits, target).exp()
        student_prob = _log_prob_at_tokens(student_logits, target).exp()
        weights = (teacher_prob - student_prob).clamp(min=0.0).pow(float(alpha))
    else:
        raise ValueError(f"Unknown FiRe token weight mode: {mode}")
    return normalize_weights(weights, labels != -100, mode=norm)


def compute_fire_trajectory_weights(
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    min_teacher_logprob: float = float("-inf"),
    keep_top_quantile: float = 0.0,
    filter_weight: float = 0.0,
) -> torch.Tensor:
    """Filter low-quality rollouts by teacher average target-token log-prob."""
    mask = labels != -100
    target = labels.clamp(min=0)
    token_logp = _log_prob_at_tokens(teacher_logits, target)
    valid = mask.to(dtype=token_logp.dtype)
    lengths = valid.sum(dim=-1).clamp(min=1.0)
    scores = (token_logp * valid).sum(dim=-1) / lengths

    keep = torch.ones_like(scores, dtype=torch.bool)
    if math.isfinite(min_teacher_logprob):
        keep = keep & (scores >= float(min_teacher_logprob))

    q = float(keep_top_quantile)
    if q > 0.0:
        q = min(max(q, 0.0), 1.0)
        threshold = torch.quantile(scores.detach().float(), 1.0 - q).to(device=scores.device)
        keep = keep & (scores >= threshold)

    kept = torch.ones_like(scores, dtype=teacher_logits.dtype)
    dropped = torch.full_like(scores, max(0.0, float(filter_weight)), dtype=teacher_logits.dtype)
    return torch.where(keep, kept, dropped)


def fire_opd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    token_weight_mode: str = "teacher_confidence",
    token_alpha: float = 1.0,
    token_weight_norm: str = "valid_mean",
    min_teacher_logprob: float = float("-inf"),
    keep_top_quantile: float = 0.0,
    filter_weight: float = 0.0,
    beta: float = 0.5,
    token_clip: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    FiRe-OPD baseline: filter weak trajectories, then softly reweight tokens.

    The trajectory proxy is the privileged teacher's average log-prob on the
    generated rollout; the token proxy follows FiRe's selective-distillation
    spirit without needing external span annotations.
    """
    mask = labels != -100
    token_weights = compute_fire_token_weights(
        student_logits,
        teacher_logits,
        labels,
        mode=token_weight_mode,
        alpha=token_alpha,
        norm=token_weight_norm,
    )
    trajectory_weights = compute_fire_trajectory_weights(
        teacher_logits,
        labels,
        min_teacher_logprob=min_teacher_logprob,
        keep_top_quantile=keep_top_quantile,
        filter_weight=filter_weight,
    )
    jsd = jsd_per_token_from_logits(student_logits, teacher_logits, beta=beta)
    loss = jsd * token_weights * trajectory_weights.view(-1, 1)
    if token_clip is not None:
        loss = loss.clamp(max=token_clip)
    return masked_token_average(loss, mask), token_weights, trajectory_weights


def permute_valid_weights_within_completion(
    weights: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Randomly permute final PGTM weights only among valid tokens per sample.

    This is a causal-position control: each completion retains exactly the same
    weight multiset, total weight, padding layout, and length.  Only the token
    positions that receive the weights change.
    """
    if weights.shape != mask.shape:
        raise ValueError(
            f"weights and mask must have the same shape, got {tuple(weights.shape)} and {tuple(mask.shape)}"
        )
    shuffled = weights.clone()
    for row_idx in range(weights.shape[0]):
        valid_idx = mask[row_idx].nonzero(as_tuple=False).flatten()
        if valid_idx.numel() > 1:
            permutation = torch.randperm(valid_idx.numel(), device=weights.device)
            shuffled[row_idx, valid_idx] = weights[row_idx, valid_idx[permutation]]
    return shuffled


def pgtm_loss_v2(
    student_logits: torch.Tensor,
    teacher_hint_logits: torch.Tensor,
    teacher_blind_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_ref_logits: Optional[torch.Tensor] = None,
    teacher_empty_logits: Optional[torch.Tensor] = None,
    gap_metric: str = "abs_kl",
    weight_mode: str = "exp_saturate",
    tau: float = 1.0,
    token_clip: Optional[float] = None,
    loss_type: str = "pgtm",
    pgtm_weight: float = 1.0,
    jsd_weight: float = 0.0,
    weight_norm: str = "none",
    artifact_gate: str = "none",
    artifact_token_ids: Optional[torch.Tensor] = None,
    artifact_weight: float = 1.0,
    weight_floor: float = 0.0,
    sample_weights: Optional[torch.Tensor] = None,
    sample_weighting: str = "none",
    gap_frontier_center: float = 0.35,
    gap_frontier_width: float = 0.20,
    gap_frontier_min_weight: float = 0.25,
    gap_frontier_norm: str = "batch_mean",
    purification_lambda: float = 1.0,
    permute_weights_within_completion: bool = False,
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
    
    if loss_type in ("pgtm", "combined", "jsd_gap_scale"):
        target = labels.clamp(min=0)  # use completion tokens, not student argmax
        gaps = compute_token_gap(
            target,
            teacher_hint_logits,
            teacher_blind_logits,
            metric=gap_metric,
            teacher_ref_logits=teacher_ref_logits,
            teacher_empty_logits=teacher_empty_logits,
            purification_lambda=purification_lambda,
        )
        weights = map_weights(gaps, tau=tau, mode=weight_mode)
        weights = normalize_weights(weights, mask, mode=weight_norm)
        weights = apply_artifact_gate(
            weights,
            labels,
            artifact_token_ids=artifact_token_ids,
            gate=artifact_gate,
            artifact_weight=artifact_weight,
        )
        weights = apply_weight_floor(weights, floor=weight_floor)
        if permute_weights_within_completion:
            weights = permute_valid_weights_within_completion(weights, mask)
        gaps_out, weights_out = gaps, weights
        
        # Weighted JSD: distill student toward teacher_hint,
        # weighted by per-token privilege gap (high gap = focus more)
        jsd = jsd_per_token_from_logits(student_logits, teacher_hint_logits)

        if loss_type == "jsd_gap_scale":
            # Uniform control: retain the raw PGTM aggregate scale but remove
            # all token-position allocation.  Scaling happens before clipping
            # to match the order used by the raw PGTM objective.
            if sample_weights is not None or sample_weighting != "none":
                raise ValueError("jsd_gap_scale only supports token-level gap scaling")
            gap_scale = masked_token_average(weights.detach(), mask)
            uniform_l = gap_scale * jsd
            if token_clip is not None:
                uniform_l = uniform_l.clamp(max=token_clip)
            total_loss += pgtm_weight * (uniform_l[mask].sum() / n_tokens)
        else:
            pgtm_l = weights * jsd
            if sample_weighting == "gap_frontier":
                if sample_weights is not None:
                    raise ValueError("gap_frontier derives sample weights from PGTM weights; do not pass sample_weights")
                sample_weights = compute_gap_frontier_sample_weights(
                    weights,
                    mask,
                    center=gap_frontier_center,
                    width=gap_frontier_width,
                    min_weight=gap_frontier_min_weight,
                    norm=gap_frontier_norm,
                )
            elif sample_weighting not in ("none", "paced"):
                raise ValueError(f"Unknown PGTM sample weighting: {sample_weighting}")

            if sample_weights is not None:
                if sample_weights.dim() != 1 or sample_weights.shape[0] != pgtm_l.shape[0]:
                    raise ValueError(
                        "sample_weights must have shape (batch_size,), got "
                        f"{tuple(sample_weights.shape)} for batch {pgtm_l.shape[0]}"
                    )
                pgtm_l = pgtm_l * sample_weights.to(device=pgtm_l.device, dtype=pgtm_l.dtype).view(-1, 1)
            if token_clip is not None:
                pgtm_l = pgtm_l.clamp(max=token_clip)
            total_loss += pgtm_weight * (pgtm_l[mask].sum() / n_tokens)
    
    if loss_type in ("jsd", "combined"):
        jsd = jsd_per_token_from_logits(student_logits, teacher_hint_logits)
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
                   choices=[
                       "abs_kl",
                       "kl_div",
                       "js_div",
                       "maxprob_shift",
                       "purified_subtract",
                       "question_conditioned",
                   ])
    g.add_argument("--pgtm_weight_mode", type=str, default="exp_saturate",
                   choices=["linear", "exp_saturate", "sigmoid", "topk", "rank", "norm"])
    g.add_argument("--pgtm_tau", type=float, default=1.0)
    g.add_argument("--pgtm_loss_type", type=str, default="pgtm",
                   choices=["pgtm", "jsd", "combined", "jsd_gap_scale"],
                   help="jsd_gap_scale uses the raw gap mean as a uniform pre-clip JSD scale")
    g.add_argument("--pgtm_weight", type=float, default=1.0)
    g.add_argument("--pgtm_weight_jsd", type=float, default=0.0)
    g.add_argument("--pgtm_weight_norm", type=str, default="none",
                   choices=["none", "valid_mean", "batch_mean"])
    g.add_argument("--pgtm_artifact_gate", type=str, default="none",
                   choices=["none", "template", "format"])
    g.add_argument("--pgtm_artifact_weight", type=float, default=1.0)
    g.add_argument("--pgtm_weight_floor", type=float, default=0.0)
    g.add_argument(
        "--pgtm_permute_weights_within_completion",
        action="store_true",
        help="Permute final PGTM weights among valid tokens within each completion.",
    )
    g.add_argument("--pgtm_sample_weighting", type=str, default="none",
                   choices=["none", "paced", "gap_frontier"])
    g.add_argument("--pgtm_sample_alpha", type=float, default=0.5)
    g.add_argument("--pgtm_sample_beta", type=float, default=0.5)
    g.add_argument("--pgtm_sample_eps", type=float, default=0.05)
    g.add_argument("--pgtm_sample_weight_norm", type=str, default="none",
                   choices=["none", "batch_mean"])
    g.add_argument("--pgtm_sample_missing", type=str, default="one",
                   choices=["one", "error"])
    g.add_argument("--pgtm_gap_frontier_center", type=float, default=0.35)
    g.add_argument("--pgtm_gap_frontier_width", type=float, default=0.20)
    g.add_argument("--pgtm_gap_frontier_min_weight", type=float, default=0.25)
    g.add_argument("--pgtm_gap_frontier_norm", type=str, default="batch_mean",
                   choices=["none", "batch_mean"])
    g.add_argument("--purification_lambda", type=float, default=1.0)
    g.add_argument("--use_purified_opsd", action="store_true")
    g.add_argument("--purified_opsd_mode", type=str, default="subtract",
                   choices=["subtract", "question_conditioned"])
    g.add_argument("--use_fire_opd", action="store_true")
    g.add_argument("--fire_token_weight_mode", type=str, default="teacher_confidence",
                   choices=["none", "teacher_confidence", "confidence_gap"])
    g.add_argument("--fire_token_alpha", type=float, default=1.0)
    g.add_argument("--fire_token_weight_norm", type=str, default="valid_mean",
                   choices=["none", "valid_mean", "batch_mean"])
    g.add_argument("--fire_min_teacher_logprob", type=float, default=float("-inf"))
    g.add_argument("--fire_keep_top_quantile", type=float, default=0.0)
    g.add_argument("--fire_filter_weight", type=float, default=0.0)
    g.add_argument("--pgtm_ema", type=float, default=0.0)
    g.add_argument("--use_antisigned", action="store_true")
    return g
