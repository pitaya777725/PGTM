import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pgtm_v2 import *
import torch, argparse
t = torch.randn(2, 5, 10)
gaps = compute_token_gap(t.argmax(-1), t, t, metric='abs_kl')
w = map_weights(gaps, tau=1.0, mode='exp_saturate')
print('Gaps:', gaps.shape)
print('Weights:', w.shape)

student = torch.randn(2, 4, 16)
hint = torch.randn(2, 4, 16)
blind = torch.randn(2, 4, 16)
labels = torch.randint(0, 16, (2, 4))
loss_unweighted, _, _ = pgtm_loss_v2(student, hint, blind, labels, token_clip=None)
loss_weighted, _, _ = pgtm_loss_v2(
    student,
    hint,
    blind,
    labels,
    token_clip=None,
    sample_weights=torch.tensor([1.0, 0.0]),
)
loss_zero, _, _ = pgtm_loss_v2(
    student,
    hint,
    blind,
    labels,
    token_clip=None,
    sample_weights=torch.zeros(2),
)
assert torch.isfinite(loss_unweighted)
assert torch.isfinite(loss_weighted)
assert torch.isclose(loss_zero, torch.zeros_like(loss_zero))
assert loss_weighted <= loss_unweighted * 2.0

frontier_weights = compute_gap_frontier_sample_weights(
    torch.tensor([[0.35, 0.35, 0.35, 0.35], [0.02, 0.02, 0.02, 0.02]]),
    torch.ones(2, 4, dtype=torch.bool),
    center=0.35,
    width=0.20,
    min_weight=0.25,
    norm="none",
)
assert frontier_weights[0] > frontier_weights[1]
assert torch.all(frontier_weights >= 0.25)

loss_frontier, _, _ = pgtm_loss_v2(
    student,
    hint,
    blind,
    labels,
    token_clip=None,
    sample_weighting="gap_frontier",
)
assert torch.isfinite(loss_frontier)

purified_gap = compute_token_gap(
    labels,
    hint,
    blind,
    metric="purified_subtract",
    teacher_ref_logits=hint,
    teacher_empty_logits=blind,
    purification_lambda=1.0,
)
assert torch.allclose(purified_gap, torch.zeros_like(purified_gap), atol=1e-6)

loss_purified = purified_opsd_loss(
    student,
    hint,
    blind,
    hint,
    blind,
    labels,
    token_clip=None,
)
assert torch.isfinite(loss_purified)

loss_fire_zero, fire_token_weights, fire_traj_weights = fire_opd_loss(
    student,
    hint,
    labels,
    min_teacher_logprob=1e9,
    filter_weight=0.0,
    token_clip=None,
)
assert torch.isclose(loss_fire_zero, torch.zeros_like(loss_fire_zero))
assert torch.isfinite(fire_token_weights).all()
assert torch.equal(fire_traj_weights, torch.zeros_like(fire_traj_weights))

floored = apply_weight_floor(torch.tensor([[0.0, 0.2, 1.5]]), floor=0.3)
assert torch.allclose(floored, torch.tensor([[0.3, 0.3, 1.5]]))

loss_floor, _, weights_floor = pgtm_loss_v2(
    student,
    hint,
    blind,
    labels,
    token_clip=None,
    weight_mode="linear",
    tau=1e9,
    weight_floor=0.3,
)
assert torch.isfinite(loss_floor)
assert weights_floor is not None
assert weights_floor[labels != -100].min() >= 0.3

torch.manual_seed(7)
weights_control = torch.tensor([[0.1, 0.2, 0.3, 9.9], [0.4, 0.5, 9.9, 9.9]])
mask_control = torch.tensor([[True, True, True, False], [True, True, False, False]])
shuffled_control = permute_valid_weights_within_completion(weights_control, mask_control)
for row_idx in range(weights_control.shape[0]):
    valid = mask_control[row_idx]
    assert torch.equal(
        torch.sort(shuffled_control[row_idx, valid]).values,
        torch.sort(weights_control[row_idx, valid]).values,
    )
    assert torch.equal(shuffled_control[row_idx, ~valid], weights_control[row_idx, ~valid])
assert torch.equal(shuffled_control[0, mask_control[0]].sum(), weights_control[0, mask_control[0]].sum())

shuffled_loss, _, shuffled_loss_weights = pgtm_loss_v2(
    student,
    hint,
    blind,
    labels,
    token_clip=None,
    permute_weights_within_completion=True,
)
assert shuffled_loss_weights is not None
assert torch.isfinite(shuffled_loss)

p = argparse.ArgumentParser()
add_pgtm_v2_args(p)
a = p.parse_args([])
print('PGTM v2 args OK:', a.pgtm_gap_metric)
a2 = p.parse_args(["--pgtm_sample_weighting", "gap_frontier"])
assert a2.pgtm_sample_weighting == "gap_frontier"
a3 = p.parse_args(["--pgtm_weight_floor", "0.3"])
assert a3.pgtm_weight_floor == 0.3
a4 = p.parse_args(["--use_purified_opsd", "--purified_opsd_mode", "question_conditioned"])
assert a4.use_purified_opsd and a4.purified_opsd_mode == "question_conditioned"
a5 = p.parse_args(["--use_fire_opd", "--fire_keep_top_quantile", "0.5"])
assert a5.use_fire_opd and a5.fire_keep_top_quantile == 0.5
a6 = p.parse_args(["--pgtm_permute_weights_within_completion"])
assert a6.pgtm_permute_weights_within_completion
print('ALL TESTS PASSED!')
