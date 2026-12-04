"""The taxonomical loss terms must match the full-resolution reference exactly.

``_tree_distance_loss`` and ``_level_cross_entropy`` used to build (B, H, W, C) tensors
over every pixel, although with point labels ~99% of pixels are ignored; at 512x512 that
is ~600 MB per batch and swaps on Apple-silicon unified memory. They now work on labeled
pixels only. These tests pin the values and gradients to the original full-resolution
formulas (copied below).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mermaidseg.model.loss import _level_cross_entropy, _tree_distance_loss

IGNORE = 0
DAMPING = 100.0


def _reference_tree_distance(outputs, targets, distance_matrix):
    valid_mask = targets != IGNORE
    if not valid_mask.any():
        return outputs.sum() * 0.0
    probs = F.softmax(outputs, dim=1)
    dist_rows = distance_matrix[targets.clamp(0, outputs.size(1) - 1)]
    expected = (probs.permute(0, 2, 3, 1) * dist_rows).sum(dim=-1)
    valid = expected[valid_mask]
    return valid.sum() / (valid.numel() + DAMPING)


def _reference_level_ce(outputs, targets, level_remap):
    valid_mask = targets != IGNORE
    members = (level_remap != IGNORE).nonzero(as_tuple=False).view(-1)
    if members.numel() == 0 or not valid_mask.any():
        return outputs.sum() * 0.0
    num_classes = outputs.size(1)
    member_mask = torch.zeros(num_classes, dtype=torch.bool, device=outputs.device)
    member_mask[members] = True
    member_mask[IGNORE] = False
    out_mask = ~member_mask
    out_mask[IGNORE] = False
    if not out_mask.any():
        return outputs.sum() * 0.0
    in_logit = torch.logsumexp(outputs[:, member_mask], dim=1)
    out_logit = torch.logsumexp(outputs[:, out_mask], dim=1)
    binary_logits = torch.stack([out_logit, in_logit], dim=1)
    binary_target = member_mask.long()[targets.clamp(0, num_classes - 1)]
    per_pixel = F.cross_entropy(binary_logits, binary_target, reduction="none")
    valid = per_pixel[valid_mask]
    return valid.sum() / (valid.numel() + DAMPING)


def _point_batch(seed: int, labeled_fraction: float, num_classes: int = 9):
    g = torch.Generator().manual_seed(seed)
    outputs = torch.randn(3, num_classes, 16, 20, generator=g)
    targets = torch.randint(1, num_classes, (3, 16, 20), generator=g)
    keep = torch.rand(3, 16, 20, generator=g) < labeled_fraction
    targets = torch.where(keep, targets, torch.zeros_like(targets))
    d = torch.rand(num_classes, num_classes, generator=g)
    distance_matrix = (d + d.T).fill_diagonal_(0.0)
    return outputs, targets, distance_matrix


def _value_and_grad(fn, outputs, *args):
    x = outputs.clone().requires_grad_(True)
    loss = fn(x, *args)
    loss.backward()
    return loss.detach(), x.grad


@pytest.mark.parametrize("labeled_fraction", [0.02, 0.5, 1.0, 0.0])
def test_tree_distance_matches_full_resolution(labeled_fraction: float) -> None:
    outputs, targets, dist = _point_batch(0, labeled_fraction)
    new_v, new_g = _value_and_grad(
        lambda x, t, d: _tree_distance_loss(
            x, t, d, ignore_index=IGNORE, damping_denominator=DAMPING
        ),
        outputs,
        targets,
        dist,
    )
    ref_v, ref_g = _value_and_grad(_reference_tree_distance, outputs, targets, dist)
    torch.testing.assert_close(new_v, ref_v)
    if ref_g is None:
        assert new_g is None or not new_g.any()
    else:
        torch.testing.assert_close(new_g, ref_g)


@pytest.mark.parametrize(
    ("labeled_fraction", "members"),
    [(0.02, [1, 2, 3]), (0.5, [4]), (1.0, [1, 2, 3, 4, 5, 6, 7, 8]), (0.0, [2, 3]), (0.3, [])],
    ids=["sparse", "single-member", "spans-all", "no-labels", "no-members"],
)
def test_level_ce_matches_full_resolution(labeled_fraction: float, members: list[int]) -> None:
    outputs, targets, _ = _point_batch(1, labeled_fraction)
    level_remap = torch.zeros(outputs.size(1), dtype=torch.long)
    level_remap[members] = 1
    new_v, new_g = _value_and_grad(
        lambda x, t, r: _level_cross_entropy(
            x, t, r, ignore_index=IGNORE, damping_denominator=DAMPING
        ),
        outputs,
        targets,
        level_remap,
    )
    ref_v, ref_g = _value_and_grad(_reference_level_ce, outputs, targets, level_remap)
    torch.testing.assert_close(new_v, ref_v)
    if ref_g is None:
        assert new_g is None or not new_g.any()
    else:
        torch.testing.assert_close(new_g, ref_g)
