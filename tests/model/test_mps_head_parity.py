"""MPS output must match CPU for the token heads on the strided prefix-dropped slice.

Guards against MPS conv2d bugs on non-contiguous input: torch 2.7 raises, and M5 chips
on macOS < 26.5 return silently wrong values (pytorch/pytorch#169342). Sizes mirror
DINOv3 ViT-B/16 at 512px: 5 prefix tokens, a 32x32 patch grid, 768 channels.
"""

from __future__ import annotations

import pytest
import torch

from mermaidseg.model.models import ConceptHead, LinearClassifier

pytestmark = pytest.mark.mps

PREFIX, GRID, CHANNELS, BATCH, OUT = 5, 32, 768, 2, 40


@pytest.mark.parametrize(
    "make_head",
    [
        lambda: LinearClassifier(CHANNELS, GRID, GRID, num_labels=OUT),
        lambda: ConceptHead(CHANNELS, GRID, GRID, num_concepts=OUT),
    ],
    ids=["LinearClassifier", "ConceptHead"],
)
def test_head_forward_and_grad_match_cpu_on_strided_tokens(make_head):
    torch.manual_seed(0)
    cpu_head = make_head()
    mps_head = make_head().to("mps")
    mps_head.load_state_dict(cpu_head.state_dict())
    hidden = torch.randn(BATCH, PREFIX + GRID * GRID, CHANNELS)

    results = []
    for head, device in [(cpu_head, "cpu"), (mps_head, "mps")]:
        h = hidden.detach().to(device).requires_grad_()
        out = head(h[:, PREFIX:, :])  # the strided slice the models pass in
        out.square().mean().backward()
        results.append((out.detach().cpu(), h.grad.cpu()))

    (cpu_out, cpu_grad), (mps_out, mps_grad) = results
    torch.testing.assert_close(mps_out, cpu_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(mps_grad, cpu_grad, rtol=1e-4, atol=1e-4)
