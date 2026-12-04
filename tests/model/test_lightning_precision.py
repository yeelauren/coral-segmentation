"""trainer_precision maps device + AMP config onto a Lightning precision string."""

import pytest
import torch

from mermaidseg.model.fit import trainer_precision


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_cpu_is_always_32_true(dtype):
    assert trainer_precision(torch.device("cpu"), True, dtype) == "32-true"


def test_mps_is_bf16_mixed_when_enabled():
    mps = torch.device("mps")
    assert trainer_precision(mps, True, None) == "bf16-mixed"
    assert trainer_precision(mps, False, None) == "32-true"


def test_cuda_follows_config(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    cuda = torch.device("cuda")
    assert trainer_precision(cuda, True, None) == "16-mixed"
    assert trainer_precision(cuda, True, "bfloat16") == "bf16-mixed"


def test_cuda_without_bf16_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: False)
    assert trainer_precision(torch.device("cuda"), True, "bfloat16") == "32-true"
