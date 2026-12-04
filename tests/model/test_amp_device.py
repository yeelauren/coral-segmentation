"""MetaModel autocast per device: off on CPU, bf16 without GradScaler on MPS."""

from __future__ import annotations

import types

import pytest
import torch
from torch import nn

import mermaidseg.model.models as models_mod
from mermaidseg.io import ConfigDict
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.meta import MetaModel, _resolve_amp

NUM_CLASSES = 3
BF16, FP16 = torch.bfloat16, torch.float16


@pytest.mark.parametrize(
    ("device_type", "enabled", "dtype", "bf16_ok", "expected"),
    [
        ("cpu", True, FP16, True, (False, FP16)),
        ("cuda", False, FP16, True, (False, FP16)),
        ("cuda", True, FP16, True, (True, FP16)),
        ("cuda", True, BF16, True, (True, BF16)),
        ("cuda", True, BF16, False, (False, BF16)),
        ("mps", True, FP16, True, (True, BF16)),
        ("mps", True, BF16, True, (True, BF16)),
    ],
)
def test_resolve_amp(monkeypatch, device_type, enabled, dtype, bf16_ok, expected):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16_ok)
    assert _resolve_amp(device_type, enabled, dtype) == expected


class _TinyLogitsModel(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.head = nn.Conv2d(3, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor):
        return types.SimpleNamespace(logits=self.head(x))


def _make_meta(monkeypatch, device: str) -> MetaModel:
    monkeypatch.setattr(models_mod, "TinyLogitsModel", _TinyLogitsModel, raising=False)
    training = {
        "training_mode": "standard",
        "iterations_per_train_epoch": 1,
        "mixed_precision": True,
        "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
        "optimizer": {"type": "AdamW", "lr": 1e-2},
    }
    return MetaModel(
        run_name="amp-test",
        num_classes=NUM_CLASSES,
        model_kwargs=ConfigDict({"name": "TinyLogitsModel"}),
        device=device,
        training_kwargs=ConfigDict(training),
    )


def test_cpu_disables_amp(monkeypatch):
    meta = _make_meta(monkeypatch, "cpu")
    assert not meta.use_amp
    assert not meta.scaler.is_enabled()


@pytest.mark.mps
def test_mps_train_epoch_runs_head_in_bf16(monkeypatch):
    meta = _make_meta(monkeypatch, "mps")
    assert not meta.scaler.is_enabled()
    seen = []
    meta.model.head.register_forward_hook(lambda _m, _i, out: seen.append(out.dtype))
    batch = (torch.randn(2, 3, 8, 8), torch.randint(0, NUM_CLASSES, (2, 8, 8)))
    loss, _, _ = meta.train_epoch([batch], Evaluator(num_classes=NUM_CLASSES, device="mps"))
    assert seen == [BF16]
    assert torch.isfinite(torch.tensor(loss))


def _one_batch(device: str):
    return [(torch.randn(2, 3, 8, 8), torch.randint(0, NUM_CLASSES, (2, 8, 8)))], Evaluator(
        num_classes=NUM_CLASSES, device=device
    )


def test_cpu_train_epoch_never_syncs_a_device(monkeypatch):
    meta = _make_meta(monkeypatch, "cpu")

    def fail():
        raise AssertionError("device sync on CPU")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    monkeypatch.setattr(torch.mps, "synchronize", fail)
    meta.train_epoch(*_one_batch("cpu"))


@pytest.mark.mps
def test_mps_train_epoch_syncs_for_timing(monkeypatch):
    meta = _make_meta(monkeypatch, "mps")
    calls = []
    real_sync = torch.mps.synchronize
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append(1) or real_sync())
    meta.train_epoch(*_one_batch("mps"))
    assert calls
