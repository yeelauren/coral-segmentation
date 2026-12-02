"""Train/eval mode switching and LR-warmup resume in ``MetaModel``.

Runs offline on CPU with a tiny stub model that has dropout, so a wrong mode is visible.
"""

from __future__ import annotations

import types

import pytest
import torch
from torch import nn

import mermaidseg.model.models as models_mod
from mermaidseg.io import ConfigDict
from mermaidseg.model.meta import MetaModel

NUM_CLASSES = 3


class _ModeRecordingModel(nn.Module):
    """Standard-mode stub that records ``self.training`` on every forward pass."""

    def __init__(self, num_classes: int = NUM_CLASSES, in_ch: int = 3):
        super().__init__()
        self.dropout = nn.Dropout(p=0.5)
        self.head = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        self.modes: list[bool] = []

    def forward(self, x: torch.Tensor) -> types.SimpleNamespace:
        self.modes.append(self.training)
        return types.SimpleNamespace(logits=self.head(self.dropout(x)))


def _make_meta(
    monkeypatch: pytest.MonkeyPatch, *, warmup_iters: int = 0, iters: int = 2
) -> MetaModel:
    monkeypatch.setattr(models_mod, "ModeRecordingModel", _ModeRecordingModel, raising=False)
    cfg: dict = {
        "training_mode": "standard",
        "iterations_per_train_epoch": iters,
        "iterations_per_val_epoch": iters,
        "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
        "optimizer": {"type": "AdamW", "lr": 1e-2},
    }
    if warmup_iters:
        cfg["scheduler"] = {
            "type": "PolynomialLR",
            "total_iters": 100,
            "power": 1.0,
            "warmup_iters": warmup_iters,
            "warmup_start_factor": 0.01,
        }
    return MetaModel(
        run_name="trainer-state-test",
        num_classes=NUM_CLASSES,
        model_kwargs=ConfigDict({"name": "ModeRecordingModel"}),
        device="cpu",
        training_kwargs=ConfigDict(cfg),
    )


def _loader(n_batches: int = 2, bs: int = 2, size: int = 8) -> list:
    torch.manual_seed(123)
    return [
        (torch.randn(bs, 3, size, size), torch.randint(0, NUM_CLASSES, (bs, size, size)))
        for _ in range(n_batches)
    ]


def _lrs(meta: MetaModel) -> list[float]:
    return [group["lr"] for group in meta.optimizer.param_groups]


def test_validation_runs_in_eval_mode_and_training_returns_to_train_mode(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch)
    model = meta.model

    meta.train_epoch(_loader())
    meta.model.eval()  # what train_model does before validation
    meta.validation_epoch(_loader())
    meta.train_epoch(_loader())

    assert model.modes == [True, True, False, False, True, True]


def test_validation_is_eval_mode_even_if_caller_left_train_mode(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch)
    meta.model.train()

    meta.validation_epoch(_loader())

    assert meta.model.modes == [False, False]


def test_warmup_state_round_trip_continues_the_schedule(monkeypatch):
    torch.manual_seed(0)
    original = _make_meta(monkeypatch, warmup_iters=10)
    original.train_epoch(_loader())  # 2 of 10 warmup steps
    optimizer_state = original.optimizer.state_dict()
    warmup_state = original.warmup_state_dict()

    torch.manual_seed(0)
    resumed = _make_meta(monkeypatch, warmup_iters=10)
    resumed.optimizer.load_state_dict(optimizer_state)
    resumed.load_warmup_state_dict(warmup_state)

    assert resumed._warmup_iters_completed == 2
    assert _lrs(resumed) == pytest.approx(_lrs(original))
    original.train_epoch(_loader())
    resumed.train_epoch(_loader())
    assert _lrs(resumed) == pytest.approx(_lrs(original))


def test_resume_without_warmup_state_does_not_rerun_warmup(monkeypatch):
    """Old checkpoints have no warmup state; re-running warmup on the restored LR
    multiplies it by 1 / warmup_start_factor."""
    torch.manual_seed(0)
    original = _make_meta(monkeypatch, warmup_iters=4)
    for _ in range(2):
        original.train_epoch(_loader())  # warmup finished: 4 of 4 steps
    restored_lrs = _lrs(original)

    torch.manual_seed(0)
    resumed = _make_meta(monkeypatch, warmup_iters=4)
    resumed.optimizer.load_state_dict(original.optimizer.state_dict())
    resumed.load_warmup_state_dict(None)
    resumed.train_epoch(_loader())

    assert resumed._warmup_iters_completed == resumed.warmup_iters
    assert _lrs(resumed) == pytest.approx(restored_lrs)
    assert max(_lrs(resumed)) <= 1e-2 + 1e-12


def test_load_warmup_state_is_a_no_op_without_warmup(monkeypatch):
    meta = _make_meta(monkeypatch)
    meta.load_warmup_state_dict({"iters_completed": 5})
    assert meta._warmup_iters_completed == 0
