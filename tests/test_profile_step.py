"""Tests for scripts/diagnostics/profile_step.py with a tiny stand-in model (no downloads)."""

from __future__ import annotations

import json
import types

import pytest
import torch
from torch import nn

import mermaidseg.model.models as models_mod
from mermaidseg.io import ConfigDict
from scripts.diagnostics.profile_step import (
    build_synthetic_meta_model,
    microbenchmarks,
    profile_steps,
    synthetic_batches,
    train_step,
)

NUM_CLASSES = 4


class _TinyEncoderModel(nn.Module):
    """Has an ``encoder`` like the DINOv3 models, so the encoder benchmark applies."""

    def __init__(self, num_classes: int = NUM_CLASSES, **_ignored):
        super().__init__()
        self.encoder = nn.Conv2d(3, 8, kernel_size=1)
        self.head = nn.Conv2d(8, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor, **_):
        return types.SimpleNamespace(logits=self.head(self.encoder(x)))


def _config(**training_overrides) -> ConfigDict:
    training = {
        "training_mode": "standard",
        "class_subset": ["a", "b", "c"],  # 3 classes + background = NUM_CLASSES
        "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
        "optimizer": {"type": "AdamW", "lr": 1e-2},
        **training_overrides,
    }
    return ConfigDict(
        {
            "run_name": "profile-test",
            "model": {"name": "TinyEncoderModel", "input_size": [16, 16]},
            "training": training,
        }
    )


@pytest.fixture
def meta(monkeypatch):
    monkeypatch.setattr(models_mod, "TinyEncoderModel", _TinyEncoderModel, raising=False)
    return build_synthetic_meta_model(_config(), device="cpu")


def test_synthetic_meta_model_sizes_classes_from_subset(meta):
    assert meta.model.head.out_channels == NUM_CLASSES


def test_synthetic_rejects_concept_modes(monkeypatch):
    monkeypatch.setattr(models_mod, "TinyEncoderModel", _TinyEncoderModel, raising=False)
    with pytest.raises(ValueError, match="standard"):
        build_synthetic_meta_model(_config(training_mode="concept-bottleneck"), device="cpu")


def test_synthetic_batches_shapes_and_label_range():
    batches = synthetic_batches(
        3, batch_size=2, input_size=(16, 12), num_classes=NUM_CLASSES, seed=0
    )
    assert len(batches) == 3
    images, labels = batches[0]
    assert images.shape == (2, 3, 16, 12)
    assert labels.shape == (2, 16, 12)
    assert labels.dtype == torch.long
    assert labels.min() >= 0 and labels.max() < NUM_CLASSES


def test_train_step_updates_weights(meta):
    images, labels = synthetic_batches(1, 2, (16, 16), NUM_CLASSES, seed=0)[0]
    before = meta.model.head.weight.detach().clone()
    loss = train_step(meta, images, labels)
    assert loss is not None and torch.isfinite(torch.tensor(loss))
    assert not torch.equal(before, meta.model.head.weight)


def test_train_step_skips_empty_batch(meta):
    empty = (torch.empty(0, 3, 16, 16), torch.empty(0, 16, 16, dtype=torch.long))
    assert train_step(meta, *empty) is None


def test_profile_steps_writes_trace_and_tables(meta, tmp_path):
    batches = iter(synthetic_batches(4, 2, (16, 16), NUM_CLASSES, seed=0))
    report = profile_steps(meta, batches, wait=1, warmup=1, active=2, out_dir=tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert trace["traceEvents"]
    tables = (tmp_path / "operators.txt").read_text()
    assert "forward" in tables and "data_loading" in tables
    assert report == tables


def test_microbenchmarks_cover_encoder_forward_and_train_step(meta):
    images, labels = synthetic_batches(1, 2, (16, 16), NUM_CLASSES, seed=0)[0]
    table = microbenchmarks(meta, images, labels, min_run_time=0.05)
    for name in ("encoder", "forward (no grad)", "train step"):
        assert name in table


def test_microbenchmarks_skip_encoder_when_model_has_none(meta):
    del meta.model.encoder  # a model without an encoder attribute
    meta.model.forward = lambda x, **_: types.SimpleNamespace(
        logits=meta.model.head(torch.zeros(x.shape[0], 8, *x.shape[-2:]))
    )
    images, labels = synthetic_batches(1, 2, (16, 16), NUM_CLASSES, seed=0)[0]
    assert "encoder" not in microbenchmarks(meta, images, labels, min_run_time=0.05)


def test_synthetic_rejects_hierarchy_losses(monkeypatch):
    monkeypatch.setattr(models_mod, "TinyEncoderModel", _TinyEncoderModel, raising=False)
    config = _config(loss={"type": "TaxonomicalLoss", "ignore_index": 0})
    with pytest.raises(ValueError, match="TaxonomicalLoss"):
        build_synthetic_meta_model(config, device="cpu")


def test_cycle_refuses_an_empty_loader():
    from scripts.diagnostics.profile_step import _cycle

    with pytest.raises(ValueError, match="no batches"):
        next(_cycle([]))
