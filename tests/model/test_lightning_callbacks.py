"""``LoadFailureGuard``: ``train_model``'s per-epoch load-failure check under Lightning.

Runs offline on CPU with a tiny stub model; each test builds its ``Trainer`` inline.
"""

from __future__ import annotations

import types

import lightning as L
import pytest
import torch
from torch import nn

import mermaidseg.model.models as models_mod
from mermaidseg.io import ConfigDict
from mermaidseg.model.callbacks import LoadFailureGuard
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.lightning_module import SegmentationModule
from mermaidseg.model.meta import MetaModel

NUM_CLASSES = 3
SIZE = 8
BATCH_SIZE = 2

pytestmark = pytest.mark.filterwarnings("ignore:GPU available but not used")

# Every training batch is empty here, so ``training_step`` returns ``None`` (a skipped step).
_SKIP_WARNING = "ignore:`training_step` returned `None`:UserWarning"


class _Head(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, in_ch: int = 3):
        super().__init__()
        self.head = nn.Conv2d(in_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> types.SimpleNamespace:
        return types.SimpleNamespace(logits=self.head(x))


class _FailureCountingDataset:
    """Stands in for ``BaseCoralDataset``'s cumulative ``num_load_failures()``."""

    def __init__(self):
        self.failures = 0

    def num_load_failures(self) -> int:
        return self.failures


class _Loader:
    """A sized iterable over ``(images, labels)`` batches with a ``.dataset``.

    ``failed[i]`` items of batch ``i`` fail to load: they count as load failures on the
    dataset and are dropped from the batch, as the collate function drops them.
    """

    def __init__(self, failed: list[int], *, seed: int = 0):
        self.dataset = _FailureCountingDataset()
        self.failed = failed
        self.seed = seed

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed)
        for n_failed in self.failed:
            self.dataset.failures += n_failed
            n = BATCH_SIZE - n_failed
            yield (
                torch.randn(n, 3, SIZE, SIZE, generator=gen),
                torch.randint(0, NUM_CLASSES, (n, SIZE, SIZE), generator=gen),
            )

    def __len__(self) -> int:
        return len(self.failed)


def _module(monkeypatch, *, iters: int, epochs: int) -> SegmentationModule:
    monkeypatch.setattr(models_mod, "HeadStub", _Head, raising=False)
    meta = MetaModel(
        run_name="lightning-callbacks-test",
        num_classes=NUM_CLASSES,
        model_kwargs=ConfigDict({"name": "HeadStub"}),
        device="cpu",
        training_kwargs=ConfigDict(
            {
                "training_mode": "standard",
                "iterations_per_train_epoch": iters,
                "iterations_per_val_epoch": 1,
                "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
                "optimizer": {"type": "AdamW", "lr": 1e-2},
            }
        ),
    )
    return SegmentationModule(
        meta,
        Evaluator(num_classes=NUM_CLASSES, device="cpu"),
        iters_per_train_epoch=iters,
        total_epochs=epochs,
    )


def _trainer(*, iters: int, callbacks=()):
    return L.Trainer(
        accelerator="cpu",
        devices=1,
        precision="32-true",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        max_epochs=-1,
        max_steps=-1,
        check_val_every_n_epoch=None,
        val_check_interval=iters,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        callbacks=list(callbacks),
    )


class _ValidationCount(L.Callback):
    def __init__(self):
        self.count = 0

    def on_validation_end(self, trainer, pl_module):
        self.count += 1


@pytest.mark.filterwarnings(_SKIP_WARNING)
def test_guard_raises_on_all_empty_epoch(monkeypatch):
    iters = 2
    module = _module(monkeypatch, iters=iters, epochs=2)
    train = _Loader([BATCH_SIZE] * iters)  # every item of every batch fails
    validations = _ValidationCount()

    with pytest.raises(RuntimeError, match="load-failure rate") as excinfo:
        _trainer(iters=iters, callbacks=[LoadFailureGuard(), validations]).fit(
            module, train_dataloaders=train, val_dataloaders=_Loader([0], seed=1)
        )

    # Today's message for our epoch 0, raised before that epoch's validation ran.
    assert str(excinfo.value).startswith(
        "Epoch 0: train load-failure rate 100.0% (4/4) exceeds max_load_failure_rate=5.0%."
    )
    assert validations.count == 0


def test_guard_rate_is_per_epoch(monkeypatch):
    """Each epoch loses 1 of 4 items (25%). With a 30% limit, only a count that wasn't
    re-snapshotted after epoch 0 would trip epoch 1 (2/5 = 40%). A 20% limit trips epoch 0."""
    iters = 2
    train_failed = [1, 0]

    module = _module(monkeypatch, iters=iters, epochs=2)
    validations = _ValidationCount()
    _trainer(iters=iters, callbacks=[LoadFailureGuard(max_rate=0.3), validations]).fit(
        module, train_dataloaders=_Loader(train_failed), val_dataloaders=_Loader([0], seed=1)
    )
    assert validations.count == 2

    module = _module(monkeypatch, iters=iters, epochs=2)
    with pytest.raises(RuntimeError, match=r"Epoch 0: train load-failure rate 25\.0% \(1/4\)"):
        _trainer(iters=iters, callbacks=[LoadFailureGuard(max_rate=0.2)]).fit(
            module, train_dataloaders=_Loader(train_failed), val_dataloaders=_Loader([0], seed=1)
        )


def test_guard_disabled_with_none(monkeypatch):
    iters = 2
    module = _module(monkeypatch, iters=iters, epochs=1)
    validations = _ValidationCount()
    _trainer(iters=iters, callbacks=[LoadFailureGuard(max_rate=None), validations]).fit(
        module, train_dataloaders=_Loader([1, 1]), val_dataloaders=_Loader([0], seed=1)
    )
    assert validations.count == 1
