"""``LoadFailureGuard``, ``EpochTiming`` and ``EpochReporter``: ``train_model``'s
per-epoch load-failure check, timing and MLflow reporting under Lightning.

Runs offline on CPU with a tiny stub model; each test builds its ``Trainer`` inline.
"""

from __future__ import annotations

import time
import types

import lightning as L
import numpy as np
import pytest
import torch
from torch import nn

import mermaidseg.model.models as models_mod
from mermaidseg.io import ConfigDict
from mermaidseg.model.callbacks import EpochReporter, EpochTiming, LoadFailureGuard
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.lightning_module import SegmentationModule
from mermaidseg.model.meta import MetaModel
from mermaidseg.model.train import train_model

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


# --- EpochTiming and EpochReporter -------------------------------------------------------

# Wall-clock keys: present in both engines, but their values differ run to run.
_TIMING_KEYS = {
    "train/data_loading_sec",
    "train/forward_sec",
    "train/backward_sec",
    "train/time_taken",
    "train/samples_per_sec",
    "train/data_loading_pct",
    "train/gpu_peak_memory_mb",
    "train/total_training_sec",
    "validation/time_taken",
}


class _Batches:
    """A sized iterable of prebuilt batches (not a ``DataLoader``, not a ``list``)."""

    def __init__(self, batches: list):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def _batches(n: int, *, seed: int) -> _Batches:
    gen = torch.Generator().manual_seed(seed)
    return _Batches(
        [
            (
                torch.randn(BATCH_SIZE, 3, SIZE, SIZE, generator=gen),
                torch.randint(0, NUM_CLASSES, (BATCH_SIZE, SIZE, SIZE), generator=gen),
            )
            for _ in range(n)
        ]
    )


class _RecordingLogger:
    """The parts of ``Logger`` that ``train_model`` and ``EpochReporter`` touch; keeps
    every ``log`` call in order."""

    log_epochs = 1
    log_checkpoint = None

    def __init__(self):
        self.calls: list[tuple[int, dict]] = []

    def log(self, metrics: dict, step: int) -> None:
        self.calls.append((step, dict(metrics)))

    def save_model_checkpoint(self, *args, **kwargs) -> None:
        pass


def _reporting_meta(monkeypatch, *, iters: int, epochs: int, scheduler: bool) -> MetaModel:
    monkeypatch.setattr(models_mod, "HeadStub", _Head, raising=False)
    cfg: dict = {
        "training_mode": "standard",
        "epochs": epochs,
        "iterations_per_train_epoch": iters,
        "iterations_per_val_epoch": 1,
        "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
        "optimizer": {"type": "AdamW", "lr": 1e-2},
    }
    if scheduler:
        cfg["scheduler"] = {"type": "PolynomialLR", "total_iters": 4, "power": 1, "warmup_iters": 1}
    return MetaModel(
        run_name="lightning-reporter-test",
        num_classes=NUM_CLASSES,
        model_kwargs=ConfigDict({"name": "HeadStub"}),
        device="cpu",
        training_kwargs=ConfigDict(cfg),
    )


def _fit_reporter(monkeypatch, *, iters, epochs, logger, scheduler, train, val, names=()):
    torch.manual_seed(0)
    meta = _reporting_meta(monkeypatch, iters=iters, epochs=epochs, scheduler=scheduler)
    module = SegmentationModule(
        meta,
        Evaluator(num_classes=NUM_CLASSES, device="cpu"),
        iters_per_train_epoch=iters,
        total_epochs=epochs,
        val_loader_names=names,
    )
    timing = EpochTiming()
    reporter = EpochReporter(logger, timing)
    # fit() puts EpochTiming first, so its last_epoch is complete when the reporter reads it.
    _trainer(iters=iters, callbacks=[timing, reporter]).fit(
        module, train_dataloaders=train, val_dataloaders=val
    )
    return timing, reporter


def test_reporter_keys_and_steps_match_legacy(monkeypatch):
    iters, epochs = 2, 2
    train = _batches(iters, seed=1)
    combined, val_a, val_b = _batches(1, seed=2), _batches(1, seed=3), _batches(1, seed=4)

    torch.manual_seed(0)
    legacy = _reporting_meta(monkeypatch, iters=iters, epochs=epochs, scheduler=True)
    legacy_logger = _RecordingLogger()
    train_model(
        legacy,
        Evaluator(num_classes=NUM_CLASSES, device="cpu"),
        train,
        combined,
        dataset_val_loaders={"b": val_b, "a": val_a},
        logger=legacy_logger,
    )

    logger = _RecordingLogger()
    _fit_reporter(
        monkeypatch,
        iters=iters,
        epochs=epochs,
        logger=logger,
        scheduler=True,
        train=train,
        val=[combined, val_b, val_a],
        names=["b", "a"],  # unsorted: the reporter logs per-dataset metrics by name, as legacy
    )

    def pairs(calls):
        return {(key, step) for step, metrics in calls for key in metrics}

    assert pairs(logger.calls) == pairs(legacy_logger.calls)
    # Same log calls, in the same order, each with the same keys in the same order.
    assert [(s, list(m)) for s, m in logger.calls] == [(s, list(m)) for s, m in legacy_logger.calls]
    assert ("train/lr", 1) in pairs(logger.calls)
    assert ("validation/a/miou", 0) in pairs(logger.calls)
    assert ("train/total_training_sec", epochs - 1) in pairs(logger.calls)
    assert ("train/total_training_sec", 0) not in pairs(logger.calls)

    compared = 0
    for (_, ours), (_, theirs) in zip(logger.calls, legacy_logger.calls, strict=True):
        for key, value in ours.items():
            if key in _TIMING_KEYS:
                continue
            assert np.asarray(value) == pytest.approx(
                np.asarray(theirs[key]), rel=1e-5, nan_ok=True
            ), key
            compared += 1
    assert compared > 20


def test_reporter_skips_lr_without_scheduler(monkeypatch):
    logger = _RecordingLogger()
    _fit_reporter(
        monkeypatch,
        iters=2,
        epochs=1,
        logger=logger,
        scheduler=False,
        train=_batches(2, seed=1),
        val=_batches(1, seed=2),
    )
    keys = {key for _, metrics in logger.calls for key in metrics}
    assert "train/loss" in keys
    assert "train/lr" not in keys


def test_reporter_results_shape(monkeypatch):
    _, reporter = _fit_reporter(
        monkeypatch,
        iters=2,
        epochs=2,
        logger=None,
        scheduler=True,
        train=_batches(2, seed=1),
        val=_batches(1, seed=2),
    )
    assert sorted(reporter.results) == [0, 1]
    assert set(reporter.results[0]) == {"train_metrics", "validation_metrics", "loss"}
    assert isinstance(reporter.results[0]["loss"]["train/loss"], float)
    assert "miou" in reporter.results[0]["validation_metrics"]
    assert "loss/classification" in reporter.results[0]["train_metrics"]
    assert "train/total_training_sec" in reporter.results[1]["loss"]


def test_timing_fills_last_epoch(monkeypatch):
    timing, _ = _fit_reporter(
        monkeypatch,
        iters=2,
        epochs=1,
        logger=None,
        scheduler=False,
        train=_batches(2, seed=1),
        val=_batches(1, seed=2),
    )
    expected = {
        "train/data_loading_sec",
        "train/forward_sec",
        "train/backward_sec",
        "train/time_taken",
        "train/samples_per_sec",
        "train/data_loading_pct",
        "validation/time_taken",
    }
    if torch.cuda.is_available():
        expected.add("train/gpu_peak_memory_mb")
    last = timing.last_epoch
    assert set(last) == expected
    assert all(value >= 0 for value in last.values())
    # The epoch's wall time covers its training batches and its validation.
    parts = last["train/data_loading_sec"] + last["train/forward_sec"] + last["train/backward_sec"]
    assert last["train/time_taken"] >= parts + last["validation/time_taken"]
    assert last["train/samples_per_sec"] == pytest.approx(2 * BATCH_SIZE / last["train/time_taken"])


def test_forward_sec_leaves_out_metric_bookkeeping(monkeypatch):
    """Legacy ``train/forward_sec`` covers forward and loss only; the running-loss
    ``.item()`` and ``accumulate_metrics`` fall in no bucket. ``training_step`` runs them
    before backward, inside ``EpochTiming``'s forward window, so they must be taken out."""
    iters, sleep_sec = 2, 0.25
    accumulate = MetaModel.accumulate_metrics

    def slow_accumulate(self, evaluator, step):
        if self.model.training:  # training batches only; validation isn't timed here
            time.sleep(sleep_sec)
        return accumulate(self, evaluator, step)

    monkeypatch.setattr(MetaModel, "accumulate_metrics", slow_accumulate)
    timing, _ = _fit_reporter(
        monkeypatch,
        iters=iters,
        epochs=1,
        logger=None,
        scheduler=False,
        train=_batches(iters, seed=1),
        val=_batches(1, seed=2),
    )
    last = timing.last_epoch
    # The sleeps happened inside the epoch...
    assert last["train/time_taken"] >= iters * sleep_sec
    # ...but in no timing bucket.
    assert last["train/forward_sec"] < sleep_sec
    loop = last["train/data_loading_sec"] + last["train/forward_sec"] + last["train/backward_sec"]
    assert loop < sleep_sec
