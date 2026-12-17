"""``fit()``: the Lightning entry point. Trainer wiring, results without MLflow, short
per-dataset val loaders, early stopping, and resume through ``trainer.fit(ckpt_path=...)``.

Runs offline on CPU with a tiny stub model monkeypatched into ``mermaidseg.model.models``.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import types
import warnings

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelSummary
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import mermaidseg.model.lightning_module as lightning_module
import mermaidseg.model.models as models_mod
from mermaidseg.io import ConfigDict
from mermaidseg.model.callbacks import EpochReporter, EpochTiming, LoadFailureGuard
from mermaidseg.model.checkpoint_export import CheckpointExport
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.fit import fit, trainer_devices
from mermaidseg.model.meta import MetaModel

NUM_CLASSES = 3
SIZE = 8
BATCH_SIZE = 2
RUN_NAME = "fit-test"
SCHEDULER = {"type": "PolynomialLR", "total_iters": 4, "power": 1, "warmup_iters": 3}

pytestmark = pytest.mark.filterwarnings("ignore:GPU available but not used")


class _EncoderHead(nn.Module):
    """An ``encoder`` that ``freeze_encoder()`` freezes, as the real models do, and a head."""

    def __init__(self, num_classes: int = NUM_CLASSES, in_ch: int = 3):
        super().__init__()
        self.encoder = nn.Conv2d(in_ch, in_ch, kernel_size=1)
        self.head = nn.Conv2d(in_ch, num_classes, kernel_size=1)

    def freeze_encoder(self) -> None:
        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> types.SimpleNamespace:
        return types.SimpleNamespace(logits=self.head(self.encoder(x)))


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


def _meta(
    monkeypatch,
    *,
    iters: int | None,
    epochs: int,
    iters_val: int | None = 1,
    scheduler: dict | None = None,
    device: str = "cpu",
    class_weight: torch.Tensor | None = None,
) -> MetaModel:
    monkeypatch.setattr(models_mod, "EncoderHeadStub", _EncoderHead, raising=False)
    cfg: dict = {
        "training_mode": "standard",
        "epochs": epochs,
        "freeze_encoder": True,
        "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
        "optimizer": {"type": "AdamW", "lr": 1e-2},
    }
    if iters is not None:
        cfg["iterations_per_train_epoch"] = iters
    if iters_val is not None:
        cfg["iterations_per_val_epoch"] = iters_val
    if scheduler is not None:
        cfg["scheduler"] = dict(scheduler)
    if class_weight is not None:
        cfg["loss"]["weight"] = class_weight  # a registered buffer on the loss
    # The same seed for every MetaModel, so the frozen encoder (left out of checkpoints)
    # matches between a run and its resume.
    torch.manual_seed(0)
    return MetaModel(
        run_name=RUN_NAME,
        num_classes=NUM_CLASSES,
        model_kwargs=ConfigDict({"name": "EncoderHeadStub"}),
        device=device,
        training_kwargs=ConfigDict(cfg),
    )


def _evaluator() -> Evaluator:
    return Evaluator(num_classes=NUM_CLASSES, device="cpu")


def _ckpt(tmp_path, epoch: int) -> str:
    return os.path.join(tmp_path, "model_checkpoints", RUN_NAME, f"model_epoch{epoch}.ckpt")


class _RecordingLogger:
    """The parts of ``Logger`` that ``fit`` and its callbacks touch."""

    save_full_state_dict = False

    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        self.calls: list[tuple[int, dict]] = []
        self.saves: list[int] = []

    def log(self, metrics: dict, step: int) -> None:
        self.calls.append((step, dict(metrics)))

    def save_model_checkpoint(self, meta_model, epoch, metrics_dict, is_best=True, **kwargs):
        self.saves.append(epoch)

    def logged(self, key: str) -> dict[int, float]:
        return {step: metrics[key] for step, metrics in self.calls if key in metrics}


class _Probe(L.Callback):
    """Records the Trainer, training batches and the early-stopping state as fit sees it."""

    def __init__(self):
        self.trainer: L.Trainer | None = None
        self.train_batches = 0
        self.wait_count_at_start: int | None = None
        self.optimizer_state_at_start: dict | None = None
        self.wait_counts: list[int] = []
        self.batches_seen_at_end: int | None = None

    def setup(self, trainer, pl_module, stage):
        self.trainer = trainer

    def on_train_end(self, trainer, pl_module):
        self.batches_seen_at_end = pl_module.batches_seen

    def on_train_start(self, trainer, pl_module):
        if trainer.early_stopping_callback is not None:
            self.wait_count_at_start = trainer.early_stopping_callback.wait_count
        # state_dict() holds the live state tensors, which later steps update in place.
        self.optimizer_state_at_start = copy.deepcopy(trainer.optimizers[0].state_dict())

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.train_batches += 1

    def on_validation_end(self, trainer, pl_module):
        # Runs after EarlyStopping's own on_validation_end: it comes earlier in the list.
        if trainer.early_stopping_callback is not None:
            self.wait_counts.append(trainer.early_stopping_callback.wait_count)


def _metric_sequence(monkeypatch, values: list[float]) -> None:
    """Make the monitored metric take ``values``, one per validation, in order.

    Running out raises ``AssertionError``: a ``StopIteration`` would be swallowed by
    Lightning's loops and hide an extra validation.
    """
    it = iter(values)

    def next_value(*args, **kwargs) -> float:
        value = next(it, None)
        assert value is not None, f"more validations than the {len(values)} expected"
        return value

    monkeypatch.setattr(lightning_module, "extract_metric_value", next_value)


# --- wiring --------------------------------------------------------------------------------


def test_fit_builds_trainer_and_callbacks_in_order(monkeypatch, tmp_path):
    iters = 2
    meta = _meta(monkeypatch, iters=iters, epochs=1, iters_val=1)
    probe = _Probe()
    fit(
        meta,
        _evaluator(),
        _batches(3, seed=1),
        _batches(1, seed=2),
        dataset_val_loaders={"a": _batches(1, seed=3)},
        early_stopping=True,
        checkpoint_dir=str(tmp_path),
        callbacks=[probe],
    )

    trainer = probe.trainer
    assert trainer.max_epochs == -1
    assert trainer.max_steps == -1
    assert trainer.check_val_every_n_epoch is None
    assert trainer.val_check_interval == iters
    assert trainer.limit_val_batches == 1
    assert trainer.num_sanity_val_steps == 0
    assert trainer.loggers == []
    assert trainer.precision == "32-true"
    assert trainer.accelerator.__class__.__name__ == "CPUAccelerator"
    assert trainer.num_devices == 1

    assert not [cb for cb in trainer.callbacks if isinstance(cb, ModelSummary)]

    ours = (EpochTiming, EpochReporter, LoadFailureGuard, EarlyStopping, _Probe, CheckpointExport)
    mine = [cb for cb in trainer.callbacks if isinstance(cb, ours)]
    assert len(mine) == len(ours)
    assert all(isinstance(cb, cls) for cb, cls in zip(mine, ours, strict=True))
    reporter = next(cb for cb in trainer.callbacks if isinstance(cb, EpochReporter))
    timing = next(cb for cb in trainer.callbacks if isinstance(cb, EpochTiming))
    assert reporter.timing is timing
    stopper = trainer.early_stopping_callback
    assert stopper.monitor == "validation/miou"
    assert stopper.mode == "max"
    assert stopper.patience == 10
    assert stopper._check_on_train_epoch_end is False
    assert stopper.check_finite is False


def test_fit_validates_whole_loader_when_iterations_per_val_epoch_unset(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=None, epochs=1, iters_val=None)
    probe = _Probe()
    results = fit(
        meta,
        _evaluator(),
        _batches(3, seed=1),
        _batches(2, seed=2),
        checkpoint_dir=str(tmp_path),
        callbacks=[probe],
    )
    # iterations_per_train_epoch unset: one of our epochs is the whole train loader.
    assert probe.trainer.val_check_interval == 3
    assert probe.train_batches == 3
    assert probe.trainer.num_val_batches == [2]
    assert sorted(results) == [0]


def test_fit_pairs_per_dataset_loaders_by_name(monkeypatch, tmp_path):
    """``validation/a/*`` reports ``loader_a`` even when the mapping lists ``b`` first."""
    meta = _meta(monkeypatch, iters=1, epochs=1, iters_val=1)
    loader_a, loader_b = _batches(1, seed=3), _batches(1, seed=4)
    results = fit(
        meta,
        _evaluator(),
        _batches(1, seed=1),
        _batches(1, seed=2),
        dataset_val_loaders={"b": loader_b, "a": loader_a},
        checkpoint_dir=str(tmp_path),
    )
    # One epoch, so the final params are the ones validation saw.
    per_dataset = results[0]["validation_per_dataset"]
    for name, loader in (("a", loader_a), ("b", loader_b)):
        expected_loss, expected_metrics = meta.validation_epoch(loader, _evaluator())
        assert per_dataset[name]["loss"] == pytest.approx(expected_loss), name
        assert per_dataset[name]["metrics"] == pytest.approx(expected_metrics), name
        assert results[0]["loss"][f"validation/{name}/loss"] == pytest.approx(expected_loss)
    assert per_dataset["a"]["loss"] != pytest.approx(per_dataset["b"]["loss"])


@pytest.mark.parametrize("where", ["train", "val", "dataset"])
def test_fit_rejects_a_list_of_batches_as_a_loader(monkeypatch, tmp_path, where):
    """Lightning's CombinedLoader flattens nested lists, so a list of batches would be read
    as many loaders of tensors; fit refuses it up front."""
    meta = _meta(monkeypatch, iters=1, epochs=1)
    loaders = {"train": _batches(1, seed=1), "val": _batches(1, seed=2), "dataset": None}
    batches = list(_batches(1, seed=3))
    if where == "dataset":
        loaders["dataset"] = {"a": batches}
    else:
        loaders[where] = batches
    with pytest.raises(TypeError, match="list of batches"):
        fit(
            meta,
            _evaluator(),
            loaders["train"],
            loaders["val"],
            dataset_val_loaders=loaders["dataset"],
            checkpoint_dir=str(tmp_path),
        )


@pytest.mark.parametrize("field", ["iters", "iters_val"])
def test_fit_rejects_zero_iterations(monkeypatch, tmp_path, field):
    """0 iterations is an error, not "the whole loader"."""
    kwargs = {"iters": 1, "iters_val": 1, field: 0}
    meta = _meta(monkeypatch, epochs=1, **kwargs)
    role = "train" if field == "iters" else "val"
    with pytest.raises(ValueError, match=f"iterations_per_{role}_epoch must be > 0"):
        fit(
            meta,
            _evaluator(),
            _batches(1, seed=1),
            _batches(1, seed=2),
            checkpoint_dir=str(tmp_path),
        )


def test_fit_rejects_an_unknown_metric_of_interest(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="Unsupported metric_of_interest"):
        fit(
            _meta(monkeypatch, iters=1, epochs=1),
            _evaluator(),
            _batches(1, seed=1),
            _batches(1, seed=2),
            metric_of_interest="precision",
            checkpoint_dir=str(tmp_path),
        )


@pytest.mark.parametrize(
    ("metric", "values", "best_epochs"),
    [("miou", [0.7, 0.6, 0.8], [0, 2]), ("loss", [1.0, 0.8, 0.9], [0, 1])],
)
def test_fit_saves_on_improvement_in_the_metric_direction(
    monkeypatch, tmp_path, metric, values, best_epochs
):
    """miou is maximised and loss minimised; with ``log_checkpoint=None`` only a new best
    epoch is saved."""
    _metric_sequence(monkeypatch, values)
    logger = _RecordingLogger(str(tmp_path))
    fit(
        _meta(monkeypatch, iters=1, epochs=len(values)),
        _evaluator(),
        _batches(1, seed=1),
        _batches(1, seed=2),
        logger=logger,
        metric_of_interest=metric,
        log_checkpoint=None,
        checkpoint_dir=str(tmp_path),
    )
    assert logger.saves == best_epochs


@pytest.mark.parametrize("empty", ["val", "dataset"])
def test_fit_rejects_an_empty_validation_loader(monkeypatch, tmp_path, empty):
    """Lightning skips validation without a word when a loader has no batches, so the run
    would train to the end with no metrics, no checkpoint and empty results."""
    meta = _meta(monkeypatch, iters=1, epochs=1, iters_val=None)
    with pytest.raises(ValueError, match="has no batches"):
        fit(
            meta,
            _evaluator(),
            _batches(1, seed=1),
            _batches(0 if empty == "val" else 1, seed=2),
            dataset_val_loaders={"a": _batches(0 if empty == "dataset" else 1, seed=3)},
            checkpoint_dir=str(tmp_path),
        )


class _Unsized:
    """A loader without a length, like a ``DataLoader`` over an ``IterableDataset``."""

    def __init__(self, batches: _Batches):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        raise TypeError("object of type '_Unsized' has no len()")


def test_fit_accepts_a_validation_loader_without_a_length(monkeypatch, tmp_path):
    results = fit(
        _meta(monkeypatch, iters=1, epochs=1, iters_val=1),
        _evaluator(),
        _batches(1, seed=1),
        _Unsized(_batches(1, seed=2)),
        checkpoint_dir=str(tmp_path),
    )
    assert sorted(results) == [0]


def test_fit_runs_on_an_indexed_cpu_device(monkeypatch, tmp_path):
    results = fit(
        _meta(monkeypatch, iters=1, epochs=1, device="cpu:0"),
        _evaluator(),
        _batches(1, seed=1),
        _batches(1, seed=2),
        checkpoint_dir=str(tmp_path),
    )
    assert sorted(results) == [0]


@pytest.mark.parametrize(
    ("device", "expected"),
    [("cpu", 1), ("cpu:0", 1), ("mps:0", 1), ("cuda", 1), ("cuda:0", [0]), ("cuda:1", [1])],
)
def test_trainer_devices_keeps_the_gpu_index(device, expected):
    """``devices=1`` would put the model on cuda:0 while MetaModel sends batches to cuda:1."""
    assert trainer_devices(torch.device(device)) == expected


_SILENCED = ("does not have many workers", "sampler has shuffling enabled")


def test_fit_silences_two_lightning_warnings_only_inside_fit(monkeypatch, tmp_path, recwarn):
    """Workers are the run config's choice and Experiment's combined val loader shuffles
    on purpose, so fit() hides those two PossibleUserWarnings; the filters don't leak."""
    meta = _meta(monkeypatch, iters=1, epochs=1, iters_val=1)

    def loader(n: int, *, seed: int, shuffle: bool) -> DataLoader:
        images, labels = zip(*_batches(n, seed=seed), strict=True)
        dataset = TensorDataset(torch.cat(images), torch.cat(labels))
        return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0)

    filters_before = list(warnings.filters)
    fit(
        meta,
        _evaluator(),
        loader(1, seed=1, shuffle=True),
        loader(1, seed=2, shuffle=True),
        checkpoint_dir=str(tmp_path),
    )
    messages = [str(w.message) for w in recwarn]
    assert not [m for m in messages if any(text in m for text in _SILENCED)], messages
    assert warnings.filters == filters_before


def test_fit_rejects_logger_checkpoint_dir_mismatch(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=1, epochs=1)
    with pytest.raises(ValueError, match="checkpoint_dir"):
        fit(
            meta,
            _evaluator(),
            _batches(1, seed=1),
            _batches(1, seed=2),
            logger=_RecordingLogger(str(tmp_path / "elsewhere")),
            checkpoint_dir=str(tmp_path),
        )


def test_fit_takes_save_full_state_dict_from_logger(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=1, epochs=1)
    logger = _RecordingLogger(str(tmp_path))
    logger.save_full_state_dict = True
    fit(
        meta,
        _evaluator(),
        _batches(1, seed=1),
        _batches(1, seed=2),
        logger=logger,
        checkpoint_dir=str(tmp_path),
    )
    ckpt = torch.load(_ckpt(tmp_path, 0), weights_only=True)
    assert ckpt["excludes_frozen_params"] is False
    assert "model.encoder.weight" in ckpt["state_dict"]


# --- Review Focus 4 and 1 -----------------------------------------------------------------


def test_fit_returns_results_without_mlflow(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=2, epochs=2)
    results = fit(
        meta,
        _evaluator(),
        _batches(2, seed=1),
        _batches(1, seed=2),
        logger=None,
        log_checkpoint=1,
        checkpoint_dir=str(tmp_path),
    )
    assert sorted(results) == [0, 1]
    assert set(results[0]) == {"train_metrics", "validation_metrics", "loss"}
    assert os.path.isfile(_ckpt(tmp_path, 0))
    assert os.path.isfile(_ckpt(tmp_path, 1))


def test_fit_restores_model_device_after_trainer_teardown(monkeypatch, tmp_path):
    # Lightning 2.6.6's Strategy.teardown moves the whole SegmentationModule (model and
    # loss) to the CPU when fit ends. On CPU that move is invisible, so record the order:
    # teardown, then fit's restore of the whole module.
    from lightning.pytorch.strategies.strategy import Strategy

    meta = _meta(monkeypatch, iters=1, epochs=1, class_weight=torch.ones(NUM_CLASSES))
    calls: list = []
    teardown = Strategy.teardown
    module_to = lightning_module.SegmentationModule.to

    def recording_teardown(self):
        teardown(self)
        calls.append("teardown")

    def recording_to(self, *args, **kwargs):
        calls.append(("module.to", *args))
        return module_to(self, *args, **kwargs)

    monkeypatch.setattr(Strategy, "teardown", recording_teardown)
    monkeypatch.setattr(lightning_module.SegmentationModule, "to", recording_to)
    fit(meta, _evaluator(), _batches(1, seed=1), _batches(1, seed=2), checkpoint_dir=str(tmp_path))

    assert calls[-2:] == ["teardown", ("module.to", meta.device)]
    device_type = torch.device(meta.device).type
    tensors = [*meta.model.parameters(), *meta.loss.buffers()]
    assert list(meta.loss.buffers()) and all(t.device.type == device_type for t in tensors)


@pytest.mark.mps
def test_fit_leaves_model_on_mps(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=1, epochs=1, device="mps", class_weight=torch.ones(NUM_CLASSES))
    evaluator = Evaluator(num_classes=NUM_CLASSES, device="mps")
    fit(meta, evaluator, _batches(1, seed=1), _batches(1, seed=2), checkpoint_dir=str(tmp_path))
    assert {p.device.type for p in meta.model.parameters()} == {"mps"}
    # The loss's buffers (here the CE class weight) come back too.
    assert {b.device.type for b in meta.loss.buffers()} == {"mps"}


def test_short_val_loader(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=2, epochs=1, iters_val=3)
    results = fit(
        meta,
        _evaluator(),
        _batches(2, seed=1),
        _batches(3, seed=2),
        dataset_val_loaders={"tiny": _batches(1, seed=3)},
        checkpoint_dir=str(tmp_path),
    )
    tiny = results[0]["validation_per_dataset"]["tiny"]
    assert math.isfinite(tiny["loss"])
    assert math.isfinite(float(tiny["metrics"]["miou"]))
    assert math.isfinite(float(tiny["metrics"]["accuracy"]))
    assert math.isfinite(results[0]["loss"]["validation/tiny/loss"])


# --- early stopping -------------------------------------------------------------------------


_STOP_MESSAGE = "Early stopping triggered"


def _fit_stops(monkeypatch, tmp_path, caplog, values: list[float], *, patience: int):
    """Train with the monitored metric taking ``values`` per epoch; return the epochs that
    ran and the early-stopping log lines."""
    iters, epochs = 1, len(values)
    caplog.set_level(logging.INFO)
    _metric_sequence(monkeypatch, values)
    results = fit(
        _meta(monkeypatch, iters=iters, epochs=epochs),
        _evaluator(),
        _batches(iters, seed=1),
        _batches(1, seed=2),
        early_stopping=True,
        early_stopping_patience=patience,
        checkpoint_dir=str(tmp_path),
    )
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(_STOP_MESSAGE)]
    return sorted(results), lines


def test_early_stopping_stops_on_patience(monkeypatch, tmp_path, caplog):
    ran, lines = _fit_stops(monkeypatch, tmp_path, caplog, [0.5] * 6, patience=2)

    # Epoch 0 sets the best; epochs 1 and 2 don't improve, so training stops after epoch 2.
    assert ran == [0, 1, 2]
    # One INFO line, when the stopper ends the run.
    assert lines == ["Early stopping triggered: no 'miou' improvement for 2 epoch(s)."]


def test_early_stopping_counts_nan_as_no_improvement(monkeypatch, tmp_path, caplog):
    """A NaN monitor value (e.g. ``metric_of_interest="loss"`` on an all-``ignore_index``
    val batch) is one epoch without improvement, not an immediate stop."""
    values = [0.5, float("nan"), 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
    ran, lines = _fit_stops(monkeypatch, tmp_path, caplog, values, patience=2)

    # Epoch 1 (NaN) counts 1, epoch 2 improves and resets, epochs 3 and 4 exhaust patience.
    assert ran == [0, 1, 2, 3, 4]
    assert lines == ["Early stopping triggered: no 'miou' improvement for 2 epoch(s)."]


def test_early_stopping_rejects_non_positive_patience(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=1, epochs=1)
    with pytest.raises(ValueError, match="early_stopping_patience"):
        fit(
            meta,
            _evaluator(),
            _batches(1, seed=1),
            _batches(1, seed=2),
            early_stopping=True,
            early_stopping_patience=0,
            checkpoint_dir=str(tmp_path),
        )


# --- resume (Review Focus 3) ----------------------------------------------------------------

# Falls every epoch, so with miou maximised only epoch 0 is a best and patience counts up.
_RESUME_METRIC = [0.5, 0.4, 0.3, 0.2]


def _resume_fit(
    monkeypatch,
    tmp_path,
    *,
    epochs: int,
    metrics: list[float],
    train_batches: int | None = None,
    **kwargs,
):
    """``iterations_per_train_epoch`` is 2; the train loader has ``train_batches`` batches
    (default 2, so one Lightning epoch is one of ours)."""
    iters = 2
    _metric_sequence(monkeypatch, metrics)
    meta = _meta(monkeypatch, iters=iters, epochs=4, scheduler=SCHEDULER)
    logger = _RecordingLogger(str(tmp_path))
    probe = _Probe()
    results = fit(
        meta,
        _evaluator(),
        _batches(train_batches or iters, seed=1),
        _batches(1, seed=2),
        logger=logger,
        epochs=epochs,
        early_stopping=True,
        early_stopping_patience=3,
        log_checkpoint=1,
        checkpoint_dir=str(tmp_path),
        callbacks=[probe],
        **kwargs,
    )
    return meta, logger, probe, results


def test_resume_continues_epoch_lr_and_patience(monkeypatch, tmp_path):
    full_dir, part_dir = tmp_path / "full", tmp_path / "part"
    full_meta, full_logger, full_probe, full = _resume_fit(
        monkeypatch, full_dir, epochs=4, metrics=_RESUME_METRIC
    )
    assert sorted(full) == [0, 1, 2, 3]

    # Stop after 2 of the 4 epochs, then resume from the epoch-1 checkpoint.
    _, _, _, first = _resume_fit(monkeypatch, part_dir, epochs=2, metrics=_RESUME_METRIC[:2])
    assert sorted(first) == [0, 1]
    saved = torch.load(_ckpt(part_dir, 1), weights_only=True)
    resumed_meta, resumed_logger, resumed_probe, resumed = _resume_fit(
        monkeypatch, part_dir, epochs=4, metrics=_RESUME_METRIC[2:], ckpt_path=_ckpt(part_dir, 1)
    )

    # Our epoch count carries on from the checkpoint.
    assert sorted(resumed) == [2, 3]
    assert [step for step, _ in resumed_logger.calls][0] == 2
    # The LR schedule (optimizer LR, warmup and main scheduler state) carries on unchanged.
    assert resumed_logger.logged("train/lr") == {
        e: lr for e, lr in full_logger.logged("train/lr").items() if e >= 2
    }
    # EarlyStopping's patience count was restored: epoch 1 didn't improve on epoch 0.
    assert resumed_probe.wait_count_at_start == 1
    assert resumed_probe.wait_counts == full_probe.wait_counts[2:]
    # The AdamW state went through the checkpoint into the optimizer.
    restored = resumed_probe.optimizer_state_at_start
    assert restored["param_groups"] == saved["optimizer_states"][0]["param_groups"]
    for idx, state in saved["optimizer_states"][0]["state"].items():
        for key, value in state.items():
            assert torch.equal(restored["state"][idx][key], value), (idx, key)
    # The resumed run ends where the uninterrupted one did.
    for name, value in full_meta.model.state_dict().items():
        assert torch.allclose(resumed_meta.model.state_dict()[name], value), name


# Expected here: Lightning 2.6.6 restarts a loader without state_dict/load_state_dict from
# its first batch, so the resumed data order differs from an uninterrupted run (a plain
# DataLoader is no different). Our epoch count, MLflow steps and LR schedule don't depend
# on it; the params do, so this test doesn't compare them.
@pytest.mark.filterwarnings("ignore:You're resuming from a checkpoint that ended before")
def test_resume_mid_lightning_epoch(monkeypatch, tmp_path):
    """The production case: our epoch (2 batches) is shorter than the train loader (5), so
    the epoch-1 checkpoint (after 4 batches) lands mid-Lightning-epoch."""
    full_dir, part_dir = tmp_path / "full", tmp_path / "part"
    _, full_logger, _, full = _resume_fit(
        monkeypatch, full_dir, epochs=4, metrics=_RESUME_METRIC, train_batches=5
    )
    assert sorted(full) == [0, 1, 2, 3]

    _resume_fit(monkeypatch, part_dir, epochs=2, metrics=_RESUME_METRIC[:2], train_batches=5)
    _, logger, probe, resumed = _resume_fit(
        monkeypatch,
        part_dir,
        epochs=4,
        metrics=_RESUME_METRIC[2:],
        train_batches=5,
        ckpt_path=_ckpt(part_dir, 1),
    )

    assert sorted(resumed) == [2, 3]
    assert sorted({step for step, _ in logger.calls}) == [2, 3]
    assert probe.batches_seen_at_end == 8
    full_lr = full_logger.logged("train/lr")
    assert logger.logged("train/lr") == {epoch: full_lr[epoch] for epoch in (2, 3)}


def test_resume_from_final_epoch_is_a_no_op(monkeypatch, tmp_path):
    _resume_fit(monkeypatch, tmp_path, epochs=4, metrics=_RESUME_METRIC)
    final = _ckpt(tmp_path, 3)
    mtime = os.path.getmtime(final)

    _, logger, probe, results = _resume_fit(
        monkeypatch, tmp_path, epochs=4, metrics=[], ckpt_path=final
    )

    assert results == {}
    assert logger.calls == []
    assert logger.saves == []
    assert probe.train_batches == 0
    assert os.path.getmtime(final) == mtime


def test_ckpt_loads_with_weights_only(monkeypatch, tmp_path):
    """``trainer.fit(ckpt_path=...)`` loads with ``torch.load(weights_only=None)``, which
    torch 2.6+ treats as ``True``; the resume payload must stay within that allowlist."""
    _resume_fit(monkeypatch, tmp_path, epochs=1, metrics=_RESUME_METRIC[:1])
    ckpt = torch.load(_ckpt(tmp_path, 0), weights_only=True)
    assert set(ckpt) >= {"scheduler_state", "warmup_state", "best_monitor", "batches_seen"}
    assert ckpt["scheduler_state"] is not None


def test_early_stopping_state_key_is_fixed(monkeypatch, tmp_path):
    """The early-stopping state is saved under Lightning's stock ``EarlyStopping`` key, not
    one derived from our subclass's name, so renaming the class can't drop it on resume."""
    _resume_fit(monkeypatch, tmp_path, epochs=1, metrics=_RESUME_METRIC[:1])
    ckpt = torch.load(_ckpt(tmp_path, 0), weights_only=True)
    key = "EarlyStopping{'monitor': 'validation/miou', 'mode': 'max'}"
    assert key in ckpt["callbacks"]
    assert ckpt["callbacks"][key]["patience"] == 3
