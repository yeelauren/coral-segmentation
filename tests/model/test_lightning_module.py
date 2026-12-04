"""``SegmentationModule``: our-epoch clock, train/eval modes, fp32 losses, skipped batches,
best-epoch detection and per-dataset validation.

Runs offline on CPU with tiny stub models monkeypatched into ``mermaidseg.model.models``,
the same pattern as ``test_trainer_state.py``. Each test builds its ``Trainer`` inline.
"""

from __future__ import annotations

import types

import lightning as L
import pytest
import torch
from lightning.pytorch.loggers import Logger
from torch import nn

import mermaidseg.model.lightning_module as lightning_module
import mermaidseg.model.models as models_mod
from mermaidseg.io import ConfigDict
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.lightning_module import EpochRecord, SegmentationModule
from mermaidseg.model.meta import MetaModel

NUM_CLASSES = 3
SIZE = 8

# Two genus channels (taxonomic: 0 = not given, 1 = inactive, 2 = active) and one binary
# concept channel (0 = invalid, 1 = false, 2 = true).
CONCEPT_VALUE2ID = {"genus": {"a": [1, 0], "b": [0, 1]}, "branching": {"yes": 1}}
SOURCE_TO_CONCEPTS = torch.tensor([[0, 0, 0], [2, 1, 1], [1, 2, 2]], dtype=torch.float32)

# Tests run on CPU by project rule; on Apple silicon or CUDA machines Lightning warns that
# the GPU goes unused.
pytestmark = pytest.mark.filterwarnings("ignore:GPU available but not used")

# Lightning warns once when ``training_step`` returns ``None``. Returning ``None`` is how the
# module skips an empty batch or a non-finite loss (automatic optimization then skips the
# step), so the warning is expected wherever a test feeds an empty batch.
_SKIP_WARNING = "ignore:`training_step` returned `None`:UserWarning"

# Lightning warns about eval-mode modules before on_train_start. The module sets train mode
# in on_fit_start, which runs before that check, so the warning must not fire.
_EVAL_MODE_ERROR = "error:Found .* module\\(s\\) in eval mode at the start of training"


class _ModeRecordingModel(nn.Module):
    """Standard-mode stub: records ``self.training`` and CPU autocast state per forward."""

    def __init__(self, num_classes: int = NUM_CLASSES, in_ch: int = 3):
        super().__init__()
        self.dropout = nn.Dropout(p=0.5)
        self.head = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        self.modes: list[bool] = []
        self.forward_autocast: list[bool] = []

    def forward(self, x: torch.Tensor) -> types.SimpleNamespace:
        self.modes.append(self.training)
        self.forward_autocast.append(torch.is_autocast_enabled("cpu"))
        return types.SimpleNamespace(logits=self.head(self.dropout(x)))


class _FrozenEncoderModel(nn.Module):
    """Stub with an ``encoder`` and a ``freeze_encoder()`` that, like the real models,
    only clears ``requires_grad``. Records ``train``/``eval``/``freeze`` calls in order,
    and each forward's ``(model.training, encoder.training, encoder frozen)``."""

    def __init__(self, num_classes: int = NUM_CLASSES, in_ch: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(in_ch, in_ch, kernel_size=1), nn.Dropout(p=0.5))
        self.head = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        self.events: list[str] = []
        self.modes: list[tuple[bool, bool, bool]] = []

    def train(self, mode: bool = True):
        self.events.append("train" if mode else "eval")
        return super().train(mode)

    def freeze_encoder(self) -> None:
        self.events.append("freeze")
        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> types.SimpleNamespace:
        frozen = not any(p.requires_grad for p in self.encoder.parameters())
        self.modes.append((self.training, self.encoder.training, frozen))
        return types.SimpleNamespace(logits=self.head(self.encoder(x)))


class _ConceptBottleneckStub(nn.Module):
    """Concept-bottleneck stub returning ``logits``, ``concept_logits`` and
    ``concept_outputs``."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        num_concepts: int = 3,
        concept_value2id=None,
        detach_concepts: bool = True,
    ):
        super().__init__()
        self.concept_head = nn.Conv2d(3, num_concepts, kernel_size=1)
        self.class_head = nn.Conv2d(num_concepts, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> types.SimpleNamespace:
        concept_logits = self.concept_head(x)
        concept_outputs = torch.sigmoid(concept_logits)
        return types.SimpleNamespace(
            logits=self.class_head(concept_outputs),
            concept_logits=concept_logits,
            concept_outputs=concept_outputs,
        )


class _Batches:
    """A sized iterable of prebuilt batches.

    Not a ``DataLoader`` (so Lightning doesn't warn about workers) and not a ``list``
    (which Lightning would read as several dataloaders).
    """

    def __init__(self, batches: list):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


class _LossRecorder:
    """Wraps a loss and records autocast state, input dtype and value on every call."""

    def __init__(self, inner):
        self.inner = inner
        self.autocast: list[bool] = []
        self.dtypes: list[torch.dtype] = []
        self.values: list[float] = []

    def __call__(self, outputs, *args):
        self.autocast.append(torch.is_autocast_enabled("cpu"))
        self.dtypes.append(outputs.dtype)
        loss, components = self.inner(outputs, *args)
        self.values.append(loss.item())
        return loss, components


class _Records(L.Callback):
    """Collects each validation's ``EpochRecord`` and the batch count it ran at."""

    def __init__(self):
        self.records: list[EpochRecord] = []
        self.validated_at: list[int] = []

    def on_validation_start(self, trainer, pl_module):
        self.validated_at.append(pl_module.batches_seen)

    def on_validation_end(self, trainer, pl_module):
        self.records.append(pl_module.last_record)


def _make_meta(
    monkeypatch,
    *,
    iters_train: int,
    iters_val: int,
    cbm: bool = False,
    frozen_encoder: bool = False,
) -> MetaModel:
    if cbm:
        monkeypatch.setattr(models_mod, "CBMStub", _ConceptBottleneckStub, raising=False)
        return MetaModel(
            run_name="lightning-module-test",
            num_classes=NUM_CLASSES,
            num_concepts=SOURCE_TO_CONCEPTS.size(1),
            model_kwargs=ConfigDict({"name": "CBMStub"}),
            device="cpu",
            training_kwargs=ConfigDict(
                {
                    "training_mode": "concept-bottleneck",
                    "iterations_per_train_epoch": iters_train,
                    "iterations_per_val_epoch": iters_val,
                    "loss": {"type": "ConceptBottleneckLoss", "ignore_index": 0},
                    "optimizer": {"type": "AdamW", "lr": 1e-2},
                }
            ),
            source_to_concepts_lookup=SOURCE_TO_CONCEPTS,
            concept_value2id=CONCEPT_VALUE2ID,
        )
    monkeypatch.setattr(models_mod, "ModeRecordingModel", _ModeRecordingModel, raising=False)
    monkeypatch.setattr(models_mod, "FrozenEncoderModel", _FrozenEncoderModel, raising=False)
    return MetaModel(
        run_name="lightning-module-test",
        num_classes=NUM_CLASSES,
        model_kwargs=ConfigDict(
            {"name": "FrozenEncoderModel" if frozen_encoder else "ModeRecordingModel"}
        ),
        device="cpu",
        training_kwargs=ConfigDict(
            {
                "training_mode": "standard",
                "iterations_per_train_epoch": iters_train,
                "iterations_per_val_epoch": iters_val,
                "freeze_encoder": frozen_encoder,
                "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
                "optimizer": {"type": "AdamW", "lr": 1e-2},
            }
        ),
    )


def _evaluator(*, concepts: bool = False) -> Evaluator:
    if concepts:
        return Evaluator(
            num_classes=NUM_CLASSES,
            device="cpu",
            calculate_concept_metrics=True,
            concept_value2id=CONCEPT_VALUE2ID,
        )
    return Evaluator(num_classes=NUM_CLASSES, device="cpu")


def _batches(n: int, *, bs: int = 2, labels: tuple[int, ...] = (0, 1, 2), seed: int = 123):
    gen = torch.Generator().manual_seed(seed)
    choices = torch.tensor(labels)
    out = []
    for _ in range(n):
        images = torch.randn(bs, 3, SIZE, SIZE, generator=gen)
        idx = torch.randint(0, len(labels), (bs, SIZE, SIZE), generator=gen)
        out.append((images, choices[idx]))
    return out


def _empty_batch():
    return torch.empty(0, 3, SIZE, SIZE), torch.empty(0, SIZE, SIZE, dtype=torch.long)


def _module(meta, evaluator, *, iters: int, epochs: int, **kwargs) -> SegmentationModule:
    return SegmentationModule(
        meta, evaluator, iters_per_train_epoch=iters, total_epochs=epochs, **kwargs
    )


def _trainer(*, iters: int, iters_val: int, callbacks=(), precision: str = "32-true"):
    return L.Trainer(
        accelerator="cpu",
        devices=1,
        precision=precision,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        max_epochs=-1,
        max_steps=-1,
        check_val_every_n_epoch=None,
        val_check_interval=iters,
        limit_val_batches=iters_val,
        num_sanity_val_steps=0,
        callbacks=list(callbacks),
    )


def test_one_validation_per_our_epoch_and_stop_on_batch_count(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=3, iters_val=1)
    module = _module(meta, _evaluator(), iters=3, epochs=2)
    records = _Records()

    # The train loader has 2 batches, so our 3-batch epochs straddle Lightning epochs.
    _trainer(iters=3, iters_val=1, callbacks=[records]).fit(
        module, train_dataloaders=_Batches(_batches(2)), val_dataloaders=_Batches(_batches(1))
    )

    assert module.batches_seen == 6
    assert records.validated_at == [3, 6]
    assert [r.epoch for r in records.records] == [0, 1]
    assert all(r.num_samples == 3 * 2 for r in records.records)
    assert module.monitor_key == "validation/miou"


def test_train_eval_modes(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=2, iters_val=2)
    module = _module(meta, _evaluator(), iters=2, epochs=2)

    _trainer(iters=2, iters_val=2).fit(
        module, train_dataloaders=_Batches(_batches(2)), val_dataloaders=_Batches(_batches(2))
    )

    assert meta.model.modes == [True, True, False, False, True, True, False, False]


@pytest.mark.filterwarnings(_EVAL_MODE_ERROR)
def test_model_built_in_eval_mode_trains_in_train_mode(monkeypatch):
    """Pretrained encoders come back from ``from_pretrained`` in eval mode; legacy
    ``_run_epoch`` forces train mode, and Lightning doesn't."""
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=2, iters_val=2)
    meta.model.eval()
    module = _module(meta, _evaluator(), iters=2, epochs=2)

    _trainer(iters=2, iters_val=2).fit(
        module, train_dataloaders=_Batches(_batches(2)), val_dataloaders=_Batches(_batches(2))
    )

    assert meta.model.modes == [True, True, False, False, True, True, False, False]


@pytest.mark.filterwarnings(_EVAL_MODE_ERROR)
def test_encoder_freeze_follows_train_mode_and_survives_validation(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=2, iters_val=2, frozen_encoder=True)
    meta.model.eval()
    events_before_fit = len(meta.model.events)
    module = _module(meta, _evaluator(), iters=2, epochs=2)

    _trainer(iters=2, iters_val=2).fit(
        module, train_dataloaders=_Batches(_batches(2)), val_dataloaders=_Batches(_batches(2))
    )

    events = meta.model.events[events_before_fit:]
    # train() first, then the freeze, once per fit, as legacy _run_epoch orders them.
    assert events[:2] == ["train", "freeze"]
    assert events.count("freeze") == 1
    # (model.training, encoder.training, encoder frozen): validation's mode restore brings
    # back train mode, and the freeze holds for the whole run.
    train, val = (True, True, True), (False, False, True)
    assert meta.model.modes == [train, train, val, val, train, train, val, val]


def test_loss_is_fp32_outside_autocast(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=2, iters_val=1)
    recorder = _LossRecorder(meta.loss)
    meta.loss = recorder
    module = _module(meta, _evaluator(), iters=2, epochs=1)

    # The only place CPU bf16 is forced: fit() always uses 32-true on CPU.
    _trainer(iters=2, iters_val=1, precision="bf16-mixed").fit(
        module, train_dataloaders=_Batches(_batches(2)), val_dataloaders=_Batches(_batches(1))
    )

    # The forward ran under the Trainer's autocast; the loss (train and val) did not.
    assert meta.model.forward_autocast == [True, True, True]
    assert recorder.autocast == [False, False, False]
    assert recorder.dtypes == [torch.float32] * 3


@pytest.mark.filterwarnings(_SKIP_WARNING)
def test_empty_batch_counts_but_is_skipped(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=3, iters_val=1)
    recorder = _LossRecorder(meta.loss)
    meta.loss = recorder
    module = _module(meta, _evaluator(), iters=3, epochs=1)
    real = _batches(2)
    train = [real[0], _empty_batch(), real[1]]

    snapshots: dict[str, list[torch.Tensor]] = {}

    class _ParamsAroundEmpty(L.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if batch_idx == 1:
                snapshots["before"] = [p.detach().clone() for p in pl_module.parameters()]

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx == 1:
                snapshots["after"] = [p.detach().clone() for p in pl_module.parameters()]

    records = _Records()
    _trainer(iters=3, iters_val=1, callbacks=[_ParamsAroundEmpty(), records]).fit(
        module, train_dataloaders=_Batches(train), val_dataloaders=_Batches(_batches(1))
    )

    assert module.batches_seen == 3
    assert records.validated_at == [3]
    for before, after in zip(snapshots["before"], snapshots["after"], strict=True):
        assert torch.equal(before, after)
    record = records.records[0]
    train_losses = recorder.values[:2]  # the third call is the validation batch
    assert record.train_loss == pytest.approx(sum(train_losses) / 3)
    assert record.num_samples == 4


def test_is_best_uses_strict_improvement_with_min_delta(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=1, iters_val=1)
    module = _module(meta, _evaluator(), iters=1, epochs=3, min_delta=0.02)
    values = iter([0.5, 0.55, 0.56])
    monkeypatch.setattr(lightning_module, "extract_metric_value", lambda *a, **k: next(values))
    records = _Records()

    trainer = _trainer(iters=1, iters_val=1, callbacks=[records])
    trainer.fit(
        module, train_dataloaders=_Batches(_batches(1)), val_dataloaders=_Batches(_batches(1))
    )

    assert [r.monitor_value for r in records.records] == [0.5, 0.55, 0.56]
    assert [r.is_best for r in records.records] == [True, True, False]
    assert trainer.callback_metrics["validation/miou"].item() == pytest.approx(0.56)


def test_per_dataset_metrics_do_not_mix(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=2, iters_val=2)
    evaluator = _evaluator()
    module = _module(meta, evaluator, iters=2, epochs=1, val_loader_names=["a", "b"])
    loader_a = _batches(2, labels=(0, 1), seed=1)
    loader_b = _batches(2, labels=(0, 2), seed=2)
    combined = [loader_a[0], loader_b[0]]
    records = _Records()

    trainer = _trainer(iters=2, iters_val=2, callbacks=[records])
    trainer.fit(
        module,
        train_dataloaders=_Batches(_batches(2)),
        val_dataloaders=[_Batches(combined), _Batches(loader_a), _Batches(loader_b)],
    )

    record = records.records[0]
    # Logged from the epoch-end hook, so no "/dataloader_idx_N" suffix with several loaders.
    assert set(trainer.callback_metrics) == {"validation/miou"}
    assert set(record.per_dataset) == {"a", "b"}
    # Training stopped at the validation boundary, so the params are those validation saw.
    for name, loader in (("a", loader_a), ("b", loader_b)):
        expected_loss, expected_metrics = meta.validation_epoch(_Batches(loader), _evaluator())
        loss, metrics = record.per_dataset[name]
        assert loss == pytest.approx(expected_loss)
        assert metrics == pytest.approx(expected_metrics)
    expected_loss, expected_metrics = meta.validation_epoch(_Batches(combined), _evaluator())
    assert record.val_loss == pytest.approx(expected_loss)
    assert record.val_metrics == pytest.approx(expected_metrics)
    assert record.per_dataset["a"][1]["miou"] != pytest.approx(record.per_dataset["b"][1]["miou"])


def test_concept_bottleneck_mode_reports_concept_metrics(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=2, iters_val=2, cbm=True)
    module = _module(meta, _evaluator(concepts=True), iters=2, epochs=1)
    val = _batches(2, seed=7)
    records = _Records()

    _trainer(iters=2, iters_val=2, callbacks=[records]).fit(
        module, train_dataloaders=_Batches(_batches(2)), val_dataloaders=_Batches(val)
    )

    # What today's loop reports for the same batches and params.
    _, legacy_metrics = meta.validation_epoch(_Batches(val), _evaluator(concepts=True))
    concept_keys = {"accuracy/genus", "accuracy/multi_hot"}
    assert concept_keys <= set(legacy_metrics)

    record = records.records[0]
    assert set(record.train_metrics) == set(legacy_metrics)
    assert set(record.val_metrics) == set(legacy_metrics)
    assert record.val_metrics == pytest.approx(legacy_metrics)


class _RecordingLightningLogger(Logger):
    """A Lightning logger that records every metric Lightning hands it."""

    def __init__(self):
        super().__init__()
        self.keys: set[str] = set()

    @property
    def name(self) -> str:
        return "recording"

    @property
    def version(self) -> int:
        return 0

    def log_hyperparams(self, params, *args, **kwargs) -> None:
        pass

    def log_metrics(self, metrics, step=None) -> None:
        self.keys.update(metrics)


def test_monitor_value_feeds_callbacks_not_loggers(monkeypatch):
    """``self.log`` of the monitored value is for EarlyStopping only; MLflow logging goes
    through EpochReporter, so a Trainer logger must not see it."""
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters_train=1, iters_val=1)
    module = _module(meta, _evaluator(), iters=1, epochs=2)
    recording = _RecordingLightningLogger()
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        precision="32-true",
        logger=recording,
        log_every_n_steps=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        max_epochs=-1,
        max_steps=-1,
        check_val_every_n_epoch=None,
        val_check_interval=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
    )
    trainer.fit(
        module, train_dataloaders=_Batches(_batches(1)), val_dataloaders=_Batches(_batches(1))
    )
    assert "validation/miou" in trainer.callback_metrics
    assert "validation/miou" not in recording.keys
