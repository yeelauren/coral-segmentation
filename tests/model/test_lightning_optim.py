"""``SegmentationModule``'s optimizer, LR schedules, clipping and skipped steps, checked
against the legacy ``train_model`` engine.

Runs offline on CPU with tiny stub models monkeypatched into ``mermaidseg.model.models``,
the same pattern as ``test_lightning_module.py``. Each test builds its ``Trainer`` inline.
"""

from __future__ import annotations

import types

import lightning as L
import pytest
import torch
from lightning.pytorch.plugins.precision import MixedPrecision
from torch import nn

import mermaidseg.model.models as models_mod
from mermaidseg.io import ConfigDict
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.lightning_module import EpochRecord, SegmentationModule
from mermaidseg.model.meta import MetaModel
from mermaidseg.model.train import train_model

NUM_CLASSES = 3
SIZE = 8

# Tests run on CPU by project rule; on Apple silicon or CUDA machines Lightning warns that
# the GPU goes unused.
pytestmark = pytest.mark.filterwarnings("ignore:GPU available but not used")

# Returning ``None`` from ``training_step`` is how the module skips a non-finite loss.
_SKIP_WARNING = "ignore:`training_step` returned `None`:UserWarning"


class _Head(nn.Module):
    """Deterministic standard-mode stub (no dropout), so both engines train identically."""

    def __init__(self, num_classes: int = NUM_CLASSES, in_ch: int = 3):
        super().__init__()
        self.head = nn.Conv2d(in_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> types.SimpleNamespace:
        return types.SimpleNamespace(logits=self.head(x))


class _LoraHead(nn.Module):
    """Stub with ``use_lora`` and ``lora_`` params, like the LoRA DINOv3 models."""

    use_lora = True

    def __init__(self, num_classes: int = NUM_CLASSES, in_ch: int = 3):
        super().__init__()
        self.lora_A = nn.Conv2d(in_ch, in_ch, kernel_size=1, bias=False)
        self.head = nn.Conv2d(in_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> types.SimpleNamespace:
        return types.SimpleNamespace(logits=self.head(self.lora_A(x)))


class _Batches:
    """A sized iterable of prebuilt batches (not a ``DataLoader``, not a ``list``)."""

    def __init__(self, batches: list):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


class _Records(L.Callback):
    def __init__(self):
        self.records: list[EpochRecord] = []

    def on_validation_end(self, trainer, pl_module):
        self.records.append(pl_module.last_record)


class _LegacyLogger:
    """The parts of ``Logger`` that ``train_model`` touches; keeps the logged ``train/lr``."""

    log_epochs = 1
    log_checkpoint = None

    def __init__(self):
        self.lr: list[float] = []

    def log(self, metrics: dict, step: int) -> None:
        if "train/lr" in metrics:
            self.lr.append(metrics["train/lr"])

    def save_model_checkpoint(self, *args, **kwargs) -> None:
        pass


def _make_meta(
    monkeypatch,
    *,
    iters: int,
    epochs: int = 1,
    scheduler: dict | None = None,
    max_grad_norm: float | None = 1.0,
    lora: bool = False,
) -> MetaModel:
    monkeypatch.setattr(models_mod, "HeadStub", _Head, raising=False)
    monkeypatch.setattr(models_mod, "LoraHeadStub", _LoraHead, raising=False)
    optimizer = {"type": "AdamW", "lr": 1e-2}
    if lora:
        optimizer["lora_lr"] = 1e-3
    cfg: dict = {
        "training_mode": "standard",
        "epochs": epochs,
        "iterations_per_train_epoch": iters,
        "iterations_per_val_epoch": 1,
        "max_grad_norm": max_grad_norm,
        "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
        "optimizer": optimizer,
    }
    if scheduler is not None:
        cfg["scheduler"] = scheduler
    return MetaModel(
        run_name="lightning-optim-test",
        num_classes=NUM_CLASSES,
        model_kwargs=ConfigDict({"name": "LoraHeadStub" if lora else "HeadStub"}),
        device="cpu",
        training_kwargs=ConfigDict(cfg),
    )


def _batches(n: int, *, bs: int = 2, seed: int = 123):
    gen = torch.Generator().manual_seed(seed)
    return [
        (
            torch.randn(bs, 3, SIZE, SIZE, generator=gen),
            torch.randint(0, NUM_CLASSES, (bs, SIZE, SIZE), generator=gen),
        )
        for _ in range(n)
    ]


def _trainer(*, iters: int, callbacks=(), precision: str = "32-true", plugins=()):
    kwargs = {"plugins": list(plugins)} if plugins else {"precision": precision}
    return L.Trainer(
        accelerator="cpu",
        devices=1,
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
        **kwargs,
    )


def _record_step_lrs(optimizer: torch.optim.Optimizer) -> list[float]:
    """Record ``param_groups[0]["lr"]`` each time ``optimizer.step`` runs: the LR each
    applied step used, warmup and main-scheduler steps included."""
    lrs: list[float] = []
    optimizer.register_step_pre_hook(
        lambda opt, args, kwargs: lrs.append(opt.param_groups[0]["lr"])
    )
    return lrs


def _run_both(monkeypatch, scheduler: dict, *, iters: int, epochs: int, max_grad_norm=1.0):
    """Train the same stub, seed and batches with ``train_model`` and with Lightning."""
    train, val = _batches(iters, seed=1), _batches(1, seed=2)

    torch.manual_seed(0)
    legacy = _make_meta(
        monkeypatch,
        iters=iters,
        epochs=epochs,
        scheduler=dict(scheduler),
        max_grad_norm=max_grad_norm,
    )
    legacy_lrs = _record_step_lrs(legacy.optimizer)
    legacy_logger = _LegacyLogger()
    train_model(
        legacy,
        Evaluator(num_classes=NUM_CLASSES, device="cpu"),
        _Batches(train),
        _Batches(val),
        logger=legacy_logger,
    )

    torch.manual_seed(0)
    meta = _make_meta(
        monkeypatch,
        iters=iters,
        epochs=epochs,
        scheduler=dict(scheduler),
        max_grad_norm=max_grad_norm,
    )
    lrs = _record_step_lrs(meta.optimizer)
    module = SegmentationModule(
        meta,
        Evaluator(num_classes=NUM_CLASSES, device="cpu"),
        iters_per_train_epoch=iters,
        total_epochs=epochs,
    )
    records = _Records()
    _trainer(iters=iters, callbacks=[records]).fit(
        module, train_dataloaders=_Batches(train), val_dataloaders=_Batches(val)
    )
    return legacy, legacy_lrs, legacy_logger, meta, lrs, records


@pytest.mark.parametrize("max_grad_norm", [0.05, None])
def test_lr_sequence_matches_legacy_polynomial(monkeypatch, max_grad_norm):
    scheduler = {"type": "PolynomialLR", "total_iters": 4, "power": 1, "warmup_iters": 3}
    legacy, legacy_lrs, legacy_logger, meta, lrs, records = _run_both(
        monkeypatch, scheduler, iters=2, epochs=4, max_grad_norm=max_grad_norm
    )

    assert len(lrs) == 2 * 4
    assert lrs == pytest.approx(legacy_lrs)
    # Warmup rises over the first 3 steps; PolynomialLR then decays at our-epoch ends.
    assert lrs[0] < lrs[1] < lrs[2]
    assert len(set(lrs[3:])) > 1
    # EpochRecord.lr is read after the epoch's scheduler step, as legacy logs train/lr.
    assert [r.lr for r in records.records] == pytest.approx(legacy_logger.lr)
    assert meta.optimizer.param_groups[0]["lr"] == pytest.approx(
        legacy.optimizer.param_groups[0]["lr"]
    )
    # Same clipping (or none) and optimizer: same params.
    for ours, theirs in zip(meta.model.parameters(), legacy.model.parameters(), strict=True):
        assert torch.allclose(ours, theirs, atol=1e-6)


def test_lr_sequence_matches_legacy_plateau(monkeypatch):
    # mode="min" on miou reduces whenever miou does not fall, so the LR moves at our-epoch
    # ends; stepping with the val loss instead of the monitored miou would not.
    scheduler = {
        "type": "ReduceLROnPlateau",
        "mode": "min",
        "factor": 0.5,
        "patience": 0,
        "warmup_iters": 3,
    }
    legacy, legacy_lrs, legacy_logger, meta, lrs, records = _run_both(
        monkeypatch, scheduler, iters=2, epochs=4
    )

    assert len(lrs) == 2 * 4
    assert lrs == pytest.approx(legacy_lrs)
    assert [r.lr for r in records.records] == pytest.approx(legacy_logger.lr)
    assert min(r.lr for r in records.records) < max(r.lr for r in records.records)
    assert meta.optimizer.param_groups[0]["lr"] == pytest.approx(
        legacy.optimizer.param_groups[0]["lr"]
    )


def _optimizer_state(optimizer: torch.optim.Optimizer) -> list[dict[str, torch.Tensor]]:
    return [
        {k: v.detach().clone() for k, v in optimizer.state[p].items() if torch.is_tensor(v)}
        for group in optimizer.param_groups
        for p in group["params"]
    ]


class _Snapshots(L.Callback):
    """Params, optimizer state and warmup counter at the start of each batch."""

    def __init__(self):
        self.at: dict[int, dict] = {}

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        meta = pl_module.meta_model
        self.at[batch_idx] = {
            "params": [p.detach().clone() for p in meta.model.parameters()],
            "state": _optimizer_state(meta.optimizer),
            "warmup": meta._warmup_iters_completed,
        }


def _assert_batch_left_state_untouched(snapshots: _Snapshots, batch_idx: int) -> None:
    before, after = snapshots.at[batch_idx], snapshots.at[batch_idx + 1]
    for p_before, p_after in zip(before["params"], after["params"], strict=True):
        assert torch.equal(p_before, p_after)
    assert before["state"] and all(before["state"])  # batch 0 created AdamW state
    for s_before, s_after in zip(before["state"], after["state"], strict=True):
        assert s_before.keys() == s_after.keys()
        for key in s_before:
            assert torch.equal(s_before[key], s_after[key]), key
    assert after["warmup"] == before["warmup"]
    # Batch 0 was applied and advanced warmup; the skipped batch did not.
    assert snapshots.at[0]["warmup"] + 1 == before["warmup"]


_WARMUP = {"type": "PolynomialLR", "total_iters": 100, "power": 1, "warmup_iters": 10}

# 16-mixed isn't offered on CPU through ``precision=`` (Lightning falls back to bf16), so the
# GradScaler path is set up with the plugin directly. A small initial scale keeps fp16
# backward from overflowing on batches that should apply.
_PRECISIONS = [
    pytest.param("32-true", 1.0, id="32-true"),
    pytest.param("bf16-mixed", 1.0, id="bf16-mixed"),
    pytest.param("16-mixed", 1.0, id="16-mixed"),
    pytest.param("16-mixed", None, id="16-mixed-no-clipping"),
]


def _precision_kwargs(precision: str) -> dict:
    if precision == "16-mixed":
        scaler = torch.amp.GradScaler("cpu", init_scale=2.0**4)
        return {"plugins": [MixedPrecision("16-mixed", "cpu", scaler=scaler)]}
    return {"precision": precision}


@pytest.mark.parametrize(("precision", "max_grad_norm"), _PRECISIONS)
def test_non_finite_grad_norm_leaves_state_untouched(monkeypatch, precision, max_grad_norm):
    torch.manual_seed(0)
    meta = _make_meta(
        monkeypatch, iters=3, epochs=1, scheduler=dict(_WARMUP), max_grad_norm=max_grad_norm
    )
    poison = {"on": False}
    meta.model.head.weight.register_hook(lambda grad: grad * float("nan") if poison["on"] else grad)

    class _PoisonBatch1(L.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            poison["on"] = batch_idx == 1

    snapshots = _Snapshots()
    module = SegmentationModule(
        meta,
        Evaluator(num_classes=NUM_CLASSES, device="cpu"),
        iters_per_train_epoch=3,
        total_epochs=1,
    )
    _trainer(iters=3, callbacks=[_PoisonBatch1(), snapshots], **_precision_kwargs(precision)).fit(
        module, train_dataloaders=_Batches(_batches(3)), val_dataloaders=_Batches(_batches(1))
    )

    _assert_batch_left_state_untouched(snapshots, batch_idx=1)
    # Batch 2 applied again.
    assert meta._warmup_iters_completed == snapshots.at[1]["warmup"] + 1


@pytest.mark.filterwarnings(_SKIP_WARNING)
def test_non_finite_loss_skips_step(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters=3, epochs=1, scheduler=dict(_WARMUP))
    inner = meta.loss
    poison = {"on": False}

    def _loss(outputs, *args):
        loss, components = inner(outputs, *args)
        return (loss * float("nan"), components) if poison["on"] else (loss, components)

    meta.loss = _loss

    class _PoisonBatch1(L.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            poison["on"] = batch_idx == 1

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            poison["on"] = False

    snapshots = _Snapshots()
    module = SegmentationModule(
        meta,
        Evaluator(num_classes=NUM_CLASSES, device="cpu"),
        iters_per_train_epoch=3,
        total_epochs=1,
    )
    _trainer(iters=3, callbacks=[_PoisonBatch1(), snapshots]).fit(
        module, train_dataloaders=_Batches(_batches(3)), val_dataloaders=_Batches(_batches(1))
    )

    _assert_batch_left_state_untouched(snapshots, batch_idx=1)
    assert meta._warmup_iters_completed == snapshots.at[1]["warmup"] + 1


def test_lora_lr_param_groups_survive(monkeypatch):
    torch.manual_seed(0)
    meta = _make_meta(monkeypatch, iters=2, epochs=1, lora=True)
    module = SegmentationModule(
        meta,
        Evaluator(num_classes=NUM_CLASSES, device="cpu"),
        iters_per_train_epoch=2,
        total_epochs=1,
    )
    trainer = _trainer(iters=2)
    trainer.fit(
        module, train_dataloaders=_Batches(_batches(2)), val_dataloaders=_Batches(_batches(1))
    )

    assert trainer.optimizers == [meta.optimizer]
    groups = meta.optimizer.param_groups
    assert [g["lr"] for g in groups] == [1e-2, 1e-3]
    assert [set(map(id, g["params"])) for g in groups] == [
        set(map(id, meta.model.head.parameters())),
        set(map(id, meta.model.lora_A.parameters())),
    ]
