"""``CheckpointExport`` and ``SegmentationModule``'s checkpoint hooks: which epochs write a
``.ckpt``, the slim payload, the resume fields and the ``best-model/model.pt`` contract.

Runs offline on CPU with a tiny stub model; each test builds its ``Trainer`` inline.
"""

from __future__ import annotations

import logging
import os
import types

import lightning as L
import mlflow
import pytest
import torch
from torch import nn

import mermaidseg.model.lightning_module as lightning_module
import mermaidseg.model.models as models_mod
from mermaidseg.io import ConfigDict
from mermaidseg.logger import Logger
from mermaidseg.model.checkpoint import load_into
from mermaidseg.model.checkpoint_export import CheckpointExport
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.lightning_module import SegmentationModule
from mermaidseg.model.loss import CrossEntropyLoss
from mermaidseg.model.meta import MetaModel

NUM_CLASSES = 3
SIZE = 8
RUN_NAME = "checkpoint-export-test"
# The stub's frozen encoder, as Lightning state-dict keys and as model keys.
FROZEN_KEYS = {"model.encoder.weight", "model.encoder.bias"}
FROZEN_MODEL_KEYS = {"encoder.weight", "encoder.bias"}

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
                torch.randn(2, 3, SIZE, SIZE, generator=gen),
                torch.randint(0, NUM_CLASSES, (2, SIZE, SIZE), generator=gen),
            )
            for _ in range(n)
        ]
    )


def _meta(monkeypatch, *, iters: int, seed: int = 0, scheduler: dict | None = None) -> MetaModel:
    monkeypatch.setattr(models_mod, "EncoderHeadStub", _EncoderHead, raising=False)
    cfg: dict = {
        "training_mode": "standard",
        "iterations_per_train_epoch": iters,
        "iterations_per_val_epoch": 1,
        "freeze_encoder": True,
        "loss": {"type": "CrossEntropyLoss", "ignore_index": 0},
        "optimizer": {"type": "AdamW", "lr": 1e-2},
    }
    if scheduler is not None:
        cfg["scheduler"] = dict(scheduler)
    torch.manual_seed(seed)
    meta = MetaModel(
        run_name=RUN_NAME,
        num_classes=NUM_CLASSES,
        model_kwargs=ConfigDict({"name": "EncoderHeadStub"}),
        device="cpu",
        training_kwargs=ConfigDict(cfg),
    )
    # A loss with a buffer (``loss.weight``), like TaxonomicalLoss's distance matrices.
    meta.loss = CrossEntropyLoss(ignore_index=0, weight=torch.tensor([1.0, 2.0, 3.0]))
    return meta


def _module(meta: MetaModel, *, iters: int, epochs: int, **kwargs) -> SegmentationModule:
    return SegmentationModule(
        meta,
        Evaluator(num_classes=NUM_CLASSES, device="cpu"),
        iters_per_train_epoch=iters,
        total_epochs=epochs,
        **kwargs,
    )


def _fit(module: SegmentationModule, export: CheckpointExport, tmp_path, *, iters: int) -> None:
    L.Trainer(
        accelerator="cpu",
        devices=1,
        precision="32-true",
        logger=False,
        # Lightning raises if a Checkpoint callback is passed with checkpointing disabled.
        enable_checkpointing=True,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        max_epochs=-1,
        max_steps=-1,
        check_val_every_n_epoch=None,
        val_check_interval=iters,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        callbacks=[export],
    ).fit(module, train_dataloaders=_batches(iters, seed=1), val_dataloaders=_batches(1, seed=2))


def _ckpt_dir(tmp_path) -> str:
    return os.path.join(tmp_path, "model_checkpoints", RUN_NAME)


def _restore(module: SegmentationModule, checkpoint: dict):
    """What ``_CheckpointConnector.restore_model`` does (Lightning 2.6.6): the hook, then
    ``load_state_dict`` with ``strict=module.strict_loading``."""
    module.on_load_checkpoint(checkpoint)
    return module.load_state_dict(checkpoint["state_dict"], strict=module.strict_loading)


class _RecordingLogger:
    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        self.saves: list[dict] = []

    def save_model_checkpoint(self, meta_model, epoch, metrics_dict, is_best=True, **kwargs):
        path = kwargs["full_checkpoint_path"]
        self.saves.append(
            {
                "epoch": epoch,
                "is_best": is_best,
                "path": path,
                "exists": os.path.isfile(path),
                "metrics": metrics_dict,
            }
        )


def test_export_writes_best_and_periodic(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=1)
    module = _module(meta, iters=1, epochs=4)
    # miou is maximised: best at epochs 0 and 3.
    values = iter([0.5, 0.4, 0.3, 0.6])
    monkeypatch.setattr(lightning_module, "extract_metric_value", lambda *a, **k: next(values))
    logger = _RecordingLogger(str(tmp_path))
    export = CheckpointExport(logger, meta, checkpoint_dir=str(tmp_path), log_checkpoint=2)

    _fit(module, export, tmp_path, iters=1)

    assert sorted(os.listdir(_ckpt_dir(tmp_path))) == [
        "model_epoch0.ckpt",
        "model_epoch2.ckpt",
        "model_epoch3.ckpt",
    ]
    assert [s["epoch"] for s in logger.saves] == [0, 2, 3]
    assert [s["is_best"] for s in logger.saves] == [True, False, True]
    assert [s["path"] for s in logger.saves] == [
        f"{tmp_path}/model_checkpoints/{RUN_NAME}/model_epoch{e}.ckpt" for e in (0, 2, 3)
    ]
    # The file is written before the logger uploads it.
    assert all(s["exists"] for s in logger.saves)
    assert all("miou" in s["metrics"] for s in logger.saves)


def test_export_without_logger_writes_local_file(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=1)
    _fit(
        _module(meta, iters=1, epochs=1),
        CheckpointExport(None, meta, checkpoint_dir=str(tmp_path)),
        tmp_path,
        iters=1,
    )
    assert os.listdir(_ckpt_dir(tmp_path)) == ["model_epoch0.ckpt"]


def test_load_into_reads_a_training_ckpt(monkeypatch, tmp_path):
    """``--model-checkpoint`` and the evaluation notebook load weights with ``load_into``;
    it must accept the ``.ckpt`` training writes, not only ``best-model/model.pt``."""
    meta = _meta(monkeypatch, iters=1)
    _fit(
        _module(meta, iters=1, epochs=1),
        CheckpointExport(None, meta, checkpoint_dir=str(tmp_path)),
        tmp_path,
        iters=1,
    )
    path = os.path.join(_ckpt_dir(tmp_path), "model_epoch0.ckpt")
    checkpoint = torch.load(path, weights_only=True)

    fresh = _meta(monkeypatch, iters=1, seed=1).model
    trained = {k: v.cpu() for k, v in meta.model.state_dict().items()}
    head = [k for k in trained if not k.startswith("encoder.")]
    assert any(not torch.equal(fresh.state_dict()[k], trained[k]) for k in head)
    result = load_into(fresh, checkpoint)
    assert result.unexpected_keys == []
    assert all(k.startswith("encoder.") for k in result.missing_keys)  # frozen, left out
    assert all(torch.equal(fresh.state_dict()[k], trained[k]) for k in head)


def test_export_saves_full_state_without_the_default_info_line(monkeypatch, tmp_path, caplog):
    """``trainer.save_checkpoint`` without ``weights_only`` logs an INFO line per save
    (Lightning 2.6.6); passing ``weights_only=False`` keeps the same full state, quietly."""
    caplog.set_level(logging.INFO)
    meta = _meta(monkeypatch, iters=1)
    export = CheckpointExport(None, meta, checkpoint_dir=str(tmp_path), log_checkpoint=1)
    _fit(_module(meta, iters=1, epochs=2), export, tmp_path, iters=1)

    assert not [r for r in caplog.records if "`weights_only` was not set" in r.getMessage()]
    ckpt = torch.load(os.path.join(_ckpt_dir(tmp_path), "model_epoch1.ckpt"), weights_only=True)
    assert {"optimizer_states", "callbacks", "loops"} <= set(ckpt)


def test_ckpt_is_slim_and_loads(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=2)
    module = _module(meta, iters=2, epochs=1)
    _fit(module, CheckpointExport(None, meta, checkpoint_dir=str(tmp_path)), tmp_path, iters=2)

    ckpt = torch.load(os.path.join(_ckpt_dir(tmp_path), "model_epoch0.ckpt"), weights_only=False)
    assert ckpt["excludes_frozen_params"] is True
    assert not FROZEN_KEYS & set(ckpt["state_dict"])
    # The loss's buffers are not frozen params, so they stay.
    assert torch.equal(ckpt["state_dict"]["loss.weight"], torch.tensor([1.0, 2.0, 3.0]))

    fresh = _module(_meta(monkeypatch, iters=2, seed=1), iters=2, epochs=1)
    assert fresh.strict_loading is False
    keys = _restore(fresh, ckpt)

    # Non-strict loading hides nothing but the frozen params.
    assert set(keys.missing_keys) == FROZEN_KEYS
    assert keys.unexpected_keys == []
    for name, value in fresh.state_dict().items():
        if name not in FROZEN_KEYS:
            assert torch.equal(value, module.state_dict()[name]), name


def test_full_state_dict_keeps_frozen_keys_and_loads_strictly(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=1)
    module = _module(meta, iters=1, epochs=1, save_full_state_dict=True)
    _fit(module, CheckpointExport(None, meta, checkpoint_dir=str(tmp_path)), tmp_path, iters=1)

    ckpt = torch.load(os.path.join(_ckpt_dir(tmp_path), "model_epoch0.ckpt"), weights_only=False)
    assert ckpt["excludes_frozen_params"] is False
    assert set(ckpt["state_dict"]) >= FROZEN_KEYS

    fresh = _module(
        _meta(monkeypatch, iters=1, seed=1), iters=1, epochs=1, save_full_state_dict=True
    )
    assert fresh.strict_loading is True
    _restore(fresh, ckpt)
    assert torch.equal(fresh.model.encoder.weight, module.model.encoder.weight)


@pytest.mark.parametrize("change", ["unexpected", "missing"])
def test_load_rejects_mismatch_beyond_frozen_keys(monkeypatch, tmp_path, change):
    meta = _meta(monkeypatch, iters=1)
    _fit(
        _module(meta, iters=1, epochs=1),
        CheckpointExport(None, meta, checkpoint_dir=str(tmp_path)),
        tmp_path,
        iters=1,
    )
    ckpt = torch.load(os.path.join(_ckpt_dir(tmp_path), "model_epoch0.ckpt"), weights_only=False)
    if change == "unexpected":
        ckpt["state_dict"]["model.extra.weight"] = torch.zeros(1)
    else:
        del ckpt["state_dict"]["model.head.weight"]

    fresh = _module(_meta(monkeypatch, iters=1, seed=1), iters=1, epochs=1)
    with pytest.raises(RuntimeError, match="model.extra.weight|model.head.weight"):
        fresh.on_load_checkpoint(ckpt)


def test_load_normalizes_peft_key_nesting(monkeypatch, tmp_path):
    meta = _meta(monkeypatch, iters=1)
    module = _module(meta, iters=1, epochs=1, save_full_state_dict=True)
    _fit(module, CheckpointExport(None, meta, checkpoint_dir=str(tmp_path)), tmp_path, iters=1)
    ckpt = torch.load(os.path.join(_ckpt_dir(tmp_path), "model_epoch0.ckpt"), weights_only=False)
    # The extra nesting normalize_state_dict_keys removes (``encoder.model.`` → ``encoder.``).
    ckpt["state_dict"] = {
        key.replace("model.encoder.", "model.encoder.model.", 1): value
        for key, value in ckpt["state_dict"].items()
    }

    fresh = _module(
        _meta(monkeypatch, iters=1, seed=1), iters=1, epochs=1, save_full_state_dict=True
    )
    _restore(fresh, ckpt)
    assert torch.equal(fresh.model.encoder.weight, module.model.encoder.weight)


def test_resume_state_round_trips(monkeypatch, tmp_path):
    scheduler = {"type": "PolynomialLR", "total_iters": 4, "power": 1, "warmup_iters": 3}
    meta = _meta(monkeypatch, iters=2, scheduler=scheduler)
    module = _module(meta, iters=2, epochs=2)
    export = CheckpointExport(None, meta, checkpoint_dir=str(tmp_path), log_checkpoint=1)
    _fit(module, export, tmp_path, iters=2)

    # The epoch-1 checkpoint is written at the end of the run, so it holds the final state.
    ckpt = torch.load(os.path.join(_ckpt_dir(tmp_path), "model_epoch1.ckpt"), weights_only=False)
    assert ckpt["batches_seen"] == 4
    assert meta._warmup_iters_completed == 3
    assert meta.scheduler.last_epoch > 0

    fresh_meta = _meta(monkeypatch, iters=2, seed=1, scheduler=scheduler)
    fresh = _module(fresh_meta, iters=2, epochs=2)
    assert fresh.batches_seen == 0
    assert fresh_meta._warmup_iters_completed == 0
    _restore(fresh, ckpt)

    assert fresh.batches_seen == module.batches_seen
    assert fresh.best_monitor == module.best_monitor
    assert fresh_meta._warmup_iters_completed == meta._warmup_iters_completed
    assert fresh_meta.warmup_scheduler.state_dict() == meta.warmup_scheduler.state_dict()
    assert fresh_meta.scheduler.state_dict() == meta.scheduler.state_dict()


# The tmp_mlflow_uri fixture uses MLflow's file store, which MLflow 3 deprecates; the
# test_logger*.py files see the same warning.
@pytest.mark.filterwarnings("ignore:The filesystem tracking backend:FutureWarning")
def test_best_model_pt_loads_with_load_into(monkeypatch, tmp_path, tmp_mlflow_uri, make_config):
    meta = _meta(monkeypatch, iters=1)
    lgr = Logger(config=make_config(), meta_model=meta, checkpoint_dir=str(tmp_path))
    export = CheckpointExport(lgr, meta, checkpoint_dir=str(tmp_path))
    _fit(_module(meta, iters=1, epochs=1), export, tmp_path, iters=1)

    client = mlflow.tracking.MlflowClient()
    checkpoints = {a.path for a in client.list_artifacts(lgr.mlflow_run_id, path="checkpoints")}
    assert checkpoints == {"checkpoints/model_epoch0.ckpt"}
    best_pt = client.download_artifacts(lgr.mlflow_run_id, "best-model/model.pt", str(tmp_path))
    best = torch.load(best_pt, weights_only=False)
    assert best["excludes_frozen_params"] is True
    assert "optimizer_state_dict" not in best

    fresh = _meta(monkeypatch, iters=1, seed=1)
    keys = load_into(fresh.model, best)
    assert set(keys.missing_keys) == FROZEN_MODEL_KEYS
    assert keys.unexpected_keys == []
    assert torch.equal(fresh.model.head.weight, meta.model.head.weight)
