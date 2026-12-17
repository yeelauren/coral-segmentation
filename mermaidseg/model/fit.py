"""Lightning-based training entry points."""

from __future__ import annotations

import logging
import sys
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping
from lightning.pytorch.utilities.warnings import PossibleUserWarning
from torch.utils.data import DataLoader

from mermaidseg.model.callbacks import EpochReporter, EpochTiming, LoadFailureGuard
from mermaidseg.model.checkpoint_export import CheckpointExport
from mermaidseg.model.lightning_module import SegmentationModule
from mermaidseg.model.meta import MetaModel, _resolve_amp, _resolve_amp_dtype
from mermaidseg.model.metric_policy import canonical_metric_name, metric_direction

if TYPE_CHECKING:
    from mermaidseg.logger import Logger
    from mermaidseg.model.eval import Evaluator

TrainerPrecision = Literal["bf16-mixed", "16-mixed", "32-true"]


def trainer_precision(
    device: torch.device,
    mixed_precision: bool,
    mixed_precision_dtype: str | torch.dtype | None,
) -> TrainerPrecision:
    """Map the device and AMP config to a Lightning ``precision`` string.

    Reuses ``meta._resolve_amp`` so the rules match ``MetaModel``: autocast only on CUDA and
    MPS, MPS always bf16, and CUDA falls back to fp32 when bf16 is unsupported. Also takes
    ``MetaModel``'s already-resolved ``use_amp`` and ``amp_dtype``; resolving them again
    gives the same answer.
    """
    use_amp, dtype = _resolve_amp(
        device.type, bool(mixed_precision), _resolve_amp_dtype(mixed_precision_dtype)
    )
    if not use_amp:
        return "32-true"
    return "bf16-mixed" if dtype == torch.bfloat16 else "16-mixed"


class _LoggingEarlyStopping(EarlyStopping):
    """``EarlyStopping`` that logs one INFO line when it stops training.

    Lightning's own message needs ``verbose=True``, which is left off so only this line
    appears. With ``check_finite=False`` and no thresholds, Lightning 2.6.6 stops only when
    a non-improving validation brings ``wait_count`` up to ``patience``, so a
    ``wait_count`` that just grew to ``patience`` or more is this callback's stop.
    """

    def __init__(self, metric_name: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.metric_name = metric_name

    @property
    def state_key(self) -> str:
        # Lightning derives the key from the class name; pin it to stock EarlyStopping's
        # format so renaming this class can't orphan the saved state on resume.
        return f"EarlyStopping{ ({'monitor': self.monitor, 'mode': self.mode})!r}"

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        wait_before = self.wait_count
        super().on_validation_end(trainer, pl_module)
        if self.wait_count > wait_before and self.wait_count >= self.patience:
            logging.info(
                "Early stopping triggered: no '%s' improvement for %d epoch(s).",
                self.metric_name,
                self.patience,
            )


def trainer_devices(device: torch.device) -> int | list[int]:
    """The Trainer's ``devices`` for ``device``: a CUDA device's index, else one device.

    ``devices=1`` means the first device, so ``cuda:1`` needs ``[1]``; otherwise Lightning
    puts the model on ``cuda:0`` while ``MetaModel`` sends each batch to ``cuda:1``.
    """
    # Only CUDA takes an index list: Lightning 2.6.6's CPUAccelerator rejects one.
    return [device.index] if device.type == "cuda" and device.index is not None else 1


def fit(
    meta_model: MetaModel,
    evaluator: Evaluator,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    dataset_val_loaders: Mapping[str, DataLoader] | None = None,
    logger: Logger | None = None,
    epochs: int | None = None,
    metric_of_interest: str = "miou",
    early_stopping: bool = False,
    early_stopping_patience: int = 10,
    early_stopping_min_delta: float = 0.0,
    max_load_failure_rate: float | None = 0.05,
    log_checkpoint: int | None = None,
    checkpoint_dir: str = ".",
    callbacks: Sequence[Callback] = (),
    ckpt_path: str | None = None,
) -> dict[int, dict]:
    """Train ``meta_model`` under a Lightning ``Trainer``.

    One of our epochs is ``iterations_per_train_epoch`` training batches (the whole train
    loader when unset), followed by a validation. ``val_loader`` is the combined validation
    loader that picks the best epoch; each ``dataset_val_loaders[name]`` is logged as
    ``validation/{name}/*`` and validated after it, in name order. Each validation loader
    runs ``iterations_per_val_epoch`` batches, or all of its batches when that is unset or
    the loader is shorter.

    ``epochs`` (default ``training_kwargs.epochs``) is the run's total, so a resumed run
    still ends there. ``ckpt_path`` resumes from a ``.ckpt`` that ``CheckpointExport``
    wrote: the weights, optimizer, schedulers, early-stopping patience and our epoch count
    all carry on. Resuming from the final epoch's checkpoint trains nothing and returns
    ``{}``.

    Checkpoints go to ``{checkpoint_dir}/model_checkpoints/{run_name}/`` when an epoch is
    a new best or ``epoch % log_checkpoint == 0``; with a ``logger``, they are also uploaded
    to MLflow and ``logger.checkpoint_dir`` must equal ``checkpoint_dir``.

    Returns, per epoch: ``train_metrics``,
    ``validation_metrics``, ``validation_per_dataset`` (with per-dataset loaders) and
    ``loss``, keyed by epoch. ``meta_model.model`` and ``meta_model.loss`` are back on
    ``meta_model.device`` (the Trainer's teardown moves them to the CPU); the optimizer state
    is left on the CPU.

    Raises:
        TypeError: a loader is a list or tuple (of batches).
        ValueError: ``iterations_per_train_epoch`` or ``iterations_per_val_epoch`` is set
            but not positive, a validation loader has no batches, the logger's
            ``checkpoint_dir`` differs from ``checkpoint_dir``, or early stopping has a
            patience below 1.
    """
    # Pair names and loaders here, by name, so a caller can't mislabel per-dataset metrics.
    val_loader_names = sorted(dataset_val_loaders or {})
    val_loaders = [val_loader, *(dataset_val_loaders[name] for name in val_loader_names)]
    for loader in (train_loader, *val_loaders):
        if isinstance(loader, (list, tuple)):
            # Lightning 2.6.6's CombinedLoader flattens nested lists and tuples down to their
            # tensors, so a list of batches would turn into many "loaders".
            raise TypeError(
                "fit() takes loaders, not a list of batches; wrap the batches in a sized "
                "iterable or a DataLoader."
            )
    if logger is not None and logger.checkpoint_dir != checkpoint_dir:
        # The Logger rotates and protects checkpoint files under its own checkpoint_dir.
        raise ValueError(
            f"logger.checkpoint_dir={logger.checkpoint_dir!r} must equal "
            f"checkpoint_dir={checkpoint_dir!r}."
        )
    for name, loader in zip(["combined", *val_loader_names], val_loaders, strict=True):
        # Lightning 2.6.6 skips validation without a message when a loader has no batches;
        # the run would then train to the end with no metrics, checkpoint or early stop.
        try:
            batches = len(loader)
        except TypeError:  # e.g. a DataLoader over an IterableDataset without a length
            continue
        if batches == 0:
            raise ValueError(
                f"The {name} validation loader has no batches (fewer images than the batch "
                "size with drop_last?)."
            )
    if early_stopping and early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience must be > 0 when early_stopping is enabled.")

    epochs = epochs or meta_model.training_kwargs.epochs
    iters = meta_model.iterations_per_train_epoch
    if iters is None:
        iters = len(train_loader)
    iters_val = meta_model.iterations_per_val_epoch
    # As MetaModel._run_epoch: 0 is an error, not "the whole loader".
    for role, value in (("train", iters), ("val", iters_val)):
        if value is not None and value <= 0:
            raise ValueError(f"iterations_per_{role}_epoch must be > 0.")
    save_full_state_dict = bool(logger.save_full_state_dict) if logger is not None else False

    module = SegmentationModule(
        meta_model,
        evaluator,
        iters_per_train_epoch=iters,
        total_epochs=epochs,
        metric_of_interest=metric_of_interest,
        min_delta=early_stopping_min_delta,
        val_loader_names=val_loader_names,
        save_full_state_dict=save_full_state_dict,
    )

    # EpochTiming first, so later callbacks read its finished last_epoch. Lightning moves
    # CheckpointExport (a Checkpoint) after every other callback.
    timing = EpochTiming()
    reporter = EpochReporter(logger, timing)
    trainer_callbacks: list[Callback] = [timing, reporter, LoadFailureGuard(max_load_failure_rate)]
    if early_stopping:
        metric_name = canonical_metric_name(metric_of_interest)
        trainer_callbacks.append(
            _LoggingEarlyStopping(
                metric_name,
                monitor=module.monitor_key,
                mode=metric_direction(metric_name),
                patience=early_stopping_patience,
                min_delta=early_stopping_min_delta,
                # A NaN counts as an epoch without improvement; the default
                # check_finite=True would stop on it at once.
                check_finite=False,
                check_on_train_epoch_end=False,
            )
        )
    trainer_callbacks.extend(callbacks)
    trainer_callbacks.append(
        CheckpointExport(
            logger, meta_model, checkpoint_dir=checkpoint_dir, log_checkpoint=log_checkpoint
        )
    )

    device = torch.device(meta_model.device)
    trainer = L.Trainer(
        accelerator=device.type,
        devices=trainer_devices(device),
        # MetaModel popped mixed_precision{,_dtype} from training_kwargs; use what it resolved.
        precision=trainer_precision(device, meta_model.use_amp, meta_model.amp_dtype),
        logger=False,
        # Lightning 2.6.6 raises on a Checkpoint callback unless checkpointing is enabled.
        enable_checkpointing=True,
        enable_progress_bar=sys.stderr.isatty(),
        enable_model_summary=False,
        default_root_dir=checkpoint_dir,
        # The defaults would stop at 1000 epochs; the module stops on our batch count.
        max_epochs=-1,
        max_steps=-1,
        check_val_every_n_epoch=None,
        val_check_interval=iters,
        # 1.0 runs every loader to its end when the setting is unset.
        limit_val_batches=1.0 if iters_val is None else iters_val,
        num_sanity_val_steps=0,
        callbacks=trainer_callbacks,
    )
    with warnings.catch_warnings():
        # Two Lightning 2.6.6 PossibleUserWarnings that don't apply: the run config picks
        # num_workers (the local runner uses 0 on purpose), and Experiment's combined val
        # loader shuffles so iterations_per_val_epoch samples differ per epoch, on purpose.
        warnings.filterwarnings(
            "ignore",
            message=r"The '\w+' does not have many workers which may be a bottleneck",
            category=PossibleUserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r"Your `val_dataloader`'s sampler has shuffling enabled",
            category=PossibleUserWarning,
        )
        trainer.fit(
            module, train_dataloaders=train_loader, val_dataloaders=val_loaders, ckpt_path=ckpt_path
        )
    # Lightning 2.6.6's Strategy.teardown moves the whole module (meta_model's model and loss)
    # to the CPU when fit ends; callers evaluate or save meta_model afterwards on its device.
    module.to(meta_model.device)
    return reporter.results
