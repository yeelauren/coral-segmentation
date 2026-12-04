"""Lightning callbacks that carry ``train_model``'s per-epoch checks, timing and MLflow
reporting over to ``SegmentationModule``.

The load-failure helpers, ``_log_metric_dict`` and ``format_metrics`` live here so the
Lightning engine doesn't import ``mermaidseg.model.train``; ``train.py`` re-exports them
until it is removed.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import lightning as L
import numpy as np
import torch
from numpy.typing import NDArray

from mermaidseg.model.lightning_module import DEVICE_SYNC, SegmentationModule

if TYPE_CHECKING:
    from mermaidseg.logger import Logger

log = logging.getLogger(__name__)


def _dataset_load_failures(dataset: object) -> int | None:
    """Cumulative load-failure count for ``dataset``, or ``None`` if untracked.

    Unwraps ``torch.utils.data.ConcatDataset`` (and anything exposing ``.datasets``) by
    summing the tracked children — the real training path wraps per-source
    ``BaseCoralDataset`` instances in a ``ConcatDataset``, which itself has no
    ``num_load_failures``.
    """
    if dataset is None:
        return None
    if hasattr(dataset, "num_load_failures"):
        try:
            return int(dataset.num_load_failures())
        except Exception:
            return None
    children = getattr(dataset, "datasets", None)
    if children:
        counts = [_dataset_load_failures(child) for child in children]
        tracked = [c for c in counts if c is not None]
        return sum(tracked) if tracked else None
    return None


def _loader_load_failure_count(loader: object) -> int | None:
    """Return the cumulative load-failure count of a loader's dataset, or None if
    untracked."""
    return _dataset_load_failures(getattr(loader, "dataset", None))


def _enforce_load_failure_rate(
    loader: object,
    failures_before: int | None,
    max_rate: float | None,
    epoch: int,
    samples_processed: int,
    split: str = "train",
) -> None:
    """Raise if this epoch's load-failure rate exceeds ``max_rate``.

    Rate = ``failures_this_epoch / attempts_this_epoch`` where ``attempts`` is
    ``samples_processed`` (items that collated through successfully this epoch) plus the
    failures this epoch. The denominator is per-epoch attempts, NOT ``len(dataset)``:
    ``iterations_per_*_epoch`` samples only a fraction of a large dataset each epoch, so
    dividing by the full dataset size would make the rate ~100x too small to ever trip.

    A high rate signals a systemic data problem (bad credentials, missing files, truncated
    image lists) rather than a few corrupt samples, so we fail fast instead of silently
    training on a shrunken/biased dataset. No-op when disabled or when failures are untracked.
    """
    if max_rate is None or failures_before is None:
        return
    after = _loader_load_failure_count(loader)
    if after is None:
        return
    epoch_failures = max(after - failures_before, 0)
    attempts = samples_processed + epoch_failures
    if attempts <= 0:
        return
    rate = epoch_failures / attempts
    if rate > max_rate:
        raise RuntimeError(
            f"Epoch {epoch}: {split} load-failure rate {rate:.1%} ({epoch_failures}/{attempts}) "
            f"exceeds max_load_failure_rate={max_rate:.1%}. This usually indicates a systemic "
            f"data problem (credentials, missing files, truncated image lists) rather than a few "
            f"corrupt samples. Inspect the dataset load-failure report; pass "
            f"max_load_failure_rate=None to disable this guard."
        )


def _log_metric_dict(
    logger: Logger | None,
    prefix: str,
    metric_results: dict[str, float | NDArray[np.float64]],
    epoch: int,
) -> None:
    if logger is None or not metric_results:
        return
    logger.log({f"{prefix}/{name}": value for name, value in metric_results.items()}, step=epoch)


def format_metrics(
    metric_results: dict[str, float | NDArray[np.float64]],
    id2label: dict[int, str] | None = None,
) -> str:
    """Readable metrics for the log: scalars on one line, then one line per per-class array.

    Per-class lines list every non-zero class by name (best first); classes not listed are 0.
    Nothing is dropped, so the log still holds every value when MLflow is unreachable.
    """
    scalars, per_class = [], []
    for name, value in metric_results.items():
        array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        if isinstance(array, np.ndarray) and array.ndim == 1:
            nonzero = [i for i in np.argsort(-array, kind="stable") if array[i] != 0]
            names = id2label or {}
            listed = ", ".join(f"{names.get(int(i), i)} {array[i]:.3f}" for i in nonzero)
            per_class.append(
                f"  {name} ({len(nonzero)}/{array.size} non-zero, others 0): {listed or '-'}"
            )
        elif isinstance(array, (int, float, np.number)) or (
            isinstance(array, np.ndarray) and array.ndim == 0
        ):
            scalars.append(f"{name}={float(array):.4f}")
        else:
            scalars.append(f"{name}={array}")
    return "\n".join([" ".join(scalars), *per_class])


class LoadFailureGuard(L.Callback):
    """Fail fast when too many training items fail to load in one of our epochs.

    Applies ``train_model``'s check (``_enforce_load_failure_rate``, same error text) once
    per our epoch, before its validation: the rate is this epoch's new load failures over
    the items that reached the model plus those failures. ``max_rate=None`` disables it,
    and so does a train dataset that doesn't track failures.
    """

    def __init__(self, max_rate: float | None = 0.05) -> None:
        self.max_rate = max_rate
        self._failures_before: int | None = None

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._failures_before = _loader_load_failure_count(trainer.train_dataloader)

    def on_validation_start(self, trainer: L.Trainer, pl_module: SegmentationModule) -> None:
        # Runs before the module's validation hooks, so samples_this_epoch is still this
        # epoch's count (the module resets it when it builds the epoch record).
        loader = trainer.train_dataloader
        _enforce_load_failure_rate(
            loader,
            self._failures_before,
            self.max_rate,
            epoch=pl_module.batches_seen // pl_module.iters_per_train_epoch - 1,
            samples_processed=pl_module.samples_this_epoch,
        )
        self._failures_before = _loader_load_failure_count(loader)


class EpochTiming(L.Callback):
    """Per-epoch timing with ``train_model``'s keys, in ``last_epoch`` after each validation.

    - ``train/data_loading_sec``: the waits between one training batch's end and the next
      one's start, plus the wait for the run's first batch. The gap after a validation isn't
      counted: it also holds the reporting and checkpoint callbacks, which run after this
      one.
    - ``train/forward_sec``: batch start to backward (forward and loss), or to batch end
      for a batch the module skipped before backward, minus the module's
      ``batch_bookkeeping_sec`` (the running-loss ``.item()`` and metric accumulation),
      which legacy ``_run_epoch`` counts in no bucket.
    - ``train/backward_sec``: backward to batch end (backward, clipping, optimizer step).
    - ``train/time_taken``: the epoch's wall time including validation, from the end of the
      previous validation (or the start of training).
    - ``train/samples_per_sec`` and ``train/data_loading_pct``: derived as in ``train_model``.
    - ``validation/time_taken``: the combined validation loader (dataloader 0) only, as in
      ``train_model``, which ran the per-dataset loaders afterwards.
    - ``train/gpu_peak_memory_mb``: when CUDA is available; the peak is then reset.

    Every timestamp syncs CUDA or MPS first, so async kernels are counted where they run.
    ``fit()`` puts this callback first, so later callbacks read a finished ``last_epoch`` in
    their own ``on_validation_end``.
    """

    def __init__(self) -> None:
        self.last_epoch: dict[str, float] = {}
        self._sync: Callable[[], None] | None = None
        self._epoch_start = 0.0
        self._batch_end: float | None = None
        self._batch_start = 0.0
        self._backward_start: float | None = None
        self._val_start = 0.0
        self._val_end: float | None = None
        self._reset_totals()

    def _reset_totals(self) -> None:
        self._data = self._forward = self._backward = 0.0

    def _now(self) -> float:
        if self._sync is not None:
            self._sync()
        return time.perf_counter()

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._sync = DEVICE_SYNC.get(pl_module.device.type)
        now = self._now()
        self._epoch_start = now
        self._batch_end = now
        self._reset_totals()

    def on_train_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int
    ) -> None:
        now = self._now()
        if self._batch_end is not None:
            # Unlike legacy, this window also holds Lightning moving the batch to the
            # device (legacy moves it after its data timer stops), so it runs slightly
            # higher.
            self._data += now - self._batch_end
        self._batch_start = now
        self._backward_start = None

    def on_before_backward(
        self, trainer: L.Trainer, pl_module: SegmentationModule, loss: torch.Tensor
    ) -> None:
        now = self._now()
        self._forward += now - self._batch_start - pl_module.batch_bookkeeping_sec
        self._backward_start = now

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: SegmentationModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        now = self._now()
        if self._backward_start is None:
            # training_step returned None (empty batch or non-finite loss): no backward.
            self._forward += now - self._batch_start - pl_module.batch_bookkeeping_sec
        else:
            self._backward += now - self._backward_start
        self._batch_end = now

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._val_start = self._now()
        self._val_end = None

    def on_validation_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if dataloader_idx > 0 and self._val_end is None:
            self._val_end = self._now()

    def on_validation_end(self, trainer: L.Trainer, pl_module: SegmentationModule) -> None:
        if trainer.sanity_checking:
            return
        now = self._now()
        wall = now - self._epoch_start
        num_samples = pl_module.last_record.num_samples
        val_end = self._val_end if self._val_end is not None else now
        timing = {
            "train/data_loading_sec": self._data,
            "train/forward_sec": self._forward,
            "train/backward_sec": self._backward,
            "validation/time_taken": val_end - self._val_start,
            "train/time_taken": wall,
            "train/samples_per_sec": num_samples / wall,
            "train/data_loading_pct": self._data / wall * 100,
        }
        if torch.cuda.is_available():
            timing["train/gpu_peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6
            torch.cuda.reset_peak_memory_stats()
        self.last_epoch = timing
        self._epoch_start = now
        self._batch_end = None
        self._reset_totals()


class EpochReporter(L.Callback):
    """Log each of our epochs to MLflow exactly as ``train_model`` does.

    In ``on_validation_end``, with ``step=record.epoch`` and in ``train_model``'s order:
    ``train/*``, ``validation/*``, ``validation/{name}/*`` (by name), ``train/lr`` (only
    when the meta-model has a scheduler), then the losses and timing (``train/loss``, the
    ``EpochTiming`` keys, ``validation/loss``, ``validation/{name}/loss`` and, on the last
    configured epoch, ``train/total_training_sec``). ``results`` holds what ``train_model``
    returns, per epoch. ``logger=None`` logs nothing but still fills ``results``.
    """

    def __init__(self, logger: Logger | None, timing: EpochTiming) -> None:
        self.logger = logger
        self.timing = timing
        self.results: dict[int, dict] = {}
        self._training_start = 0.0

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._training_start = time.perf_counter()

    def on_train_batch_start(
        self, trainer: L.Trainer, pl_module: SegmentationModule, batch: Any, batch_idx: int
    ) -> None:
        # batches_seen counts this batch in training_step, so here it is the batches before it.
        if pl_module.batches_seen % pl_module.iters_per_train_epoch == 0:
            log.info("EPOCH: %d", pl_module.batches_seen // pl_module.iters_per_train_epoch)

    def on_validation_end(self, trainer: L.Trainer, pl_module: SegmentationModule) -> None:
        if trainer.sanity_checking:
            return
        record = pl_module.last_record
        epoch = record.epoch
        timing = self.timing.last_epoch
        id2label = getattr(pl_module.meta_model, "id2label", None)

        log.info("LOSS train %s", record.train_loss)
        log.info("TRAIN METRICS: %s", format_metrics(record.train_metrics, id2label))
        _log_metric_dict(self.logger, "train", record.train_metrics, epoch)
        result: dict[str, Any] = {"train_metrics": record.train_metrics}

        log.info("LOSS valid %s", record.val_loss)
        log.info("VALID METRICS: %s", format_metrics(record.val_metrics, id2label))
        _log_metric_dict(self.logger, "validation", record.val_metrics, epoch)
        result["validation_metrics"] = record.val_metrics

        epoch_loss = {
            "train/loss": record.train_loss,
            "train/data_loading_sec": timing["train/data_loading_sec"],
            "train/forward_sec": timing["train/forward_sec"],
            "train/backward_sec": timing["train/backward_sec"],
            "validation/time_taken": timing["validation/time_taken"],
            "validation/loss": record.val_loss,
        }
        if record.per_dataset:
            per_dataset: dict[str, dict] = {}
            for name, (ds_loss, ds_metrics) in sorted(record.per_dataset.items()):
                prefix = f"validation/{name}"
                log.info(
                    "VALID [%s] loss=%s metrics=%s",
                    name,
                    ds_loss,
                    format_metrics(ds_metrics, id2label),
                )
                epoch_loss[f"{prefix}/loss"] = ds_loss
                _log_metric_dict(self.logger, prefix, ds_metrics, epoch)
                per_dataset[name] = {"loss": ds_loss, "metrics": ds_metrics}
            result["validation_per_dataset"] = per_dataset

        if getattr(pl_module.meta_model, "scheduler", None) is not None and self.logger is not None:
            self.logger.log({"train/lr": record.lr}, step=epoch)

        for key in (
            "train/time_taken",
            "train/samples_per_sec",
            "train/data_loading_pct",
            "train/gpu_peak_memory_mb",
        ):
            if key in timing:
                epoch_loss[key] = timing[key]
        if epoch == pl_module.total_epochs - 1:
            epoch_loss["train/total_training_sec"] = time.perf_counter() - self._training_start

        if self.logger is not None:
            self.logger.log(epoch_loss, step=epoch)
        result["loss"] = epoch_loss
        self.results[epoch] = result
