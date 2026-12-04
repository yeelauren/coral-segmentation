"""Lightning callbacks that carry ``train_model``'s per-epoch checks over to
``SegmentationModule``."""

from __future__ import annotations

import lightning as L

from mermaidseg.model.lightning_module import SegmentationModule
from mermaidseg.model.train import _enforce_load_failure_rate, _loader_load_failure_count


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
