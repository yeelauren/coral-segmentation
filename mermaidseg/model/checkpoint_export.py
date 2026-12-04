"""``CheckpointExport``: writes our best and periodic Lightning checkpoints and hands them
to ``Logger.save_model_checkpoint``."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import lightning as L
from lightning.pytorch.callbacks import Checkpoint

from mermaidseg.model.lightning_module import SegmentationModule

if TYPE_CHECKING:
    from mermaidseg.logger import Logger
    from mermaidseg.model.meta import MetaModel

log = logging.getLogger(__name__)


class CheckpointExport(Checkpoint):
    """After each validation, write ``model_epoch{epoch}.ckpt`` when the epoch is a new best
    or ``epoch % log_checkpoint == 0``, then pass it to the logger.

    The file goes to ``{checkpoint_dir}/model_checkpoints/{run_name}/`` through
    ``trainer.save_checkpoint``, so it holds Lightning's full resume state plus what
    ``SegmentationModule.on_save_checkpoint`` adds. ``is_best`` comes from the module's
    epoch record; this callback doesn't re-decide it. With a logger,
    ``Logger.save_model_checkpoint`` uploads the file to MLflow ``checkpoints/``, rotates
    local files and writes the ``best-model/`` snapshot. Without one, the local file is
    still written. ``log_checkpoint=None`` saves best epochs only.

    Lightning runs ``Checkpoint`` callbacks after all others, so the reporting callbacks
    have logged the epoch by the time this runs. The ``Trainer`` must have
    ``enable_checkpointing=True``: Lightning 2.6.6 raises on a ``Checkpoint`` callback
    otherwise, and adds no default ``ModelCheckpoint`` when one is present.
    """

    def __init__(
        self,
        logger: Logger | None,
        meta_model: MetaModel,
        checkpoint_dir: str = ".",
        log_checkpoint: int | None = None,
    ) -> None:
        if log_checkpoint is not None and log_checkpoint <= 0:
            raise ValueError("log_checkpoint must be > 0 or None.")
        self.logger = logger
        self.meta_model = meta_model
        self.checkpoint_dir = checkpoint_dir
        self.log_checkpoint = log_checkpoint
        logger_dir = getattr(logger, "checkpoint_dir", None)
        if logger is not None and logger_dir != checkpoint_dir:
            # Logger rotates and protects files under its own checkpoint_dir.
            log.warning(
                "CheckpointExport writes to checkpoint_dir=%r but the Logger rotates "
                "checkpoint_dir=%r; local rotation won't see these files.",
                checkpoint_dir,
                logger_dir,
            )

    def checkpoint_path(self, epoch: int) -> str:
        # The same path format as Logger.save_model_checkpoint, plus the extension, so the
        # Logger's rotation and best-file protection match these files.
        return (
            f"{self.checkpoint_dir}/model_checkpoints/{self.meta_model.run_name}"
            f"/model_epoch{epoch}.ckpt"
        )

    def on_validation_end(self, trainer: L.Trainer, pl_module: SegmentationModule) -> None:
        if trainer.sanity_checking:
            return
        record = pl_module.last_record
        periodic = self.log_checkpoint is not None and record.epoch % self.log_checkpoint == 0
        if not (record.is_best or periodic):
            return

        path = self.checkpoint_path(record.epoch)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            log.warning("Checkpoint file already exists and will be overwritten: %s", path)
        # The full resume state; passing weights_only=False (the default for None) skips
        # Lightning 2.6.6's INFO line about the unset argument on every save.
        trainer.save_checkpoint(path, weights_only=False)
        log.info("Checkpoint saved locally: %s", path)

        if self.logger is not None:
            self.logger.save_model_checkpoint(
                self.meta_model,
                record.epoch,
                record.val_metrics,
                is_best=record.is_best,
                full_checkpoint_path=path,
            )
