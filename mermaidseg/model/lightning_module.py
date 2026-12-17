"""Lightning port of ``train_model``'s per-epoch loop: steps, metrics and the epoch record.

"Our epoch" is ``iters_per_train_epoch`` training batches, counting skipped and empty ones,
as ``MetaModel._run_epoch`` counts them. The Trainer validates every
``iters_per_train_epoch`` batches (``val_check_interval`` with
``check_val_every_n_epoch=None``), so each validation closes one of our epochs. Nothing
here keys off Lightning's ``global_step`` or ``current_epoch``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import lightning as L
import torch

from mermaidseg.model.checkpoint import frozen_param_names, normalize_state_dict_keys
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.meta import MetaModel, StepOutputs
from mermaidseg.model.metric_policy import (
    canonical_metric_name,
    extract_metric_value,
    metric_direction,
)

logger = logging.getLogger(__name__)

# Waits for queued kernels, so a timestamp counts async CUDA/MPS work where it runs.
DEVICE_SYNC: dict[str, Callable[[], None]] = {
    "cuda": torch.cuda.synchronize,
    "mps": torch.mps.synchronize,
}


@dataclass
class EpochRecord:
    """Everything one of our epochs produced, built at the end of its validation.

    ``train_metrics``, ``val_metrics`` and each ``per_dataset`` metrics dict hold the
    evaluator's metrics plus the averaged loss components as ``loss/{name}``, the same
    dicts ``train_model`` logs under ``train/``, ``validation/`` and
    ``validation/{name}/``.
    """

    epoch: int
    train_loss: float
    train_loss_components: dict[str, float]
    train_metrics: dict
    num_samples: int
    val_loss: float
    val_metrics: dict
    per_dataset: dict[str, tuple[float, dict]]
    monitor_value: float
    is_best: bool
    lr: float


class _RunningLoss:
    """Sums a loss and its components over the batches of one epoch or loader."""

    def __init__(self) -> None:
        self.total = 0.0
        self.components: dict[str, float] = {}

    def add(self, step: StepOutputs) -> None:
        self.total += step.loss.item()
        for name, value in step.loss_components.items():
            self.components[name] = self.components.get(name, 0.0) + value

    def averaged(self, num_batches: int) -> tuple[float, dict[str, float]]:
        return self.total / num_batches, {k: v / num_batches for k, v in self.components.items()}


def _with_loss_components(metrics: dict, components: dict[str, float]) -> dict:
    return {**metrics, **{f"loss/{name}": value for name, value in components.items()}}


_MODEL_PREFIX = "model."


def _normalize_module_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Apply ``normalize_state_dict_keys`` to the ``model.`` entries of a module state dict.

    Its ``encoder.model.`` rule matches at the start of a key, so it runs on the model's
    own keys, without this module's ``model.`` prefix.
    """
    normalized: dict[str, Any] = {}
    for key, value in state_dict.items():
        if key.startswith(_MODEL_PREFIX):
            ((inner, value),) = normalize_state_dict_keys(
                {key[len(_MODEL_PREFIX) :]: value}
            ).items()
            key = _MODEL_PREFIX + inner
        normalized[key] = value
    return normalized


class SegmentationModule(L.LightningModule):
    """Trains a ``MetaModel`` under a Lightning ``Trainer`` with ``train_model``'s
    semantics.

    Validation dataloader 0 is the combined val loader; index ``i >= 1`` is
    ``val_loader_names[i - 1]``.

    Checkpoints drop the frozen params from ``state_dict`` unless ``save_full_state_dict``,
    and carry the resume state Lightning doesn't own: ``batches_seen``, the main and warmup
    scheduler states and the best monitored value.
    """

    def __init__(
        self,
        meta_model: MetaModel,
        evaluator: Evaluator,
        *,
        iters_per_train_epoch: int,
        total_epochs: int,
        metric_of_interest: str = "miou",
        min_delta: float = 0.0,
        val_loader_names: Sequence[str] = (),
        save_full_state_dict: bool = False,
    ) -> None:
        super().__init__()
        if iters_per_train_epoch <= 0:
            raise ValueError("iters_per_train_epoch must be > 0.")
        self.meta_model = meta_model
        self.evaluator = evaluator
        self.model = meta_model.model
        self.loss = meta_model.loss
        self.iters_per_train_epoch = iters_per_train_epoch
        self.total_epochs = total_epochs
        self.metric_of_interest = metric_of_interest
        self.min_delta = min_delta
        self.val_loader_names = list(val_loader_names)
        self.save_full_state_dict = save_full_state_dict
        self._metric_name = canonical_metric_name(metric_of_interest)
        self._direction = metric_direction(self._metric_name)
        self.best_monitor = float("inf") if self._direction == "min" else float("-inf")

        self.batches_seen = 0
        self.samples_this_epoch = 0
        # Seconds this training batch spent on loss and metric bookkeeping; EpochTiming
        # leaves it out of train/forward_sec.
        self.batch_bookkeeping_sec = 0.0
        # Set when this batch's optimizer step didn't apply, so warmup doesn't advance.
        self._step_skipped = False
        self.last_record: EpochRecord | None = None
        self._train_loss = _RunningLoss()
        self._train_metrics: dict = {}
        self._val_idx: int | None = None
        self._val_loss = _RunningLoss()
        self._val_batches = 0
        self._val_results: dict[int, tuple[float, dict]] = {}

    @property
    def monitor_key(self) -> str:
        return f"validation/{self._metric_name}"

    def _dropped_keys(self) -> set[str]:
        """State-dict keys a checkpoint of this module leaves out: the frozen params."""
        return set() if self.save_full_state_dict else frozen_param_names(self)

    @property
    def strict_loading(self) -> bool:
        """False when this module's checkpoints drop frozen params, so Lightning loads them
        with ``strict=False``. ``on_load_checkpoint`` checks the keys itself, so a mismatch
        beyond the frozen params still fails."""
        return not self._dropped_keys()

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        dropped = self._dropped_keys()
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items() if key not in dropped
        }
        checkpoint["excludes_frozen_params"] = bool(dropped)
        checkpoint["batches_seen"] = self.batches_seen
        meta = self.meta_model
        checkpoint["scheduler_state"] = (
            meta.scheduler.state_dict() if meta.scheduler is not None else None
        )
        checkpoint["warmup_state"] = meta.warmup_state_dict()
        checkpoint["best_monitor"] = self.best_monitor

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Normalise PEFT key nesting, check the keys, and restore the resume state.

        Runs before Lightning loads ``state_dict`` (and before ``load_from_checkpoint``
        does). Raises if the checkpoint has keys this module lacks, or lacks keys other
        than the frozen params it says it dropped.
        """
        state_dict = _normalize_module_keys(checkpoint["state_dict"])
        expected = set(self.state_dict())
        allowed_missing = (
            frozen_param_names(self) if checkpoint.get("excludes_frozen_params") else set()
        )
        missing = sorted(expected - set(state_dict) - allowed_missing)
        unexpected = sorted(set(state_dict) - expected)
        if missing or unexpected:
            raise RuntimeError(
                "Checkpoint state_dict doesn't match this module beyond its frozen params: "
                f"missing {missing}, unexpected {unexpected}."
            )
        checkpoint["state_dict"] = state_dict

        self.batches_seen = int(checkpoint["batches_seen"])
        self.best_monitor = float(checkpoint["best_monitor"])
        meta = self.meta_model
        if meta.scheduler is not None and checkpoint["scheduler_state"] is not None:
            meta.scheduler.load_state_dict(checkpoint["scheduler_state"])
        meta.load_warmup_state_dict(checkpoint["warmup_state"])

    def configure_optimizers(self) -> torch.optim.Optimizer:
        # The schedulers stay with the module, not Lightning: warmup steps per applied
        # optimizer step and the main scheduler per our epoch, neither of which is a
        # Lightning interval.
        return self.meta_model.optimizer

    def on_train_batch_start(self, batch: Any, batch_idx: int) -> None:
        self._step_skipped = False

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: Any,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        # Under 16-mixed the GradScaler skips a step with inf/NaN grads and backs off its
        # scale; a lower scale afterwards means the step didn't apply, as in legacy
        # MetaModel._optimizer_step. Other precisions have no scaler.
        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        scale_before = scaler.get_scale() if scaler is not None else None
        optimizer.step(closure=optimizer_closure)
        if scale_before is not None and scaler.get_scale() < scale_before:
            self._step_skipped = True

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Clip to ``meta_model.max_grad_norm``, or skip the step on a non-finite norm.

        Runs inside ``optimizer.step`` after backward. On a non-finite norm every grad is
        set to ``None``, so AdamW leaves the params and its state alone. Under 16-mixed
        this runs after the GradScaler has unscaled and inf-checked the grads, so the
        scaler skips the step itself and clearing the grads afterwards is safe.
        ``max_grad_norm`` of ``None`` or ``<= 0`` disables clipping and this check, as in
        legacy ``MetaModel._optimizer_step``.
        """
        max_norm = self.meta_model.max_grad_norm
        if max_norm is None or max_norm <= 0:
            return
        grad_norm = torch.nn.utils.clip_grad_norm_(self.meta_model._trainable_params, max_norm)
        if not torch.isfinite(grad_norm):
            logger.warning(
                "train_epoch: skipping optimizer step due to non-finite grad norm (value=%s)",
                grad_norm.item(),
            )
            optimizer.zero_grad(set_to_none=True)
            self._step_skipped = True

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        if not self._step_skipped:
            self.meta_model._step_warmup_scheduler()

    def on_fit_start(self) -> None:
        # Lightning doesn't put the model in train mode (from_pretrained encoders arrive in
        # eval mode); legacy _run_epoch does, then re-freezes. on_fit_start runs before
        # Lightning's eval-mode check, and on resume too. Validation restores each module's
        # captured mode afterwards, so this holds for the whole run.
        self.model.train()
        if self.meta_model.freeze_encoder and hasattr(self.model, "freeze_encoder"):
            self.model.freeze_encoder()
        # A resume restores batches_seen before this hook (Lightning 2.6.6 restores the
        # module and callbacks before on_fit_start). From the final epoch's checkpoint
        # there is nothing left to train: stopping here makes the fit loop skip training
        # entirely (FitLoop.skip), where training_step's check would run one more batch.
        if self.batches_seen >= self.total_epochs * self.iters_per_train_epoch:
            self.trainer.should_stop = True

    def _step(self, batch: Any, stage: str) -> StepOutputs | None:
        images, source_labels = batch
        if images.numel() == 0:
            logger.warning("%s: skipping an empty batch (all items failed to load).", stage)
            return None
        # The forward runs under the Trainer's autocast; batch_predict_loss runs the loss
        # with autocast disabled.
        return self.meta_model.step_outputs(images, source_labels, forward_autocast=False)

    def _synced_now(self) -> float:
        sync = DEVICE_SYNC.get(self.device.type)
        if sync is not None:
            sync()
        return time.perf_counter()

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor | None:
        # Count first: empty and non-finite batches still use up a batch of our epoch.
        self.batches_seen += 1
        self.batch_bookkeeping_sec = 0.0
        if self.batches_seen >= self.total_epochs * self.iters_per_train_epoch:
            self.trainer.should_stop = True

        step = self._step(batch, "train_epoch")
        if step is None:
            self._step_skipped = True
            return None
        if not torch.isfinite(step.loss):
            logger.warning("train_epoch: skipping non-finite loss (value=%s)", step.loss.item())
            self._step_skipped = True
            return None
        # Legacy _run_epoch times none of this bookkeeping (it runs after the optimizer
        # step there); here it runs before backward, so time it for EpochTiming to remove.
        start = self._synced_now()
        self._train_loss.add(step)
        self.samples_this_epoch += step.target_labels.size(0)
        self.meta_model.accumulate_metrics(self.evaluator, step)
        self.batch_bookkeeping_sec = self._synced_now() - start
        return step.loss

    def on_validation_start(self) -> None:
        self._train_metrics = self.evaluator.compute_and_reset(
            include_concepts=self.meta_model.has_concepts
        )
        self._val_idx = None
        self._val_results = {}

    def validation_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        if dataloader_idx != self._val_idx:
            self._finish_val_loader()
            self._val_idx = dataloader_idx
        self._val_batches += 1
        step = self._step(batch, "validation_epoch")
        if step is None:
            return
        self._val_loss.add(step)
        self.meta_model.accumulate_metrics(self.evaluator, step)

    def _finish_val_loader(self) -> None:
        """Compute and reset the current val loader's metrics, so loaders don't mix."""
        if self._val_idx is None:
            return
        metrics = self.evaluator.compute_and_reset(include_concepts=self.meta_model.has_concepts)
        # Divide by the batches this loader yielded, skipped ones included. That is
        # iterations_per_val_epoch, as today, unless the loader is shorter.
        loss, components = self._val_loss.averaged(self._val_batches)
        self._val_results[self._val_idx] = (loss, _with_loss_components(metrics, components))
        self._val_loss = _RunningLoss()
        self._val_batches = 0

    def on_validation_epoch_end(self) -> None:
        self._finish_val_loader()
        self._val_idx = None
        val_loss, val_metrics = self._val_results[0]
        per_dataset = {
            self.val_loader_names[idx - 1]: result
            for idx, result in sorted(self._val_results.items())
            if idx >= 1
        }

        monitor_value = extract_metric_value(self.metric_of_interest, val_loss, val_metrics)
        if self._direction == "min":
            is_best = monitor_value < self.best_monitor - self.min_delta
        else:
            is_best = monitor_value > self.best_monitor + self.min_delta
        if is_best:
            self.best_monitor = monitor_value
        self._step_scheduler(monitor_value)

        # Our loss divides by the epoch's batch count, skipped batches included.
        train_loss, train_components = self._train_loss.averaged(self.iters_per_train_epoch)
        self.last_record = EpochRecord(
            epoch=self.batches_seen // self.iters_per_train_epoch - 1,
            train_loss=train_loss,
            train_loss_components=train_components,
            train_metrics=_with_loss_components(self._train_metrics, train_components),
            num_samples=self.samples_this_epoch,
            val_loss=val_loss,
            val_metrics=val_metrics,
            per_dataset=per_dataset,
            monitor_value=monitor_value,
            is_best=is_best,
            # After the scheduler step, as train_model logs train/lr.
            lr=self.meta_model.optimizer.param_groups[0]["lr"],
        )
        self._train_loss = _RunningLoss()
        self.samples_this_epoch = 0
        # For EarlyStopping only: EpochReporter does the MLflow logging.
        self.log(self.monitor_key, monitor_value, logger=False)

    def _step_scheduler(self, monitor_value: float) -> None:
        """Step the main scheduler once per our epoch, only after warmup, as
        ``train_model`` does after validation."""
        meta = self.meta_model
        scheduler = meta.scheduler
        warmup_complete = (
            meta.warmup_iters == 0 or meta._warmup_iters_completed >= meta.warmup_iters
        )
        if scheduler is None or not warmup_complete:
            return
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(monitor_value)
        else:
            scheduler.step()
