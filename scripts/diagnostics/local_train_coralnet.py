#!/usr/bin/env python
"""Train on the downloaded CoralNet subset through the real dataset/registry pipeline.

Data goes through ``CoralNetDataset`` -> ``prepare_splits_for_registry`` -> ``SourceLabelRegistry``
-> ``attach_registry``; training runs ``train_model`` (``--engine legacy``, the default) or the
Lightning ``fit`` (``--engine lightning``). Images and annotations come from local subset dirs
(``--root``, default ``data/coralnet_local_subset``; pass several, e.g. the subset and
``data/coralnet_local_topup``, to train on them together) instead of S3, so it needs no AWS
credentials. The label mapping and benthic hierarchy come from the public
MERMAID API (falling back to the committed snapshot / cached hierarchy when offline).

Two val modes:

- ``--val-mode source`` (default): whole-source holdout (source 5086, the one subset source in
  the configured val holdout), so val images come from sources the model never trains on.
- ``--val-mode images``: hold out ``--val-fraction`` of the images of *every* source (seeded,
  at least one per source with 2+ images), so train and val share reefs but not images.
- ``--val-mode source-fraction``: hold out whole sources covering about ``--val-fraction`` of
  all images, chosen by ``--seed`` (stable's ``select_holdout_sources``), so no reef is in both
  splits. Use this with several ``--root`` dirs, where ``source`` holds out one subset reef.

Smoke run (minutes on an Apple-silicon laptop)::

    uv run python scripts/diagnostics/local_train_coralnet.py \\
        --max-train-images 200 --max-val-images 50 --epochs 2 --iters-per-epoch 20
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import json
import logging
import os
import random
import re
import subprocess
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import Callback
from PIL import Image
from torch.utils.data import DataLoader, Subset

from mermaidseg.dataset_reconciliation import (
    SourceLabelRegistry,
    attach_registry,
    prepare_splits_for_registry,
)
from mermaidseg.dataset_reconciliation.label_mapping import fetch_coralnet_to_mermaid
from mermaidseg.dataset_reconciliation.label_states import (
    NOT_BLEACHED_SUFFIX,
    TRUE,
    UNKNOWN,
    binary_scores,
    bleached_lookup,
    class_name_map,
    load_label_states,
    tracked_not_bleached,
)
from mermaidseg.dataset_reconciliation.morphology import source_labels_to_morphology
from mermaidseg.datasets.coralnet.coralnet_dataset import CoralNetDataset
from mermaidseg.datasets.coralnet_local.coralnet_local_dataset import select_holdout_sources
from mermaidseg.io import setup_config
from mermaidseg.logger import Logger, mlflow_connect
from mermaidseg.model.callbacks import EpochTiming
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.fit import fit
from mermaidseg.model.hierarchy_loss import (
    _label_paths,
    build_distance_matrix,
    build_level_remaps,
)
from mermaidseg.model.meta import MetaModel
from mermaidseg.model.train import train_model

DEFAULT_ROOT = Path("data/coralnet_local_subset")
# Local runs go to their own MLflow experiment on a local server (`make mlflow-local`),
# never the SageMaker tracking server.
DEFAULT_EXPERIMENT = "local-coralnet"


MANIFEST_NAME = "subset_manifest.parquet"
# Images with a shorter side below this are dropped by default: in the top-up they are small
# crops (98-245 px, mostly source 2672) still carrying 40 points each, which training
# upsamples ~10x to its 1024 px short side. Whole low-res photos (~360 px) are kept.
DEFAULT_MIN_IMAGE_SIDE = 256


def as_roots(root: str | Path | list[str | Path]) -> list[Path]:
    """``--root`` as a list of paths; run JSONs written before multi-root saved one string."""
    return [Path(r) for r in ([root] if isinstance(root, (str, Path)) else root)]


class LocalCoralNetDataset(CoralNetDataset):
    """``CoralNetDataset`` reading one or more local subset directories, each with a
    ``subset_manifest.parquet`` and ``images/s<source>/<id>.jpg``.

    Several roots (e.g. the original subset plus the top-up download) are read as one
    dataset. A source must live under exactly one root, so each image has one path.

    ``image_holdout=(role, fraction)`` keeps only the ``role`` ("train" or "val") side
    of a per-source image holdout (see :func:`holdout_image_keys`); ``source_holdout`` does
    the same for a whole-source holdout (see :func:`select_holdout_sources`). ``max_images``
    keeps a seeded random sample of whole images (all their points), drawn after the source
    whitelist/blacklist and holdout are applied.

    ``min_image_side`` drops images whose shorter side is below it (read from each file's
    header) before any split, so train and val are drawn from the same kept images.
    """

    def __init__(
        self,
        root: Path | list[Path],
        max_images: int | None = None,
        seed: int = 0,
        image_holdout: tuple[str, float] | None = None,
        source_holdout: tuple[str, float] | None = None,
        min_image_side: int = 0,
        not_bleached: Callable[[pd.DataFrame], np.ndarray] | None = None,
        **kwargs: Any,
    ) -> None:
        if image_holdout is not None and source_holdout is not None:
            raise ValueError("Use image_holdout or source_holdout, not both.")
        self.roots = as_roots(root)
        self.max_images = max_images
        self.seed = seed
        self.image_holdout = image_holdout
        self.source_holdout = source_holdout
        self.min_image_side = min_image_side
        self.not_bleached = not_bleached
        self._source_root: dict[int, Path] = {}
        manifests = ", ".join(str(r / MANIFEST_NAME) for r in self.roots)
        super().__init__(annotations_path=manifests, **kwargs)

    def _annotations_uri(self) -> str:
        return self._current_manifest

    def _load_all_roots(self) -> pd.DataFrame:
        """Each root's manifest through the parent's validated loader, concatenated."""
        frames = []
        for root in self.roots:
            self._current_manifest = str(root / MANIFEST_NAME)
            df, _ = super().load_annotations()
            clash = {int(s) for s in df["source_id"].unique()} & self._source_root.keys()
            if clash:
                raise ValueError(f"sources {sorted(clash)} appear under more than one --root")
            self._source_root.update({int(s): root for s in df["source_id"].unique()})
            frames.append(df)
        return pd.concat(frames, ignore_index=True)

    def load_annotations(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        df_annotations = self._load_all_roots()
        if self.not_bleached is not None:
            # Decided on every point on disk, before any split, so train and val agree on
            # which sources record bleaching.
            tracked = self.not_bleached(df_annotations)
            df_annotations.loc[tracked, "source_label_name"] += NOT_BLEACHED_SUFFIX
        df_images = self._derive_df_images_from_annotations(df_annotations)
        if self.min_image_side:
            df_annotations, df_images = self._drop_small_images(df_annotations, df_images)
        if self.image_holdout is not None:
            role, fraction = self.image_holdout
            in_val = _key_index(df_annotations).isin(
                _key_index(holdout_image_keys(df_images, fraction, self.seed))
            )
            df_annotations = df_annotations[in_val == (role == "val")].reset_index(drop=True)
            df_images = self._derive_df_images_from_annotations(df_annotations)
        if self.source_holdout is not None:
            role, fraction = self.source_holdout
            held_out = select_holdout_sources(
                df_images.groupby("source_id").size(), fraction, self.seed
            )
            in_val = df_annotations["source_id"].isin(held_out)
            df_annotations = df_annotations[in_val == (role == "val")].reset_index(drop=True)
            df_images = self._derive_df_images_from_annotations(df_annotations)
        keep_sources = self.whitelist_sources or None
        drop_sources = self.blacklist_sources or []
        candidates = df_images[
            (df_images["source_id"].isin(keep_sources) if keep_sources else True)
            & ~df_images["source_id"].isin(drop_sources)
        ]
        if self.max_images is None or len(candidates) <= self.max_images:
            return df_annotations, df_images
        keep = candidates.sample(n=self.max_images, random_state=self.seed)
        sampled = _key_index(df_annotations).isin(_key_index(keep))
        # Keep filtered-out sources too: CoralNetDataset applies the source filters next and
        # warns about blacklisted ids it can't find.
        filtered_out = ~df_annotations["source_id"].isin(candidates["source_id"].unique())
        df_annotations = df_annotations[sampled | filtered_out].reset_index(drop=True)
        return df_annotations, self._derive_df_images_from_annotations(df_annotations)

    def _image_path(self, image_id: str, source_id: str | int) -> Path:
        root = self._source_root[int(source_id)]
        return root / "images" / f"s{source_id}" / f"{image_id}.jpg"

    def _drop_small_images(
        self, df_annotations: pd.DataFrame, df_images: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Drop images whose shorter side is below ``min_image_side``."""

        def short_side(source_id: int, image_id: str) -> int:
            with Image.open(self._image_path(image_id, source_id)) as image:
                return min(image.size)

        with warnings.catch_warnings():
            # Some CoralNet files have truncated EXIF; only the size is needed here.
            warnings.filterwarnings("ignore", "Truncated File Read")
            small = df_images[
                [
                    short_side(s, i) < self.min_image_side
                    for s, i in zip(df_images["source_id"], df_images["image_id"], strict=True)
                ]
            ]
        if small.empty:
            return df_annotations, df_images
        logging.info(
            "Dropping %d images with a side under %d px (sources %s)",
            len(small),
            self.min_image_side,
            small["source_id"].value_counts().to_dict(),
        )
        keep = ~_key_index(df_annotations).isin(_key_index(small))
        df_annotations = df_annotations[keep].reset_index(drop=True)
        return df_annotations, self._derive_df_images_from_annotations(df_annotations)

    def read_image(self, image_id: str, source_id: str, **row_kwargs: Any) -> np.ndarray:
        return np.array(Image.open(self._image_path(image_id, source_id)).convert("RGB"))


def _key_index(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(df[["source_id", "image_id"]])


def holdout_image_keys(df_images: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Pick ``fraction`` of each source's images (at least one if it has 2+) as val.

    Each source draws from its own generator seeded by ``(seed, source_id)``, so the
    choice for one source doesn't depend on which other sources are present.
    """
    picked = []
    for source_id, group in df_images.groupby("source_id", sort=True):
        ids = np.sort(group["image_id"].to_numpy())
        if len(ids) < 2:
            continue
        n_val = min(len(ids) - 1, max(1, round(fraction * len(ids))))
        rng = np.random.default_rng([seed, int(source_id)])
        picked.append(
            pd.DataFrame(
                {"source_id": source_id, "image_id": rng.choice(ids, n_val, replace=False)}
            )
        )
    return pd.concat(picked, ignore_index=True)


def build_split(
    root: list[Path],
    split: str,
    transform: Any,
    padding: int,
    val_mode: str,
    val_sources: list[int],
    val_fraction: float,
    max_images: int | None,
    seed: int,
    min_image_side: int = 0,
    not_bleached: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> LocalCoralNetDataset:
    if val_mode == "images":
        split_kwargs: dict[str, Any] = {"image_holdout": (split, val_fraction)}
    elif val_mode == "source-fraction":
        split_kwargs = {"source_holdout": (split, val_fraction)}
    elif split == "val":
        split_kwargs = {"whitelist_sources": val_sources}
    else:
        split_kwargs = {"blacklist_sources": val_sources}
    return LocalCoralNetDataset(
        root=root,
        max_images=max_images,
        seed=seed,
        min_image_side=min_image_side,
        not_bleached=not_bleached,
        split=split,
        transform=transform,
        padding=padding,
        **split_kwargs,
    )


def weights_by_name(weight_path: str, id2label: dict[int, str]) -> list[float]:
    """Return a class-weight artifact's weights re-indexed to ``id2label`` by class
    name.

    The artifact's ``weights`` list is positional for the registry it was built from
    (the full SageMaker data). The local registry has fewer classes, so align by name
    (case-insensitive) and refuse silently shifted weights.
    """
    artifact = json.loads(Path(weight_path).read_text())
    by_name = {
        str(label).lower(): float(w)
        for label, w in zip(artifact["labels"], artifact["weights"], strict=True)
    }
    missing = [name for i, name in id2label.items() if i and name.lower() not in by_name]
    if missing:
        raise ValueError(f"{weight_path} has no weight for target classes {missing}")
    return [by_name["ignore"] if i == 0 else by_name[id2label[i].lower()] for i in sorted(id2label)]


def _to_json(value: Any) -> Any:
    """Serialize numpy/torch values (per-class metric arrays) as plain lists."""
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def git_provenance(repo_dir: Path) -> dict[str, Any]:
    """Commit and dirty flag of the code that produced a run (``None`` outside git)."""

    def git(*cmd: str) -> str | None:
        result = subprocess.run(["git", *cmd], cwd=repo_dir, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "git_sha": sha,
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": None if status is None else bool(status),
    }


def swap_used_mb() -> float | None:
    """Swap in use on macOS, from ``sysctl vm.swapusage`` (``None`` elsewhere)."""
    try:
        out = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"used = ([\d.]+)M", out)
    return float(match.group(1)) if match else None


def system_stats(device: torch.device) -> dict[str, float]:
    """Device memory and swap now, to tell slow epochs from memory pressure."""
    stats: dict[str, float] = {}
    if device.type == "mps":
        stats["mps_allocated_mb"] = torch.mps.current_allocated_memory() / 1e6
        stats["mps_driver_mb"] = torch.mps.driver_allocated_memory() / 1e6
    swap = swap_used_mb()
    if swap is not None:
        stats["swap_used_mb"] = swap
    return stats


# vm_stat counters (cumulative pages since boot) that show memory being pushed to and pulled
# back from disk. Rates over a window, not levels: swap "in use" lingers long after pressure.
VM_COUNTERS = {"Swapins": "swapin", "Swapouts": "swapout", "Pageouts": "pageout"}


def read_vm_counters() -> dict[str, float] | None:
    """Cumulative swap/page-out traffic in MB from macOS ``vm_stat`` (``None`` elsewhere)."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    page = re.search(r"page size of (\d+) bytes", out)
    counts = dict(re.findall(r"^(\w+):\s+(\d+)\.", out, flags=re.MULTILINE))
    if not page or not all(k in counts for k in VM_COUNTERS):
        return None
    return {name: int(counts[key]) * int(page.group(1)) / 1e6 for key, name in VM_COUNTERS.items()}


def memory_pressure_level() -> int | None:
    """macOS kernel memory pressure: 1 normal, 2 warning, 4 critical (``None`` elsewhere)."""
    try:
        out = subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return int(out.strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


class MemorySampler:
    """Background thread sampling swap traffic and pressure level every ``interval`` s.

    Makes no torch calls (safe beside training). :meth:`window` summarizes the samples
    since a time: mean and peak swap-out / swap-in rates (MB/s) and the worst pressure
    level, so slow epochs can be told apart from memory pressure.
    """

    def __init__(self, interval: float = 1.0, read=read_vm_counters, level=memory_pressure_level):
        self.interval = interval
        self._read, self._level = read, level
        self._samples: list[tuple[float, dict[str, float], int | None]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="memory-sampler", daemon=True)

    def sample(self) -> None:
        counters = self._read()
        if counters is not None:
            with self._lock:
                self._samples.append((time.monotonic(), counters, self._level()))

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval)

    def __enter__(self) -> MemorySampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def window(self, since: float) -> dict[str, float]:
        """Rates over samples from the last one at or before ``since`` to now."""
        self.sample()
        with self._lock:
            samples = list(self._samples)
        start = max((i for i, s in enumerate(samples) if s[0] <= since), default=0)
        win = samples[start:]
        if len(win) < 2:
            return {}
        stats: dict[str, float] = {}
        elapsed = win[-1][0] - win[0][0]
        for name in VM_COUNTERS.values():
            stats[f"{name}_mb_per_s"] = (win[-1][1][name] - win[0][1][name]) / elapsed
        stats["peak_swapout_mb_per_s"] = max(
            (b[1]["swapout"] - a[1]["swapout"]) / (b[0] - a[0])
            for a, b in zip(win, win[1:], strict=False)
        )
        levels = [lvl for _, _, lvl in win if lvl is not None]
        if levels:
            stats["max_pressure_level"] = float(max(levels))
        return stats


class StepMemoryPeaks:
    """Per-step MPS memory peaks, read in the training thread around each optimizer step.

    Wraps this run's ``meta_model._optimizer_step`` (one call per training batch). On
    entry the forward graph is alive, so live tensor memory is near its pre-backward
    peak; after the step, the driver pool shows what MPS holds including its cache.
    """

    def __init__(self, meta_model: MetaModel) -> None:
        self.live_mb = self.pool_mb = 0.0
        step = meta_model._optimizer_step

        def measured_step(loss: torch.Tensor) -> bool:
            self.live_mb = max(self.live_mb, torch.mps.current_allocated_memory() / 1e6)
            applied = step(loss)
            self.pool_mb = max(self.pool_mb, torch.mps.driver_allocated_memory() / 1e6)
            return applied

        meta_model._optimizer_step = measured_step

    def take(self) -> dict[str, float]:
        """Peaks since the last call, then reset."""
        out = {"peak_mps_live_mb": self.live_mb, "peak_mps_pool_mb": self.pool_mb}
        self.live_mb = self.pool_mb = 0.0
        return out


def trainable_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Trained weights only (head, LoRA); the frozen backbone reloads from HF."""
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable}


_LOG_METRICS = re.compile(r"(TRAIN|VALID) METRICS: (.*)")
_LOG_LOSS = re.compile(r"LOSS (train|valid) ([-+.\de]+|nan)")


def check_saved_weights(state: dict[str, torch.Tensor], model: torch.nn.Module) -> None:
    """Stop unless ``state`` holds exactly the model's trainable tensors.

    A trainable tensor missing from the file would keep its fresh initialisation and be scored
    as if trained, e.g. the second head when plain-model weights meet a dual-head config.
    """
    trainable = set(trainable_state_dict(model))
    missing, extra = sorted(trainable - set(state)), sorted(set(state) - trainable)
    if missing or extra:
        raise SystemExit(
            f"--eval-only: weights do not match the model; missing {missing[:3]}, "
            f"not in the model {extra[:3]}"
        )


def results_from_log(path: Path) -> dict[int, dict[str, dict[str, float]]]:
    """Per-epoch scalar metrics of a run, read back from its log.

    For ``--eval-only`` on a run stopped by hand, which never wrote its results JSON. Gives
    the same layout as ``fit``/``train_model`` return, without the per-class lists and
    timings the log does not hold. An epoch counts only once its validation line is there.
    """
    results: dict[int, dict[str, dict[str, float]]] = {}
    current: dict[str, dict[str, float]] = {}
    for line in path.read_text().splitlines():
        if loss := _LOG_LOSS.search(line):
            key = "train/loss" if loss[1] == "train" else "validation/loss"
            current.setdefault("loss", {})[key] = float(loss[2])
        elif metrics := _LOG_METRICS.search(line):
            pairs = re.findall(r"([^\s=]+(?: [^\s=]+)*)=([-+.\de]+|nan)", metrics[2])
            group = "train_metrics" if metrics[1] == "TRAIN" else "validation_metrics"
            current[group] = {k: float(v) for k, v in pairs}
            if metrics[1] == "VALID":
                results[len(results)] = current
                current = {}
    return results


class EpochRecorder:
    """Duck-typed ``train_model`` logger: per-epoch system stats and best-epoch weights.

    ``train_model`` calls ``log`` with each epoch's metrics and timing dicts and
    ``save_model_checkpoint`` when the metric of interest improves. With ``mlflow_logger``
    (a :class:`mermaidseg.logger.Logger`) both calls are also forwarded to MLflow, under the
    same metric names and checkpoint layout as SageMaker runs; per-epoch system stats are
    logged as ``system/*``. ``train_model`` reads ``log_epochs`` / ``log_checkpoint`` from
    this object, so no periodic (non-improvement) checkpoints are written.
    """

    log_epochs = 1
    log_checkpoint = None

    def __init__(
        self,
        device: torch.device,
        best_path: Path,
        mlflow_logger: Logger | None = None,
        sampler: MemorySampler | None = None,
        step_peaks: StepMemoryPeaks | None = None,
    ) -> None:
        self.device = device
        self.best_path = best_path
        self.mlflow_logger = mlflow_logger
        self.sampler = sampler
        self.step_peaks = step_peaks
        self.epochs: dict[int, dict[str, float]] = {}
        self._epoch_start = time.monotonic()

    def log(self, log_dict: dict[str, Any], step: int) -> None:
        if self.mlflow_logger is not None:
            self.mlflow_logger.log(log_dict, step)
        if "train/time_taken" not in log_dict:
            return
        loop_sec = sum(
            log_dict.get(f"train/{k}_sec", 0.0) for k in ("data_loading", "forward", "backward")
        )
        samples = log_dict["train/samples_per_sec"] * log_dict["train/time_taken"]
        self.epochs[step] = {
            # Wall img/s (train/samples_per_sec) also counts validation and metric time.
            "train_loop_samples_per_sec": samples / loop_sec if loop_sec else float("nan"),
            **system_stats(self.device),
        }
        # Swap rates cover the whole epoch window (training and validation).
        if self.sampler is not None:
            self.epochs[step].update(self.sampler.window(self._epoch_start))
        if self.step_peaks is not None:
            self.epochs[step].update(self.step_peaks.take())
        self._epoch_start = time.monotonic()
        if self.mlflow_logger is not None:
            self.mlflow_logger.log({f"system/{k}": v for k, v in self.epochs[step].items()}, step)

    def save_model_checkpoint(
        self, meta_model: MetaModel, epoch: int, metrics: Any, is_best: bool = True
    ) -> None:
        if is_best:
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"epoch": epoch, "state_dict": trainable_state_dict(meta_model.model)},
                self.best_path,
            )
        if self.mlflow_logger is not None:
            self.mlflow_logger.save_model_checkpoint(meta_model, epoch, metrics, is_best=is_best)


class LocalRunRecorder(Callback):
    """``EpochRecorder`` for the Lightning engine: per-epoch system stats and best-epoch
    weights.

    ``fit()``'s ``EpochReporter`` logs the metrics and its ``CheckpointExport`` writes and
    uploads the checkpoints; this callback adds what the local runner records on top. After
    each of our epochs (``on_validation_end``, which runs after ``EpochTiming`` and
    ``EpochReporter``) it fills ``epochs[epoch]`` with ``EpochRecorder``'s keys: the loop
    throughput from ``EpochTiming.last_epoch``, ``system_stats``, the sampler window and, on
    MPS, the step peaks. With ``logger`` it logs them as ``system/*`` at ``step=epoch``. On a
    new best epoch it writes ``best_path`` as ``{"epoch", "state_dict"}`` (trainable weights).

    The step peaks replace ``StepMemoryPeaks``' monkeypatch: the live peak is read in
    ``on_before_backward`` (forward graph alive), the driver pool peak in
    ``on_train_batch_end`` (after the optimizer step).
    """

    def __init__(
        self,
        device: torch.device,
        best_path: Path,
        logger: Logger | None = None,
        sampler: MemorySampler | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.best_path = best_path
        self.logger = logger
        self.sampler = sampler
        self.epochs: dict[int, dict[str, float]] = {}
        self._timing: EpochTiming | None = None
        self._live_mb = self._pool_mb = 0.0
        self._epoch_start = time.monotonic()

    def setup(self, trainer: Any, pl_module: Any, stage: str) -> None:
        self._timing = next((cb for cb in trainer.callbacks if isinstance(cb, EpochTiming)), None)
        if self._timing is None:
            raise RuntimeError("LocalRunRecorder needs fit()'s EpochTiming callback.")

    def on_before_backward(self, trainer: Any, pl_module: Any, loss: torch.Tensor) -> None:
        if self.device.type == "mps":
            self._live_mb = max(self._live_mb, torch.mps.current_allocated_memory() / 1e6)

    def on_train_batch_end(
        self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        if self.device.type == "mps":
            self._pool_mb = max(self._pool_mb, torch.mps.driver_allocated_memory() / 1e6)

    def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
        if trainer.sanity_checking:
            return
        record = pl_module.last_record
        timing = self._timing.last_epoch
        loop_sec = sum(
            timing.get(f"train/{k}_sec", 0.0) for k in ("data_loading", "forward", "backward")
        )
        samples = timing["train/samples_per_sec"] * timing["train/time_taken"]
        stats = {
            # Wall img/s (train/samples_per_sec) also counts validation and metric time.
            "train_loop_samples_per_sec": samples / loop_sec if loop_sec else float("nan"),
            **system_stats(self.device),
        }
        # Swap rates cover the whole epoch window (training and validation).
        if self.sampler is not None:
            stats.update(self.sampler.window(self._epoch_start))
        if self.device.type == "mps":
            stats.update({"peak_mps_live_mb": self._live_mb, "peak_mps_pool_mb": self._pool_mb})
            self._live_mb = self._pool_mb = 0.0
        self._epoch_start = time.monotonic()
        self.epochs[record.epoch] = stats
        if self.logger is not None:
            self.logger.log({f"system/{k}": v for k, v in stats.items()}, record.epoch)
        if record.is_best:
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": record.epoch,
                    "state_dict": trainable_state_dict(pl_module.meta_model.model),
                },
                self.best_path,
            )


def parse_tags(pairs: list[str]) -> dict[str, str]:
    """``["key=value", ...]`` from ``--tag`` into a dict (the value may contain ``=``)."""
    tags = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--tag expects key=value, got {pair!r}")
        tags[key.strip()] = value.strip()
    return tags


def run_tags(args: argparse.Namespace, setup: RunSetup, provenance: dict[str, Any]) -> dict:
    """MLflow tags that make local runs filterable: where, what data, which split, which
    code. ``--tag`` values are added last and win on a clash."""
    ds = setup.dataset_dict
    split = (
        f"{args.val_mode}:{args.val_fraction}"
        if args.val_mode != "source"
        else f"source:{','.join(map(str, args.val_sources))}"
    )
    tags = {
        "source": "local",
        "runner": "local_train_coralnet",
        "engine": args.engine,
        "device": setup.meta_model.amp_device_type,
        "precision": str(setup.meta_model.amp_dtype).removeprefix("torch.")
        if setup.meta_model.use_amp
        else "fp32",
        "data.roots": ",".join(r.name for r in as_roots(args.root)),
        "data.train_images": str(len(ds[("coralnet", "train")])),
        "data.val_images": str(len(ds[("coralnet", "val")])),
        "data.min_image_side": str(args.min_image_side),
        "split": split,
        "split.seed": str(args.seed),
        "config.training": Path(args.config_training).stem,
        "config.model": Path(args.config_model).stem,
        "git.sha": str(provenance["git_sha"]),
        "git.branch": str(provenance["git_branch"]),
        "git.dirty": str(provenance["git_dirty"]).lower(),
    }
    if args.note:
        tags["mlflow.note.content"] = args.note
    return {**tags, **parse_tags(args.tag)}


def connect_local_mlflow(uri: str) -> None:
    """Point MLflow at ``uri`` (overriding any ``MLFLOW_TRACKING_URI``) and fail fast if
    the server is down, instead of training a run that never gets logged."""
    if uri.startswith("arn:") or "sagemaker" in uri:
        raise SystemExit(
            f"--mlflow-uri {uri} looks like the SageMaker tracking server; local runs log to "
            "a local server (make mlflow-local)."
        )
    # Logger reads the env var first, so set it rather than relying on the config's uri.
    os.environ["MLFLOW_TRACKING_URI"] = uri
    # sagemaker-mlflow (0.3.0) registers a request-header provider that is always active and
    # parses the tracking URI as an ARN; on an http URI it raises IndexError, which MLflow
    # catches and logs as a warning on every request. The headers are SageMaker-only.
    logging.getLogger("mlflow.tracking.request_header.registry").setLevel(logging.ERROR)
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    try:
        mlflow_connect(uri)
    except Exception as e:
        raise SystemExit(
            f"Cannot reach MLflow at {uri} ({e}). Start it with `make mlflow-local`, "
            "or pass --no-mlflow to run without tracking."
        ) from e


@contextlib.contextmanager
def local_mlflow_run(
    args: argparse.Namespace, setup: RunSetup, provenance: dict[str, Any]
) -> Iterator[Logger | None]:
    """An MLflow run for this training run (``None`` with ``--no-mlflow``).

    Logs config, params and tags, the label registry and dataset statistics up front; the
    run ends FINISHED, or FAILED if training raises.
    """
    if not args.mlflow_uri:
        yield None
        return
    connect_local_mlflow(args.mlflow_uri)
    cfg_logger = copy.deepcopy(setup.cfg)
    cfg_logger.logger.experiment_name = args.experiment
    mlflow_logger = Logger(
        config=cfg_logger,
        meta_model=setup.meta_model,
        log_epochs=1,
        log_checkpoint=1,  # unused: train_model reads EpochRecorder.log_checkpoint (None)
        checkpoint_dir=str(args.out),
        id2label=setup.id2label,
        save_local_checkpoints=False,  # the runner keeps its own .best.pt / .final.pt
    )
    if mlflow_logger.mlflow_run_id is None:
        raise SystemExit(f"MLflow run could not be started at {args.mlflow_uri}; see log.")
    logging.info(
        "MLflow run %s in experiment %r at %s",
        mlflow_logger.mlflow_run_id,
        args.experiment,
        args.mlflow_uri,
    )
    mlflow.set_tags(run_tags(args, setup, provenance))
    mlflow.log_params(
        {
            f"args.{k}": ",".join(map(str, v)) if isinstance(v, list) else v
            for k, v in vars(args).items()
            if k not in ("tag", "note")
        }
    )
    mlflow_logger.log_reconciliation(setup.registry)
    mlflow_logger.log_dataset_statistics(
        {split: ds for (_, split), ds in setup.dataset_dict.items()}, setup.registry
    )
    try:
        yield mlflow_logger
    except BaseException:
        mlflow.end_run(status="FAILED")
        raise
    mlflow_logger.end_run()


def log_final_eval(final_eval: dict[str, Any], out_file: Path) -> None:
    """Final full-val scores as ``final/<pass>/...`` metrics, plus the results JSON."""

    metrics = {}
    for name, ev in final_eval.items():
        if name == "scope":
            continue
        metrics[f"final/{name}/miou_present"] = ev["miou_present"]
        metrics[f"final/{name}/pixel_accuracy"] = ev["pixel_accuracy"]
        for group, g in ev["groups"].items():
            for key in ("n_classes", "found", "mean_iou", "mean_credit_category"):
                metrics[f"final/{name}/{group}/{key}"] = g[key]
        for cls, c in ev["per_class"].items():
            metrics[f"final/{name}/iou/{cls}"] = c["iou"]
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    mlflow.log_artifact(str(out_file), artifact_path="results")


@torch.no_grad()
def per_image_confusion(
    meta_model: MetaModel, loader: DataLoader, num_classes: int, ignore_index: int = 0
) -> np.ndarray:
    """One flattened pixel confusion matrix per image, shape ``(n_images, C * C)``.

    Rows = target, cols = prediction; ``ignore_index`` pixels are skipped. Uses
    ``meta_model``'s current autocast setting. Per-image rows allow bootstrap intervals.
    """
    meta_model.model.eval()
    rows = []
    for images, source_labels in loader:
        targets = meta_model._to_target_labels(source_labels.long().to(meta_model.device))
        logits, _ = meta_model.batch_predict(images, target_dim=targets.shape[-2:])
        preds = logits.argmax(dim=1)
        for target, pred in zip(targets, preds, strict=True):
            valid = target != ignore_index
            rows.append(
                torch.bincount(
                    (target[valid] * num_classes + pred[valid]).cpu(), minlength=num_classes**2
                ).to(torch.int32)
            )
    return torch.stack(rows).numpy()


def bleached_scores(meta_model: MetaModel, loader: DataLoader) -> dict[str, Any] | None:
    """Score the bleached output on the points whose state is known.

    Returns ``None`` when the model has no second head. Each labelled pixel counts once.
    """
    meta_model.model.eval()
    lookup = meta_model.source_to_morphology_lookup
    probabilities, targets = [], []
    with torch.no_grad():
        for images, source_labels in loader:
            source_labels = source_labels.long().to(meta_model.device)
            with meta_model._autocast():
                outputs = meta_model.model(images.to(meta_model.device).float())
            logits = getattr(outputs, "morphology_logits", None)
            if logits is None:
                return None
            state = source_labels_to_morphology(source_labels, lookup)[:, 0]
            known = state > UNKNOWN
            if logits.shape[-2:] != state.shape[-2:]:
                logits = torch.nn.functional.interpolate(
                    logits.float(), size=state.shape[-2:], mode="bilinear", align_corners=False
                )
            probabilities.append(torch.sigmoid(logits[:, 0].float())[known].cpu().numpy())
            targets.append((state[known] == TRUE).cpu().numpy())
    return binary_scores(np.concatenate(probabilities), np.concatenate(targets))


def confusion_matrix(
    meta_model: MetaModel, loader: DataLoader, num_classes: int, ignore_index: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Pixel confusion matrix (rows = target, cols = prediction) and images-per-class."""
    per_image = per_image_confusion(meta_model, loader, num_classes, ignore_index)
    return _collapse(per_image, num_classes)


def _collapse(per_image: np.ndarray, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    cms = per_image.reshape(-1, num_classes, num_classes)
    return cms.sum(axis=0).astype(np.int64), (cms.sum(axis=2) > 0).sum(axis=0)


def scored_points_per_class(
    ds: CoralNetDataset, indices: list[int], source_to_target: np.ndarray, num_classes: int
) -> np.ndarray:
    """Annotation points per target class in the scored images.

    Counts real points: pixel counts can't stand in for them, because the val transform
    resizes the padded point squares (2048 px images shrink 4x to 512).
    """
    label_ids = [ds._ann_label_id[ds._ann_offsets[i] : ds._ann_offsets[i + 1]] for i in indices]
    return np.bincount(
        source_to_target[np.concatenate(label_ids) + ds.global_offset], minlength=num_classes
    )


CREDIT_LEVELS = {"category": 0, "family": 1, "genus": 2}


def class_root_paths(
    id2label: dict[int, str], hierarchy: dict[str, str | None]
) -> dict[int, list[str]]:
    """Root-to-leaf ancestor path per class in the training tree (lower-case names)."""
    return {i: path[::-1] for i, path in _label_paths(id2label, hierarchy).items()}


def credit_matrix(paths: dict[int, list[str]], num_classes: int, level: int) -> np.ndarray:
    """``M[i, j]``: predicting ``j`` for true ``i`` shares ``i``'s ancestor at tree depth ``level``.

    Depth 0 = root category, 1 = family-level, 2 = genus-level. A class shallower than
    ``level`` is compared at its own depth (any hard coral counts for "hard coral"); a
    prediction shallower than that depth earns no credit (predicting "hard coral" for a
    species is category credit only). Genera attached straight to a category (e.g.
    Pachyseris) are their own family-level node.
    """
    m = np.zeros((num_classes, num_classes), dtype=bool)
    for i, pi in paths.items():
        depth = min(level, len(pi) - 1)
        for j, pj in paths.items():
            m[i, j] = len(pj) > depth and pj[depth] == pi[depth]
    return m


def summarize_confusion(
    cm: np.ndarray,
    images_per_class: np.ndarray,
    id2label: dict[int, str],
    points_per_class: np.ndarray,
    credit: dict[str, np.ndarray] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Per-class support, IoU, found/recall, partial credit and top confusers."""
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    union = support + predicted - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    per_class = {}
    for i, name in sorted(id2label.items()):
        if i == 0 or support[i] == 0:
            continue
        row = cm[i].astype(float)
        row[i] = 0
        confusers = [
            {"class": id2label.get(int(j), str(j)), "share": round(row[j] / support[i], 3)}
            for j in np.argsort(-row)[:top_k]
            if row[j] > 0
        ]
        per_class[name] = {
            "iou": round(float(iou[i]), 4),
            "found": bool(tp[i] > 0),
            "recall": round(float(tp[i] / support[i]), 4),
            "scored_pixels": int(support[i]),
            "scored_points": int(points_per_class[i]),
            "scored_images": int(images_per_class[i]),
            "top_confusers": confusers,
        }
        if credit:
            per_class[name]["credit"] = {
                lvl: round(float(cm[i][m[i]].sum() / support[i]), 4) for lvl, m in credit.items()
            }
    present = [i for i in id2label if i and support[i] > 0]
    return {
        "miou_present": round(float(iou[present].mean()), 4) if present else float("nan"),
        "pixel_accuracy": round(float(tp.sum() / support.sum()), 4)
        if support.sum()
        else float("nan"),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


SUPPORT_GROUPS = {"common": (100, None), "rare": (20, 100), "very_rare": (1, 20)}


def _group_stats(cms: np.ndarray, ids: list[int], credit: dict[str, np.ndarray]) -> dict:
    """Group means over ``ids`` for a batch of confusion matrices ``cms`` (B, C, C)."""
    tp = cms[:, ids, ids].astype(float)
    support = cms[:, ids, :].sum(axis=2).astype(float)
    predicted = cms[:, :, ids].sum(axis=1).astype(float)
    union = support + predicted - tp
    has = support > 0
    # Bootstrap resamples can leave a group with no present class: nanmean warns, result is nan.
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        iou = np.where(has, tp / np.where(union > 0, union, 1), np.nan)
        stats = {
            "mean_iou": np.nanmean(iou, axis=1),
            "found": ((tp > 0) & has).sum(axis=1).astype(float),
        }
        for lvl, m in credit.items():
            hit = np.einsum("bij,ij->bi", cms[:, ids, :], m[ids].astype(cms.dtype))
            stats[f"mean_credit_{lvl}"] = np.nanmean(
                np.where(has, hit / np.where(has, support, 1), np.nan), axis=1
            )
    return stats


def group_report(
    per_image: np.ndarray,
    points_per_class: np.ndarray,
    id2label: dict[int, str],
    paths: dict[int, list[str]],
    credit: dict[str, np.ndarray],
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Common / rare / very-rare (by scored points) and rare-by-category summaries.

    Each group reports its class count, how many classes were found (any correct pixel),
    mean IoU, mean partial credit per level, and 95% bootstrap intervals from resampling
    images (class membership fixed; classes absent from a resample are skipped).
    """
    num_classes = len(id2label)
    full = per_image.sum(axis=0).reshape(1, num_classes, num_classes).astype(np.int64)
    present = [i for i in id2label if i and full[0, i].sum() > 0]
    groups = {}
    for name, (lo, hi) in SUPPORT_GROUPS.items():
        groups[name] = [
            i
            for i in present
            if points_per_class[i] >= lo and (hi is None or points_per_class[i] < hi)
        ]
    rare = groups["rare"] + groups["very_rare"]
    for cat in sorted({paths[i][0] for i in rare if i in paths}):
        groups[f"rare/{cat}"] = [i for i in rare if paths.get(i, [None])[0] == cat]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        len(per_image), np.full(len(per_image), 1 / len(per_image)), size=n_boot
    )
    boot = (weights @ per_image.astype(np.float64)).reshape(n_boot, num_classes, num_classes)
    report = {}
    for name, ids in groups.items():
        if not ids:
            continue
        point, dist = _group_stats(full, ids, credit), _group_stats(boot, ids, credit)
        entry = {"n_classes": len(ids), "classes": [id2label[i] for i in ids]}
        for key, value in point.items():
            entry[key] = round(float(value[0]), 4)
            entry[f"{key}_ci95"] = [
                round(float(np.nanpercentile(dist[key], q)), 4) for q in (2.5, 97.5)
            ]
        report[name] = entry
    return report


def apply_hierarchy_overrides(
    hierarchy: dict[str, str | None] | None, overrides: list[str]
) -> dict[str, str | None]:
    """Return a lowercase copy of ``hierarchy`` with each ``label=parent`` override applied.

    Roll-up then sends ``label`` (and its descendants) to ``parent`` or the nearest class above
    it. ``parent`` need not be in the hierarchy: a class name outside it works too.
    """
    if hierarchy is None:
        raise ValueError("--hierarchy-override needs a benthic_hierarchy.json under a --root")
    patched = {k.lower(): (v.lower() if v else None) for k, v in hierarchy.items()}
    for item in overrides:
        label, sep, parent = (part.strip().lower() for part in item.partition("="))
        if not sep or not label or not parent:
            raise ValueError(f"--hierarchy-override expects LABEL=PARENT, got {item!r}")
        patched[label] = parent
        logging.info("Hierarchy override: %s -> %s", label, parent)
    for item in overrides:
        label = item.partition("=")[0].strip().lower()
        seen, node = {label}, patched.get(label)
        while node is not None:
            if node in seen:
                raise ValueError(f"--hierarchy-override {item!r} makes a loop through {node!r}")
            seen.add(node)
            node = patched.get(node)
    return patched


def classes_added_by_overrides(
    overrides: list[str], class_subset: list[str], existing: dict[str, int]
) -> list[str]:
    """Override parents that are configured classes but have no output in the registry yet."""
    subset = {name.lower() for name in class_subset}
    parents = {item.partition("=")[2].strip().lower() for item in overrides}
    return sorted(p for p in parents if p in subset and p not in existing)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--root",
        type=Path,
        nargs="+",
        default=[DEFAULT_ROOT],
        help="one or more local subset dirs, read as one dataset (e.g. subset + top-up)",
    )
    ap.add_argument("--config-data", default="configs/data_config_coralnet_mermaid.yaml")
    ap.add_argument("--config-training", default="configs/training_config_dinov3_linear.yaml")
    ap.add_argument("--config-model", default="configs/model_config_dinov3_base.yaml")
    ap.add_argument("--config-logger", default="configs/logger_config.yaml")
    ap.add_argument("--val-mode", choices=["source", "images", "source-fraction"], default="source")
    ap.add_argument(
        "--val-sources", type=int, nargs="+", default=[5086], help="--val-mode source only"
    )
    ap.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="--val-mode images: per-source share; source-fraction: share of all images",
    )
    ap.add_argument(
        "--min-image-side",
        type=int,
        default=DEFAULT_MIN_IMAGE_SIDE,
        help="drop images whose shorter side is below this many px (0 keeps all)",
    )
    ap.add_argument("--max-train-images", type=int, default=None)
    ap.add_argument("--max-val-images", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--iters-per-epoch", type=int, default=20)
    ap.add_argument("--val-iters", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument(
        "--seed", type=int, default=0, help="train/val split and val sample (and training RNG)"
    )
    ap.add_argument(
        "--train-seed",
        type=int,
        default=None,
        help="training RNG only (init, shuffle, augmentation); default: --seed. Repeat runs "
        "with different --train-seed keep the same split and val sample",
    )
    ap.add_argument("--per-class", action="store_true", help="also log per-class IoU and F1")
    ap.add_argument(
        "--no-class-weights",
        action="store_true",
        help="drop the loss's weight_path (e.g. pure focal loss)",
    )
    ap.add_argument(
        "--mixed-precision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override the config's autocast setting (bf16 on MPS); default: keep the config's",
    )
    ap.add_argument(
        "--paired-fp32-eval",
        action="store_true",
        help="with AMP on, repeat the final check in fp32 on the same weights",
    )
    ap.add_argument(
        "--engine",
        choices=["legacy", "lightning"],
        default="legacy",
        help="training loop: legacy train_model or the Lightning fit()",
    )
    ap.add_argument(
        "--early-stopping",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stop when validation mIoU has not improved for --early-stopping-patience epochs",
    )
    ap.add_argument("--early-stopping-patience", type=int, default=4)
    ap.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="smallest validation mIoU gain that counts as an improvement",
    )
    ap.add_argument(
        "--label-states",
        type=Path,
        default=None,
        help="CSV of CoralNet labels that name a taxon and a state (coralnet_id, taxon, "
        "bleached): the taxon becomes the class target and, with a dual-head model, bleached "
        "is trained as a separate yes/no output",
    )
    ap.add_argument(
        "--hierarchy-override",
        action="append",
        default=[],
        metavar="LABEL=PARENT",
        help="give a label a different parent before roll-up, e.g. 'tape=transect tools'; "
        "repeat for several",
    )
    ap.add_argument(
        "--eval-only",
        type=Path,
        default=None,
        metavar="WEIGHTS",
        help="skip training: load a run's .best.pt / .final.pt and run only the final check on "
        "all val images (for a run that was stopped by hand). Use the stopped run's other "
        "arguments unchanged so data and classes are built the same way",
    )
    ap.add_argument(
        "--train-log",
        type=Path,
        default=None,
        help="--eval-only: the stopped run's log; its per-epoch metrics go into the results JSON",
    )
    ap.add_argument("--out", type=Path, default=Path("data/local_runs"))
    ap.add_argument(
        "--mlflow-uri",
        default=os.environ.get("LOCAL_MLFLOW_URI", "http://127.0.0.1:5050"),
        help="local MLflow server (make mlflow-local); default $LOCAL_MLFLOW_URI or "
        "http://127.0.0.1:5050. Never the SageMaker server",
    )
    ap.add_argument(
        "--no-mlflow", dest="mlflow_uri", action="store_const", const="", help="skip MLflow"
    )
    ap.add_argument("--experiment", default=DEFAULT_EXPERIMENT, help="MLflow experiment name")
    ap.add_argument(
        "--tag",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra MLflow run tag (repeatable), e.g. --tag purpose=baseline",
    )
    ap.add_argument("--note", default=None, help="MLflow run description")
    ap.add_argument(
        "--mps-memory-fraction",
        type=float,
        default=None,
        help="cap MPS memory at this fraction of Metal's recommended working set "
        "(torch.mps.set_per_process_memory_fraction); exceeding it raises OOM instead of "
        "growing into swap",
    )
    return ap


@dataclass
class RunSetup:
    """Everything a run needs before training or inference."""

    cfg: Any
    dataset_dict: dict[tuple[str, str], LocalCoralNetDataset]
    registry: SourceLabelRegistry
    meta_model: MetaModel
    id2label: dict[int, str]
    hierarchy_kwargs: dict[str, Any]
    source_to_target: np.ndarray
    points_per_class: dict[str, np.ndarray]


def prepare_run(args: argparse.Namespace, device: torch.device) -> RunSetup:
    """Build the config, train/val datasets, label registry and model for a run.

    Shared by training (``main``) and offline rebuilds of a finished run, so both build
    data and classes the same way. The registry spans train AND val: the class list
    depends on both splits.
    """
    cfg = setup_config(
        {
            "data": args.config_data,
            "training": args.config_training,
            "model": args.config_model,
            "logger": args.config_logger,
        }
    )
    cfg.training.epochs = args.epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.iterations_per_train_epoch = args.iters_per_epoch
    cfg.training.iterations_per_val_epoch = args.val_iters
    if args.mixed_precision is not None:
        cfg.training.mixed_precision = args.mixed_precision
    if "scheduler" in cfg.training and "total_iters" in cfg.training.scheduler:
        cfg.training.scheduler.total_iters = args.epochs

    splits = {
        "train": (cfg.data["coralnet"]["train"]["transform"], args.max_train_images),
        "val": (cfg.data["coralnet"]["val"]["transform"], args.max_val_images),
    }
    caches = [r / "benthic_hierarchy.json" for r in as_roots(args.root)]
    hierarchy_cache = next((c for c in caches if c.exists()), None)
    hierarchy = json.loads(hierarchy_cache.read_text()) if hierarchy_cache else None
    if args.hierarchy_override:
        hierarchy = apply_hierarchy_overrides(hierarchy, args.hierarchy_override)

    states = base_names = not_bleached = None
    if args.label_states:
        if hierarchy is None:
            raise ValueError("--label-states needs a benthic_hierarchy.json under a --root")
        states = load_label_states(args.label_states)
        base_names = fetch_coralnet_to_mermaid()
        lowered = {k.lower(): (v.lower() if v else None) for k, v in hierarchy.items()}
        taxon_by_id = {int(k): v.lower() for k, v in class_name_map(base_names, states, []).items()}

        # A partial of a module-level function, so the dataset still pickles for workers
        # started by spawn.
        not_bleached = functools.partial(
            tracked_not_bleached, taxon_by_id=taxon_by_id, hierarchy=lowered, states=states
        )

    dataset_dict = {
        ("coralnet", split): build_split(
            args.root,
            split,
            transform,
            cfg.training.padding,
            args.val_mode,
            args.val_sources,
            args.val_fraction,
            max_images,
            args.seed,
            args.min_image_side,
            not_bleached,
        )
        for split, (transform, max_images) in splits.items()
    }
    for (_, split), ds in dataset_dict.items():
        logging.info(
            "%s: %d images from %d sources, %d annotations, %d source labels",
            split,
            len(ds),
            ds.df_images["source_id"].nunique(),
            len(ds._ann_label_id),
            ds.num_source_classes - 1,
        )
    overlap = _key_index(dataset_dict[("coralnet", "train")].df_images).intersection(
        _key_index(dataset_dict[("coralnet", "val")].df_images)
    )
    if len(overlap):
        raise RuntimeError(f"{len(overlap)} images are in both train and val")

    _, registry_datasets = prepare_splits_for_registry(dataset_dict)

    name_maps = None
    if states is not None:
        source_names = sorted({n for ds in registry_datasets for n in ds.source_name2id})
        name_maps = {"coralnet": class_name_map(base_names, states, source_names)}

    def build_registry(target_labels: list[str] | None = None) -> SourceLabelRegistry:
        return SourceLabelRegistry(
            registry_datasets,
            target_labels=target_labels,
            source_to_target_name_maps=name_maps,
            target_label_subset=cfg.training.class_subset,
            label_roll_up=cfg.training.get("label_roll_up", False),
            benthic_hierarchy=hierarchy,
            compute_concepts=False,
        )

    registry = build_registry()
    # A configured class no label maps to by name gets no output of its own, so an override
    # pointing at one would send its points to background. Add such classes and build again.
    added = classes_added_by_overrides(
        args.hierarchy_override, cfg.training.class_subset, registry.target_label2id
    )
    if added:
        logging.info("Classes added because an override points at them: %s", added)
        registry = build_registry(sorted([*registry.target_label2id, *added]))
    registry = registry.to(device)
    attach_registry(registry, dataset_dict.values())
    source_to_target = registry.source_to_target.cpu().numpy()
    # Point counts per target id (after mapping + roll-up), so per-class metrics can be read
    # against how much data each class had.
    points_per_class = {
        split: np.bincount(
            source_to_target[ds._ann_label_id + ds.global_offset],
            minlength=registry.num_target_classes,
        )
        for (_, split), ds in dataset_dict.items()
    }

    source_to_bleached = None
    if states is not None:
        source_to_bleached = bleached_lookup(registry.global_id2source, states)
        for (_, split), ds in dataset_dict.items():
            counts = np.bincount(
                source_to_bleached[ds._ann_label_id + ds.global_offset, 0].long().numpy(),
                minlength=3,
            )
            logging.info(
                "%s bleached state: %d bleached, %d not bleached, %d not tracked",
                split,
                counts[TRUE],
                counts[1],
                counts[UNKNOWN],
            )

    id2label = {0: "ignore", **registry.target_id2label}
    loss_cfg = cfg.training.loss
    if args.no_class_weights:
        loss_cfg.pop("weight_path", None)
    if loss_cfg.get("weight_path"):
        loss_cfg["weight"] = weights_by_name(loss_cfg.pop("weight_path"), id2label)
        logging.info(
            "Class weights aligned by name: %d classes, range %.2f-%.2f",
            len(loss_cfg["weight"]),
            min(loss_cfg["weight"][1:]),
            max(loss_cfg["weight"][1:]),
        )
    hierarchy_kwargs = {
        "distance_matrix": build_distance_matrix(
            id2label,
            registry.benthic_hierarchy,
            ignore_index=0,
            num_classes=registry.num_target_classes,
        ),
        "level_remaps": build_level_remaps(
            id2label,
            registry.benthic_hierarchy,
            loss_cfg.get("level_names"),
            ignore_index=0,
            num_classes=registry.num_target_classes,
        ),
    }

    meta_model = MetaModel(
        run_name=f"local-coralnet-{time.strftime('%Y%m%d_%H%M%S')}",
        num_classes=registry.num_target_classes,
        num_concepts=None,
        device=device,
        model_kwargs=cfg.model.copy(),
        training_kwargs=cfg.training.copy(),
        source_to_target_lookup=registry.source_to_target,
        source_to_concepts_lookup=None,
        source_to_morphology_lookup=source_to_bleached,
        concept_matrix=None,
        conceptid2labelid=None,
        concept_value2id=None,
        id2label=id2label,
        benthic_hierarchy=registry.benthic_hierarchy,
    )
    return RunSetup(
        cfg=cfg,
        dataset_dict=dataset_dict,
        registry=registry,
        meta_model=meta_model,
        id2label=id2label,
        hierarchy_kwargs=hierarchy_kwargs,
        source_to_target=source_to_target,
        points_per_class=points_per_class,
    )


def main() -> None:
    args = build_parser().parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "urllib3", "botocore", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    train_seed = args.seed if args.train_seed is None else args.train_seed
    torch.manual_seed(train_seed)
    random.seed(train_seed)
    np.random.seed(train_seed)
    device = _device(args.device)
    if args.mps_memory_fraction is not None:
        if device.type != "mps":
            raise SystemExit("--mps-memory-fraction only applies on the mps device")
        torch.mps.set_per_process_memory_fraction(args.mps_memory_fraction)
    provenance = git_provenance(Path(__file__).resolve().parent)
    logging.info("Device: %s | train seed %d | %s", device, train_seed, provenance)

    setup = prepare_run(args, device)
    cfg, dataset_dict, registry, meta_model = (
        setup.cfg,
        setup.dataset_dict,
        setup.registry,
        setup.meta_model,
    )
    source_to_target, points_per_class = setup.source_to_target, setup.points_per_class
    hierarchy_kwargs = setup.hierarchy_kwargs

    loader_kwargs = {
        "batch_size": cfg.training.batch_size,
        "num_workers": args.num_workers,
        "drop_last": True,
        "collate_fn": CoralNetDataset.collate_fn,
    }
    train_loader = DataLoader(dataset_dict[("coralnet", "train")], shuffle=True, **loader_kwargs)
    val_ds = dataset_dict[("coralnet", "val")]
    n_val = args.val_iters * args.batch_size
    if n_val < len(val_ds):
        # Score the same seeded random images every epoch, not the first n in manifest order
        # (which would cover only a few sources).
        rng = np.random.default_rng(args.seed)
        val_ds = Subset(val_ds, np.sort(rng.choice(len(val_ds), n_val, replace=False)).tolist())
        logging.info("val: scoring a fixed sample of %d images per epoch", n_val)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    # Hierarchy metrics for every loss (not only taxonomical ones), so CE and focal runs can be
    # compared on tree distance too.
    evaluator = Evaluator(
        num_classes=registry.num_target_classes,
        device=device,
        calculate_concept_metrics=False,
        concept_value2id=None,
        per_class_metrics=args.per_class,
        hierarchy_metrics=True,
        **hierarchy_kwargs,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    with local_mlflow_run(args, setup, provenance) as mlflow_logger:
        weights_stem = args.out / meta_model.run_name
        baseline = {"swap_used_mb": swap_used_mb(), "pressure_level": memory_pressure_level()}
        logging.info("Memory before training: %s", baseline)
        if mlflow_logger is not None:
            mlflow.set_tags({f"memory.at_start.{k}": str(v) for k, v in baseline.items()})
        best_path = weights_stem.with_suffix(".best.pt")
        stopping = {
            "early_stopping": args.early_stopping,
            "early_stopping_patience": args.early_stopping_patience,
            "early_stopping_min_delta": args.early_stopping_min_delta,
        }
        with MemorySampler() as sampler:
            if args.eval_only is not None:
                saved = torch.load(args.eval_only, map_location="cpu")
                check_saved_weights(saved["state_dict"], meta_model.model)
                meta_model.model.load_state_dict(saved["state_dict"], strict=False)
                logging.info("Loaded epoch %d weights from %s", saved["epoch"], args.eval_only)
                results = results_from_log(args.train_log) if args.train_log else {}
                recorder = SimpleNamespace(epochs={})
                start = time.time()
            elif args.engine == "lightning":
                recorder = LocalRunRecorder(
                    device, best_path=best_path, logger=mlflow_logger, sampler=sampler
                )
                start = time.time()
                # log_checkpoint=None: best-epoch checkpoints only, as with EpochRecorder.
                results = fit(
                    meta_model,
                    evaluator,
                    train_loader,
                    val_loader,
                    logger=mlflow_logger,
                    callbacks=[recorder],
                    log_checkpoint=None,
                    checkpoint_dir=str(args.out),
                    **stopping,
                )
            else:
                recorder = EpochRecorder(
                    device,
                    best_path=best_path,
                    mlflow_logger=mlflow_logger,
                    sampler=sampler,
                    step_peaks=StepMemoryPeaks(meta_model) if device.type == "mps" else None,
                )
                start = time.time()
                results = train_model(
                    meta_model=meta_model,
                    evaluator=evaluator,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    logger=recorder,
                    **stopping,
                )
        for epoch, stats in recorder.epochs.items():
            logging.info(
                "Epoch %d memory: %s",
                epoch,
                ", ".join(f"{k}={v:.1f}" for k, v in stats.items()),
            )
        if args.eval_only is None:
            logging.info("Training finished in %.1f min", (time.time() - start) / 60)
            # Early stopping can end the run before args.epochs.
            last_epoch = max((int(e) for e in results), default=args.epochs - 1)
            torch.save(
                {"epoch": last_epoch, "state_dict": trainable_state_dict(meta_model.model)},
                weights_stem.with_suffix(".final.pt"),
            )

        # Final check on ALL val images (the per-epoch check scores a fixed sample, for
        # comparability): confusion matrix, scored support, and a rare-class report.
        target_names = {0: "background", **registry.target_id2label}
        base_val = dataset_dict[("coralnet", "val")]
        full_val_loader = DataLoader(
            base_val, shuffle=False, **{**loader_kwargs, "drop_last": False}
        )
        scored_points = scored_points_per_class(
            base_val, list(range(len(base_val))), source_to_target, registry.num_target_classes
        )
        paths = class_root_paths(target_names, registry.benthic_hierarchy)
        credit = {
            lvl: credit_matrix(paths, registry.num_target_classes, depth)
            for lvl, depth in CREDIT_LEVELS.items()
        }
        final_eval = {"scope": {"images": len(base_val), "points": int(scored_points[1:].sum())}}
        passes = [("autocast", meta_model.use_amp)]
        if args.paired_fp32_eval and meta_model.use_amp:
            passes.append(("fp32", False))
        for name, use_amp in passes:
            amp_setting, meta_model.use_amp = meta_model.use_amp, use_amp
            per_image = per_image_confusion(
                meta_model, full_val_loader, registry.num_target_classes
            )
            meta_model.use_amp = amp_setting
            cm, images_per_class = _collapse(per_image, registry.num_target_classes)
            final_eval[name] = summarize_confusion(
                cm, images_per_class, target_names, scored_points, credit
            )
            final_eval[name]["groups"] = group_report(
                per_image, scored_points, target_names, paths, credit, seed=args.seed
            )
            if name == "autocast" and meta_model.source_to_morphology_lookup is not None:
                bleached = bleached_scores(meta_model, full_val_loader)
                if bleached is not None:
                    final_eval[name]["bleached"] = bleached
                    logging.info("Final eval bleached: %s", bleached)
            for group, g in final_eval[name]["groups"].items():
                if "/" not in group:
                    logging.info(
                        "Final eval (%s) %s: %d classes, %d found, mean IoU %.3f [%.3f-%.3f]",
                        name,
                        group,
                        g["n_classes"],
                        g["found"],
                        g["mean_iou"],
                        *g["mean_iou_ci95"],
                    )

        out_file = args.out / f"{meta_model.run_name}.json"
        payload = {
            "args": vars(args),
            "train_seed": train_seed,
            "provenance": provenance,
            "target_id2label": target_names,
            "points_per_class": points_per_class,
            "results": results,
            "epoch_system_stats": recorder.epochs,
            "memory_baseline": baseline,
            "final_eval": final_eval,
        }
        out_file.write_text(json.dumps(payload, default=_to_json, indent=2))
        logging.info("Wrote %s", out_file)
        if mlflow_logger is not None:
            log_final_eval(final_eval, out_file)


if __name__ == "__main__":
    main()
