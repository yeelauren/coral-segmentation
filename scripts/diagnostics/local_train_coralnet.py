#!/usr/bin/env python
"""Train on the downloaded CoralNet subset through the real dataset/registry pipeline.

Same path as ``scripts/train_baseline.py`` (``CoralNetDataset`` -> ``prepare_splits_for_registry``
-> ``SourceLabelRegistry`` -> ``attach_registry`` -> ``train_model``), but images and annotations
come from ``data/coralnet_local_subset`` instead of S3, so it needs no AWS credentials. The
label mapping and benthic hierarchy come from the public MERMAID API (falling back to the
committed snapshot / cached hierarchy when offline).

Two val modes:

- ``--val-mode source`` (default): whole-source holdout (source 5086, the one subset source in
  the configured val holdout), so val images come from sources the model never trains on.
- ``--val-mode images``: hold out ``--val-fraction`` of the images of *every* source (seeded,
  at least one per source with 2+ images), so train and val share reefs but not images.

Smoke run (minutes on an Apple-silicon laptop)::

    uv run python scripts/diagnostics/local_train_coralnet.py \\
        --max-train-images 200 --max-val-images 50 --epochs 2 --iters-per-epoch 20
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from mermaidseg.dataset_reconciliation import (
    SourceLabelRegistry,
    attach_registry,
    prepare_splits_for_registry,
)
from mermaidseg.datasets.coralnet.coralnet_dataset import CoralNetDataset
from mermaidseg.io import setup_config
from mermaidseg.model.eval import Evaluator
from mermaidseg.model.meta import MetaModel
from mermaidseg.model.train import train_model

DEFAULT_ROOT = Path("data/coralnet_local_subset")


class LocalCoralNetDataset(CoralNetDataset):
    """``CoralNetDataset`` reading the local subset manifest and
    ``images/s<source>/<id>.jpg``.

    ``image_holdout=(role, fraction)`` keeps only the ``role`` ("train" or "val") side
    of a per-source image holdout (see :func:`holdout_image_keys`). ``max_images`` keeps
    a seeded random sample of whole images (all their points), drawn after the source
    whitelist/blacklist and holdout are applied.
    """

    def __init__(
        self,
        root: Path,
        max_images: int | None = None,
        seed: int = 0,
        image_holdout: tuple[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        self.root = Path(root)
        self.max_images = max_images
        self.seed = seed
        self.image_holdout = image_holdout
        super().__init__(annotations_path=str(self.root / "subset_manifest.parquet"), **kwargs)

    def _annotations_uri(self) -> str:
        return self.annotations_path

    def load_annotations(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        df_annotations, df_images = super().load_annotations()
        if self.image_holdout is not None:
            role, fraction = self.image_holdout
            in_val = _key_index(df_annotations).isin(
                _key_index(holdout_image_keys(df_images, fraction, self.seed))
            )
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

    def read_image(self, image_id: str, source_id: str, **row_kwargs: Any) -> np.ndarray:
        path = self.root / "images" / f"s{source_id}" / f"{image_id}.jpg"
        return np.array(Image.open(path).convert("RGB"))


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
    root: Path,
    split: str,
    transform: Any,
    padding: int,
    val_mode: str,
    val_sources: list[int],
    val_fraction: float,
    max_images: int | None,
    seed: int,
) -> LocalCoralNetDataset:
    if val_mode == "images":
        split_kwargs: dict[str, Any] = {"image_holdout": (split, val_fraction)}
    elif split == "val":
        split_kwargs = {"whitelist_sources": val_sources}
    else:
        split_kwargs = {"blacklist_sources": val_sources}
    return LocalCoralNetDataset(
        root=root,
        max_images=max_images,
        seed=seed,
        split=split,
        transform=transform,
        padding=padding,
        **split_kwargs,
    )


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


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--config-data", default="configs/data_config_coralnet_mermaid.yaml")
    ap.add_argument("--config-training", default="configs/training_config_dinov3_linear.yaml")
    ap.add_argument("--config-model", default="configs/model_config_dinov3_base.yaml")
    ap.add_argument("--config-logger", default="configs/logger_config.yaml")
    ap.add_argument("--val-mode", choices=["source", "images"], default="source")
    ap.add_argument(
        "--val-sources", type=int, nargs="+", default=[5086], help="--val-mode source only"
    )
    ap.add_argument(
        "--val-fraction", type=float, default=0.15, help="--val-mode images: per-source share"
    )
    ap.add_argument("--max-train-images", type=int, default=None)
    ap.add_argument("--max-val-images", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--iters-per-epoch", type=int, default=20)
    ap.add_argument("--val-iters", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-class", action="store_true", help="also log per-class IoU and F1")
    ap.add_argument("--out", type=Path, default=Path("data/local_runs"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "urllib3", "botocore", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    torch.manual_seed(args.seed)
    device = _device(args.device)
    logging.info("Device: %s", device)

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
    if "scheduler" in cfg.training and "total_iters" in cfg.training.scheduler:
        cfg.training.scheduler.total_iters = args.epochs

    splits = {
        "train": (cfg.data["coralnet"]["train"]["transform"], args.max_train_images),
        "val": (cfg.data["coralnet"]["val"]["transform"], args.max_val_images),
    }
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

    hierarchy_cache = args.root / "benthic_hierarchy.json"
    hierarchy = json.loads(hierarchy_cache.read_text()) if hierarchy_cache.exists() else None
    _, registry_datasets = prepare_splits_for_registry(dataset_dict)
    registry = SourceLabelRegistry(
        registry_datasets,
        target_label_subset=cfg.training.class_subset,
        label_roll_up=cfg.training.get("label_roll_up", False),
        benthic_hierarchy=hierarchy,
        compute_concepts=False,
    ).to(device)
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

    meta_model = MetaModel(
        run_name=f"local-coralnet-{time.strftime('%Y%m%d_%H%M%S')}",
        num_classes=registry.num_target_classes,
        num_concepts=None,
        device=device,
        model_kwargs=cfg.model.copy(),
        training_kwargs=cfg.training.copy(),
        source_to_target_lookup=registry.source_to_target,
        source_to_concepts_lookup=None,
        concept_matrix=None,
        conceptid2labelid=None,
        concept_value2id=None,
    )
    evaluator = Evaluator(
        num_classes=registry.num_target_classes,
        device=device,
        calculate_concept_metrics=False,
        concept_value2id=None,
        per_class_metrics=args.per_class,
    )

    start = time.time()
    results = train_model(
        meta_model=meta_model,
        evaluator=evaluator,
        train_loader=train_loader,
        val_loader=val_loader,
        logger=None,
    )
    logging.info("Training finished in %.1f min", (time.time() - start) / 60)

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"{meta_model.run_name}.json"
    payload = {
        "args": vars(args),
        "target_id2label": {0: "background", **registry.target_id2label},
        "points_per_class": points_per_class,
        "results": results,
    }
    out_file.write_text(json.dumps(payload, default=_to_json, indent=2))
    logging.info("Wrote %s", out_file)


if __name__ == "__main__":
    main()
