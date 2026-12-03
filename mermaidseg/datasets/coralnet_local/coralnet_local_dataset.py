"""Offline CoralNet subset read from local files.

A downloaded slice of the CoralNet training data (``subset_manifest.parquet`` plus the images
it lists) so the full ``Experiment`` path (datasets -> registry -> model -> evaluator) can run
with no S3 access. The manifest's labels are already MERMAID benthic-attribute names
(``mermaid_label``), so the registry maps them to targets by name, with no CoralNet API call.

Expected layout under ``root``::

    subset_manifest.parquet   # one row per point annotation
    images/s<source_id>/<image_id>.jpg

Manifest columns used: ``source_id``, ``image_id``, ``row``, ``col``, ``mermaid_label`` and
``local_path`` (relative to ``root``). ``row``/``col`` are pixel coordinates in the stored
image.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image

from mermaidseg.datasets.base_dataset import BaseCoralDataset

ROOT_ENV_VAR = "MERMAIDSEG_CORALNET_LOCAL_DIR"
DEFAULT_ROOT = "data/coralnet_local_subset"
MANIFEST_NAME = "subset_manifest.parquet"
_HOLDOUT_ROLES = (None, "train", "val")


def select_holdout_sources(
    images_per_source: pd.Series,
    holdout_fraction: float,
    holdout_seed: int,
) -> set[int]:
    """Pick whole sources for validation, landing as close as possible to the target share.

    Holding out entire CoralNet sources (roughly, one survey or site each) keeps images of
    the same reef out of both splits. Sources are visited in an order shuffled by
    ``holdout_seed`` and taken while they fit under ``holdout_fraction`` of all images;
    then at most one more source is added if it lands closer to the target. A source larger
    than the target is therefore only held out when nothing smaller gets closer, and the
    validation split is never empty. The result depends only on the manifest and the seed.
    """
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError(f"holdout_fraction must be in (0, 1); got {holdout_fraction}")
    sources = [int(s) for s in sorted(images_per_source.index)]
    order = np.random.default_rng(holdout_seed).permutation(len(sources))
    shuffled = [sources[i] for i in order]
    size = {s: int(images_per_source[s]) for s in sources}
    target = holdout_fraction * sum(size.values())

    held_out: set[int] = set()
    count = 0
    for source in shuffled:
        if count + size[source] <= target:
            held_out.add(source)
            count += size[source]
    remaining = [s for s in shuffled if s not in held_out]
    if remaining:
        best = min(remaining, key=lambda s: abs(count + size[s] - target))
        if not held_out or abs(count + size[best] - target) < abs(count - target):
            held_out.add(best)
    return held_out


class CoralNetLocalDataset(BaseCoralDataset):
    """CoralNet annotations and images from a local subset directory.

    Args:
        root: Subset directory. Defaults to ``$MERMAIDSEG_CORALNET_LOCAL_DIR``, then
            ``data/coralnet_local_subset`` (relative to the working directory).
        holdout_fraction: Target share of images for the validation split. Whole sources are
            held out, so the split lands near this share rather than exactly on it.
        holdout_seed: Seed for choosing the held-out sources.
        holdout_role: ``"train"`` or ``"val"`` to take that side of the split; ``None``
            keeps every image.
        **base_kwargs: Forwarded to :class:`BaseCoralDataset` (``transform``, ``padding``,
            ``class_subset``, ``split``).
    """

    SOURCE_NAME = "coralnet_local"

    def __init__(
        self,
        root: str | None = None,
        holdout_fraction: float = 0.1,
        holdout_seed: int = 42,
        holdout_role: str | None = None,
        **base_kwargs: Any,
    ):
        if holdout_role not in _HOLDOUT_ROLES:
            raise ValueError(f"holdout_role must be one of {_HOLDOUT_ROLES}; got {holdout_role!r}")
        self.root = Path(root or os.getenv(ROOT_ENV_VAR) or DEFAULT_ROOT)
        manifest_path = self.root / MANIFEST_NAME
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"{manifest_path} not found. Point `root` (or ${ROOT_ENV_VAR}) at the local "
                "CoralNet subset directory."
            )
        manifest = pd.read_parquet(
            manifest_path,
            columns=["source_id", "image_id", "row", "col", "mermaid_label", "local_path"],
        )
        df_annotations = manifest.rename(columns={"mermaid_label": "source_label_name"})
        df_annotations["image_id"] = df_annotations["image_id"].astype(str)
        df_annotations["source_id"] = df_annotations["source_id"].astype(int)

        if holdout_role is not None:
            images_per_source = (
                df_annotations.drop_duplicates("image_id").groupby("source_id").size()
            )
            held_out = select_holdout_sources(images_per_source, holdout_fraction, holdout_seed)
            in_val = df_annotations["source_id"].isin(held_out)
            df_annotations = df_annotations[in_val if holdout_role == "val" else ~in_val]
            df_annotations = df_annotations.reset_index(drop=True)

        base_kwargs.setdefault("split", holdout_role)
        super().__init__(
            df_annotations=df_annotations,
            df_images=self._derive_df_images_from_annotations(df_annotations),
            **base_kwargs,
        )

    def _derive_df_images_from_annotations(self, df_annotations: pd.DataFrame) -> pd.DataFrame:
        return (
            df_annotations[["source_id", "image_id", "local_path"]]
            .drop_duplicates(subset=["image_id"])
            .reset_index(drop=True)
        )

    def read_image(self, local_path: str, **_: Any) -> NDArray[Any]:
        with Image.open(self.root / local_path) as image:
            return np.asarray(image.convert("RGB"))
