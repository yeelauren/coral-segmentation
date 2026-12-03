"""Tests for CoralNetLocalDataset: the offline CoralNet subset read from local files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mermaidseg.dataset_reconciliation import SourceLabelRegistry
from mermaidseg.dataset_reconciliation.concepts import initialize_benthic_hierarchy
from mermaidseg.datasets import DATASET_REGISTRY
from mermaidseg.datasets.coralnet_local import CoralNetLocalDataset

IMAGE_SIZE = 32


def _write_subset(root: Path, sources: dict[int, int]) -> Path:
    """Write a tiny subset: ``sources`` maps source_id -> number of images."""
    rows = []
    for source_id, n_images in sources.items():
        for i in range(n_images):
            image_id = f"{source_id}{i:03d}"
            local_path = f"images/s{source_id}/{image_id}.jpg"
            (root / local_path).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(10, 20, 30)).save(root / local_path)
            for row, col, label in [(2, 3, "Sand"), (10, 12, "Acropora")]:
                rows.append(
                    {
                        "source_id": source_id,
                        "image_id": image_id,
                        "row": row,
                        "col": col,
                        "mermaid_label": label,
                        "local_path": local_path,
                    }
                )
    pd.DataFrame(rows).to_parquet(root / "subset_manifest.parquet")
    return root


@pytest.fixture
def subset(tmp_path: Path) -> Path:
    return _write_subset(tmp_path, {1: 4, 2: 4, 3: 4, 4: 4, 5: 4})


def test_registered_for_experiment():
    assert DATASET_REGISTRY["coralnet_local"] is CoralNetLocalDataset


def test_item_is_image_and_point_mask(subset):
    ds = CoralNetLocalDataset(root=str(subset))
    image, mask = ds[0]
    assert image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert mask.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert ds.source_id2name == {1: "Acropora", 2: "Sand"}
    assert mask[2, 3] == ds.source_name2id["Sand"]
    assert mask[10, 12] == ds.source_name2id["Acropora"]
    assert (mask > 0).sum() == 2  # no padding -> single pixels


def test_root_falls_back_to_env(subset, monkeypatch):
    monkeypatch.setenv("MERMAIDSEG_CORALNET_LOCAL_DIR", str(subset))
    assert len(CoralNetLocalDataset()) == 20


def test_missing_root_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="subset_manifest.parquet"):
        CoralNetLocalDataset(root=str(tmp_path / "nowhere"))


def test_holdout_splits_by_source_and_is_disjoint(subset):
    kwargs = {"root": str(subset), "holdout_fraction": 0.2, "holdout_seed": 7}
    train = CoralNetLocalDataset(holdout_role="train", **kwargs)
    val = CoralNetLocalDataset(holdout_role="val", **kwargs)
    train_sources = set(train.df_images["source_id"])
    val_sources = set(val.df_images["source_id"])
    assert train_sources.isdisjoint(val_sources)
    assert train_sources | val_sources == {1, 2, 3, 4, 5}
    assert len(val) == 4  # one whole source of the five holds 20% of images
    assert len(train) + len(val) == 20


def test_holdout_is_deterministic_per_seed(subset):
    def val_sources(seed: int) -> set[int]:
        ds = CoralNetLocalDataset(
            root=str(subset), holdout_fraction=0.4, holdout_seed=seed, holdout_role="val"
        )
        return set(ds.df_images["source_id"])

    assert val_sources(1) == val_sources(1)
    assert any(val_sources(seed) != val_sources(1) for seed in range(2, 12))


def test_bad_holdout_role_rejected(subset):
    with pytest.raises(ValueError, match="holdout_role"):
        CoralNetLocalDataset(root=str(subset), holdout_role="test")


def test_class_subset_keeps_local_paths(subset):
    ds = CoralNetLocalDataset(root=str(subset), class_subset=["Sand"])
    assert ds.source_id2name == {1: "Sand"}
    image, mask = ds[0]  # read_image still finds the file after re-deriving df_images
    assert image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert set(np.unique(mask)) == {0, 1}


def test_registry_maps_labels_by_name_without_network(subset):
    ds = CoralNetLocalDataset(root=str(subset))
    registry = SourceLabelRegistry([ds], fetch_remote=False)
    assert registry.target_id2label == {1: "acropora", 2: "sand"}
    assert registry.source_to_target.tolist() == [0, 1, 2]


def test_benthic_hierarchy_reads_cached_json(tmp_path, monkeypatch):
    path = tmp_path / "hierarchy.json"
    path.write_text(json.dumps({"Acropora": "Hard coral", "Hard coral": None}))
    monkeypatch.setenv("MERMAIDSEG_BENTHIC_HIERARCHY_PATH", str(path))

    def no_network(*args, **kwargs):
        raise AssertionError("must not call the MERMAID API when a cached hierarchy is set")

    monkeypatch.setattr("mermaidseg.dataset_reconciliation.concepts.requests.get", no_network)
    assert initialize_benthic_hierarchy() == {"acropora": "hard coral", "hard coral": None}


def test_holdout_skips_a_source_that_would_overshoot(tmp_path):
    """A dominant source (60% of images) must not land in val for a 20% target."""
    root = _write_subset(tmp_path, {1: 12, 2: 2, 3: 2, 4: 2, 5: 2})
    for seed in range(10):
        val = CoralNetLocalDataset(
            root=str(root), holdout_fraction=0.2, holdout_seed=seed, holdout_role="val"
        )
        assert 1 not in set(val.df_images["source_id"]), f"seed {seed}"
        assert len(val) == 4  # two of the 2-image sources hit the 20% target exactly


def test_cached_hierarchy_must_be_a_mapping(tmp_path, monkeypatch):
    path = tmp_path / "hierarchy.json"
    path.write_text(json.dumps(["acropora"]))
    monkeypatch.setenv("MERMAIDSEG_BENTHIC_HIERARCHY_PATH", str(path))
    with pytest.raises(ValueError, match="JSON object"):
        initialize_benthic_hierarchy()
