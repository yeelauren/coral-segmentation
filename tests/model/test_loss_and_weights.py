"""Tests for class-weight helpers and the class-weighted focal loss."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from mermaidseg.model.class_weights import (
    build_target_name_map,
    build_weight_artifact,
    count_mask_labels,
    counts_from_label_series,
    inverse_frequency_weights,
    load_class_weight_tensor,
    save_weight_artifact,
    sqrt_inverse_frequency_weights,
)
from mermaidseg.model.loss import ClassWeightedFocalLoss


class TestClassWeights:
    def test_zeros_ignore_and_upweights_rare(self):
        counts = np.array([1000, 1000, 10], dtype=np.float64)
        weights = inverse_frequency_weights(counts, ignore_index=0)
        assert weights[0] == 0.0
        assert weights[2] > weights[1]

    def test_clips_extreme_ratio(self):
        # 20 common classes (count 1000) + 1 rare class (count 1). Uncapped
        # inverse-frequency, mean-normalized, would put the rare class's weight at
        # ~20.6 (>> max_ratio); the clip must bring it down to exactly max_ratio.
        counts = np.array([1000, *([1000] * 20), 1], dtype=np.float64)
        weights = inverse_frequency_weights(counts, ignore_index=0, max_ratio=10.0)
        active = weights[1:]
        assert active.max() == 10.0
        assert active.min() > 0

    def test_counts_from_label_series(self):
        series = pd.Series(["Acropora", "Porites", "Acropora", "unknown"])
        name_to_target = {"Acropora": 1, "Porites": 2}
        counts = counts_from_label_series(series, name_to_target, num_classes=3)
        assert counts.tolist() == [1, 2, 1]

    def test_artifact_roundtrip(self, tmp_path: Path):
        class_subset = ["Acropora", "Porites"]
        target_name_to_id = build_target_name_map(class_subset)
        target_id2label = {i: n for n, i in target_name_to_id.items()}
        counts = np.array([5, 100, 10], dtype=np.int64)
        artifact = build_weight_artifact(
            counts=counts,
            target_id2label=target_id2label,
            class_subset=class_subset,
            max_ratio=10.0,
        )
        path = save_weight_artifact(artifact, tmp_path / "weights.json")
        loaded = load_class_weight_tensor(path)
        assert loaded.shape == (3,)
        assert loaded[0].item() == 0.0
        assert "mapping_hash" in json.loads(path.read_text())


class TestSqrtInverseFrequencyWeights:
    def test_matches_original_recipe_when_nothing_ignored(self):
        # Original calculate_weights: 1 / sqrt(count + const), divided by the mean of all classes.
        counts = np.array([5_000_000, 100_000, 10], dtype=np.float64)
        raw = 1.0 / np.sqrt(counts + 2_000_000)
        weights = sqrt_inverse_frequency_weights(counts, ignore_index=-1)
        np.testing.assert_allclose(weights, raw / raw.mean())

    def test_zeros_ignore_and_normalizes_active_classes(self):
        counts = np.array([10, 1_000_000, 10], dtype=np.float64)
        weights = sqrt_inverse_frequency_weights(counts, ignore_index=0)
        assert weights[0] == 0.0
        assert weights[1:].mean() == pytest.approx(1.0)
        assert weights[2] > weights[1]

    def test_gentler_than_inverse_frequency(self):
        counts = np.array([0, 10_000_000, 1_000], dtype=np.float64)
        sqrt_w = sqrt_inverse_frequency_weights(counts, ignore_index=0)
        inv_w = inverse_frequency_weights(counts, ignore_index=0)
        assert sqrt_w[2] / sqrt_w[1] < inv_w[2] / inv_w[1]


class _MaskDataset:
    """Minimal stand-in for a registry-attached dataset: items are ``(image, mask)``
    with masks already in global source-id space; ``None`` items mimic load failures."""

    def __init__(self, masks):
        self.masks = masks

    def __len__(self):
        return len(self.masks)

    def __getitem__(self, idx):
        mask = self.masks[idx]
        return (None, None) if mask is None else (np.zeros((3, 2, 2)), mask)


class TestCountMaskLabels:
    def test_maps_global_source_ids_to_target_counts(self):
        # Global source ids 1, 2 -> target 1; id 3 -> target 2; 0 stays background.
        source_to_target = torch.tensor([0, 1, 1, 2])
        masks = [np.array([[0, 1], [2, 3]]), torch.tensor([[3, 3], [0, 0]])]
        counts = count_mask_labels(_MaskDataset(masks), source_to_target, num_classes=3)
        assert counts.tolist() == [3, 2, 3]

    def test_skips_failed_items(self):
        source_to_target = torch.tensor([0, 1])
        masks = [None, np.array([[1, 1], [0, 1]])]
        counts = count_mask_labels(_MaskDataset(masks), source_to_target, num_classes=2)
        assert counts.tolist() == [1, 3]

    def test_counts_feed_inverse_frequency_weights(self):
        source_to_target = torch.tensor([0, 1, 2])
        masks = [np.array([[1, 1], [1, 2]])]
        counts = count_mask_labels(_MaskDataset(masks), source_to_target, num_classes=3)
        weights = inverse_frequency_weights(counts, ignore_index=0)
        assert weights[0] == 0.0
        assert weights[2] > weights[1]


class TestClassWeightedFocalLoss:
    def test_shapes_ignore_and_finite_grads(self):
        loss_fn = ClassWeightedFocalLoss(
            ignore_index=0,
            gamma=2.0,
            damping_denominator=1.0,
            weight=[0.0, 1.0, 2.0],
        )
        outputs = torch.randn(2, 3, 8, 8, requires_grad=True)
        labels = torch.randint(0, 3, (2, 8, 8))
        loss, comps = loss_fn(outputs, labels)
        assert torch.isfinite(loss)
        assert "classification" in comps
        loss.backward()
        assert outputs.grad is not None

    def test_all_ignore_returns_zero(self):
        loss_fn = ClassWeightedFocalLoss(ignore_index=0, gamma=2.0)
        outputs = torch.randn(1, 3, 4, 4, requires_grad=True)
        labels = torch.zeros(1, 4, 4, dtype=torch.long)
        loss, comps = loss_fn(outputs, labels)
        assert loss.item() == 0.0
        assert comps["classification"] == 0.0

    def test_weight_path_loads(self, tmp_path: Path):
        artifact = {
            "weights": [0.0, 1.0, 3.0],
            "schema_version": 2,
        }
        path = tmp_path / "w.json"
        path.write_text(json.dumps(artifact))
        loss_fn = ClassWeightedFocalLoss(weight_path=str(path), gamma=2.0)
        assert loss_fn.weight is not None
        assert loss_fn.weight[2].item() == 3.0
