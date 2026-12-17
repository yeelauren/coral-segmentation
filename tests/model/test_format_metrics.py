"""Readable metric log lines from mermaidseg.model.callbacks.format_metrics."""

import numpy as np
import torch

from mermaidseg.model.callbacks import format_metrics


def test_format_metrics_names_nonzero_classes_best_first():
    out = format_metrics(
        {
            "miou": np.float32(0.25),
            "accuracy": 0.5,
            "iou_per_class": np.array([0.0, 0.1, 0.0, 0.6]),
            "f1_per_class": torch.tensor([0.0, 0.0, 0.0, 0.0]),
        },
        {0: "ignore", 1: "Sand", 2: "Turf", 3: "Porites"},
    )
    scalars, iou, f1 = out.splitlines()
    assert scalars == "miou=0.2500 accuracy=0.5000"
    assert iou == "  iou_per_class (2/4 non-zero, others 0): Porites 0.600, Sand 0.100"
    assert f1 == "  f1_per_class (0/4 non-zero, others 0): -"


def test_format_metrics_falls_back_to_class_index_without_names():
    out = format_metrics({"iou_per_class": np.array([0.0, 0.3])})
    assert out.splitlines()[-1] == "  iou_per_class (1/2 non-zero, others 0): 1 0.300"
