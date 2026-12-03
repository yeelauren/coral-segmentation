"""Helpers in scripts/diagnostics/render_predictions.py and the visualization
palettes."""

from __future__ import annotations

import importlib.util
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from mermaidseg.visualization import (
    CATEGORY_COLORS,
    UNKNOWN_CATEGORY_COLOR,
    category_palette,
    class_palette,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/diagnostics/render_predictions.py"
spec = importlib.util.spec_from_file_location("render_predictions", SCRIPT)
render = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = render
spec.loader.exec_module(render)

NAMES = {0: "background", 1: "acropora", 2: "montipora", 3: "sand", 4: "porites"}
PATHS = {
    1: ["hard coral", "acroporidae", "acropora"],
    2: ["hard coral", "acroporidae", "montipora"],
    3: ["sand"],
    4: ["hard coral", "poritidae", "porites"],
}


def credit(depth: int) -> np.ndarray:
    m = np.zeros((5, 5), dtype=bool)
    for i, pi in PATHS.items():
        d = min(depth, len(pi) - 1)
        for j, pj in PATHS.items():
            m[i, j] = len(pj) > d and pj[d] == pi[d]
    return m


def test_to_grid_scales_each_axis_of_a_squashed_photo():
    rows, cols = np.array([0, 1535, 767]), np.array([0, 2047, 1023])
    r, c = render.to_grid(rows, cols, height=1536, width=2048)
    assert r.tolist() == [0, 511, 255] and c.tolist() == [0, 511, 255]
    r, _ = render.to_grid(np.array([5000]), np.array([0]), 1536, 2048)
    assert r.tolist() == [511]  # out of bounds clips instead of wrapping


def test_wilson_lower_bound():
    assert render.wilson_lower_bound(0, 0) == 0.0
    assert render.wilson_lower_bound(5, 5) < 1.0
    assert render.wilson_lower_bound(5, 10) == pytest.approx(0.2366, abs=1e-3)
    assert render.wilson_lower_bound(50, 100) > render.wilson_lower_bound(5, 10)


def test_joined_is_delimited_and_sorted():
    assert render.joined({"porites", "acropora"}) == "|acropora|porites|"
    assert render.joined(set()) == "|"


def test_correctness_levels_and_unmapped():
    gt = np.array([1, 1, 1, 0])
    pred = np.array([1, 2, 3, 1])
    levels = render.correctness(gt, pred, credit(1) | credit(0))
    assert levels.tolist() == ["exact", "partial", "wrong", ""]


def test_image_fields_scores_mapped_points_only():
    gt = np.array([1, 1, 4, 3, 0])
    preds = {"a": np.array([1, 2, 4, 3, 1]), "b": np.array([1, 1, 3, 3, 1])}
    f = render.image_fields(
        gt, preds, NAMES, PATHS, credit(1), credit(0), rare={4}, very_rare=set()
    )
    assert (f["n_points"], f["n_points_scored"], f["n_unmapped"]) == (5, 4, 1)
    assert f["classes"] == "|acropora|porites|sand|" and f["rare_classes"] == "|porites|"
    assert f["acc_a"] == 0.75 and f["acc_b"] == 0.75
    assert f["acc_hc_a"] == round(2 / 3, 4) and f["acc_family_a"] == 1.0
    assert f["top_confusion_a"] == "acropora → montipora (1)"
    assert f["a_right_b_wrong"] == 1 and f["b_right_a_wrong"] == 1
    assert f["n_models_disagree"] == 2 and f["rare_hits_a"] == 1 and f["rare_hits_b"] == 0


def _run(**overrides):
    args = {
        "val_mode": "images",
        "val_fraction": 0.15,
        "val_sources": [5086],
        "seed": 0,
        "max_val_images": None,
        "root": "/data/x",
        "config_data": "c.yaml",
    }
    return {"args": {**args, **overrides}, "target_id2label": {"0": "background", "1": "a"}}


def test_check_comparable_rejects_a_different_split():
    render.check_comparable({"a": _run(), "b": _run(val_iters=999)})  # sample size is irrelevant
    with pytest.raises(SystemExit):
        render.check_comparable({"a": _run(), "b": _run(seed=1)})


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(2, 2)
        self.backbone.requires_grad_(False)
        self.lora_B = nn.Linear(2, 2, bias=False)
        self.head = nn.Linear(2, 2)


def _save(tmp_path, state):
    path = tmp_path / "w.final.pt"
    torch.save({"epoch": 0, "state_dict": state}, path)
    return path


def test_load_trainable_weights_accepts_a_good_checkpoint(tmp_path):
    src = _Toy()
    state = {k: v for k, v in src.state_dict().items() if not k.startswith("backbone")}
    dst = _Toy()
    render.load_trainable_weights(dst, _save(tmp_path, state))
    assert torch.equal(dst.head.weight, src.head.weight)


@pytest.mark.parametrize("problem", ["missing", "extra", "zero_adapter"])
def test_load_trainable_weights_rejects_bad_checkpoints(tmp_path, problem):
    state = {k: v for k, v in _Toy().state_dict().items() if not k.startswith("backbone")}
    if problem == "missing":
        state.pop("head.bias")
    elif problem == "extra":
        state["not_a_param"] = torch.zeros(1)
    else:
        state["lora_B.weight"] = torch.zeros(2, 2)
    with pytest.raises(RuntimeError):
        render.load_trainable_weights(_Toy(), _save(tmp_path, state))


def test_predict_fails_loudly_on_a_failed_image():
    class Data:
        def __getitem__(self, i):
            return (None, None) if i == 2 else (np.zeros((3, 4, 4), np.float32), np.zeros((4, 4)))

    meta = types.SimpleNamespace(
        model=nn.Identity(),
        num_classes=3,
        device="cpu",
        _to_target_labels=lambda x: x,
        batch_predict=lambda images: (torch.zeros(len(images), 3, 4, 4), None),
    )
    with pytest.raises(RuntimeError, match=r"\[2\]"):
        render.predict(meta, Data(), [0, 1, 2, 3], batch_size=2)
    maps, cms = render.predict(meta, Data(), [0, 1, 3], batch_size=2)
    assert sorted(maps) == [0, 1, 3] and maps[3].shape == (4, 4)


def test_reproduction_indices_and_check():
    run = {"_stamp": "x", "args": {"val_iters": 2, "batch_size": 3, "seed": 0}, "final_eval": {}}
    idx = render.reproduction_indices(run, 20)
    assert len(idx) == 6 and idx == sorted(idx)
    run["final_eval"]["scope"] = {}
    assert render.reproduction_indices(run, 20) == list(range(20))
    cm = np.array([[0, 0, 0], [0, 8, 2], [0, 1, 9]])
    run["final_eval"]["autocast"] = {"confusion_matrix": cm.tolist()}
    assert render.check_reproduction(run, cm)["max_cell_change_share"] == 0
    with pytest.raises(RuntimeError):
        render.check_reproduction(run, np.array([[0, 0, 0], [0, 2, 8], [0, 9, 1]]))


def test_label_config_and_keypoints():
    xml = render.label_config(["lora", "focal"], {"acropora": "#ff0000", "sand": "#eeddaa"})
    root = ET.fromstring(xml)
    images = [el.get("name") for el in root.iter("Image")]
    assert images == [
        "gt",
        "lora_class",
        "lora_category",
        "focal_class",
        "focal_category",
        "composite",
    ]
    assert [el.get("value") for el in root.iter("Label")] == ["acropora", "sand"]
    pred = render.keypoint_prediction(
        np.array([0, 99]), np.array([199, 0]), np.array([1, 0]), NAMES, height=100, width=200
    )
    (point,) = pred["result"]  # unmapped point skipped
    assert point["value"]["x"] == pytest.approx(99.75) and point["value"]["keypointlabels"] == [
        "acropora"
    ]


def test_palettes_cover_categories_and_separate_coral_families():
    cat = category_palette(PATHS, 5)
    assert (
        tuple(cat[3]) == CATEGORY_COLORS["sand"] and tuple(cat[1]) == CATEGORY_COLORS["hard coral"]
    )
    assert tuple(category_palette({1: ["mystery"]}, 2)[1]) == UNKNOWN_CATEGORY_COLOR
    cls = class_palette(PATHS, 5)
    assert len({tuple(c) for c in cls[1:]}) == 4  # all distinct
    assert tuple(cls[1]) != tuple(cls[4])  # different families differ


def test_run_args_replays_runs_saved_before_the_size_filter_unfiltered():
    old = {"args": {"root": "data/x", "out": "data/runs"}}
    assert render.run_args(old).min_image_side == 0
    new = {"args": {"root": ["data/x"], "out": "data/runs", "min_image_side": 256}}
    assert render.run_args(new).min_image_side == 256
