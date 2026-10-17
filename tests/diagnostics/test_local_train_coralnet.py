"""Run-instrumentation helpers in scripts/diagnostics/local_train_coralnet.py."""

from __future__ import annotations

import importlib.util
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/diagnostics/local_train_coralnet.py"
spec = importlib.util.spec_from_file_location("local_train_coralnet", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_summarize_confusion_support_iou_and_confusers():
    # rows = target, cols = prediction; class 0 is ignore, class 3 never appears as a target.
    cm = np.array(
        [
            [0, 0, 0, 0],
            [0, 6, 3, 1],
            [0, 2, 8, 0],
            [0, 0, 0, 0],
        ]
    )
    out = runner.summarize_confusion(
        cm,
        np.array([0, 2, 1, 0]),
        {0: "bg", 1: "sand", 2: "turf", 3: "rock"},
        np.array([0, 5, 4, 0]),
    )
    sand = out["per_class"]["sand"]
    assert sand["iou"] == round(6 / (10 + 8 - 6), 4)
    assert (sand["scored_pixels"], sand["scored_points"], sand["scored_images"]) == (10, 5, 2)
    assert sand["top_confusers"] == [
        {"class": "turf", "share": 0.3},
        {"class": "rock", "share": 0.1},
    ]
    assert "rock" not in out["per_class"] and "bg" not in out["per_class"]
    assert out["miou_present"] == round((6 / 12 + 8 / 13) / 2, 4)
    assert out["pixel_accuracy"] == round(14 / 20, 4)


def test_scored_points_per_class_counts_only_scored_images():
    ds = types.SimpleNamespace(
        _ann_label_id=np.array([0, 1, 1, 2, 2, 2]),
        _ann_offsets=np.array([0, 2, 3, 6]),  # image 0: [0, 1], image 1: [1], image 2: [2, 2, 2]
        global_offset=1,
    )
    source_to_target = np.array([0, 1, 2, 1])  # global source id -> target class
    points = runner.scored_points_per_class(ds, [0, 2], source_to_target, num_classes=3)
    assert points.tolist() == [0, 4, 1]


def test_confusion_matrix_skips_ignore_and_counts_images():
    logits = torch.zeros(2, 3, 2, 2)
    logits[:, 1] = 1.0  # predict class 1 everywhere
    labels = torch.tensor([[[1, 2], [0, 0]], [[2, 2], [0, 1]]])
    meta = types.SimpleNamespace(
        device="cpu",
        model=nn.Identity(),
        _to_target_labels=lambda x: x,
        batch_predict=lambda images, target_dim: (logits, None),
    )
    cm, images_per_class = runner.confusion_matrix(meta, [(torch.zeros(2, 3, 2, 2), labels)], 3)
    assert cm[1, 1] == 2 and cm[2, 1] == 3 and cm[0].sum() == 0
    assert images_per_class.tolist() == [0, 2, 2]


def test_trainable_state_dict_keeps_only_trained_weights():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    model[0].requires_grad_(False)
    assert set(runner.trainable_state_dict(model)) == {"1.weight", "1.bias"}


def test_epoch_recorder_logs_loop_throughput_and_saves_best(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "system_stats", lambda device: {"swap_used_mb": 1.0})
    recorder = runner.EpochRecorder(torch.device("cpu"), best_path=tmp_path / "run.best.pt")
    recorder.log({"train/lr": 1e-3}, step=0)
    recorder.log(
        {
            "train/time_taken": 10.0,
            "train/samples_per_sec": 8.0,
            "train/data_loading_sec": 1.0,
            "train/forward_sec": 2.0,
            "train/backward_sec": 1.0,
        },
        step=0,
    )
    assert recorder.epochs == {0: {"train_loop_samples_per_sec": 20.0, "swap_used_mb": 1.0}}

    meta = types.SimpleNamespace(model=nn.Linear(2, 2))
    recorder.save_model_checkpoint(meta, 3, {}, is_best=False)
    assert not recorder.best_path.exists()
    recorder.save_model_checkpoint(meta, 3, {})
    saved = torch.load(recorder.best_path, weights_only=True)
    assert saved["epoch"] == 3 and set(saved["state_dict"]) == {"weight", "bias"}


def test_git_provenance_reports_sha_and_dirty_flag(tmp_path):
    def git(*cmd):
        subprocess.run(
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", *cmd],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    assert runner.git_provenance(tmp_path)["git_sha"] is None
    git("init", "-q")
    (tmp_path / "f.txt").write_text("a")
    git("add", "f.txt")
    git("commit", "-qm", "init")
    clean = runner.git_provenance(tmp_path)
    assert len(clean["git_sha"]) == 40 and clean["git_dirty"] is False
    (tmp_path / "f.txt").write_text("b")
    assert runner.git_provenance(tmp_path)["git_dirty"] is True


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [("total = 2048.00M  used = 1391.12M  free = 656.88M  (encrypted)", 1391.12), ("", None)],
)
def test_swap_used_mb_parses_sysctl(monkeypatch, stdout, expected):
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=stdout)
    )
    assert runner.swap_used_mb() == expected
