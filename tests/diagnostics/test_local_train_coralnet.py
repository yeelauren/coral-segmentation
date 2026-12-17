"""Run-instrumentation helpers in scripts/diagnostics/local_train_coralnet.py."""

from __future__ import annotations

import importlib.util
import json
import logging
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import requests
import torch
from torch import nn

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/diagnostics/local_train_coralnet.py"
spec = importlib.util.spec_from_file_location("local_train_coralnet", SCRIPT)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner  # dataclasses resolve annotations via sys.modules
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


TREE = {
    "hard coral": None,
    "acroporidae": "hard coral",
    "montipora": "acroporidae",
    "isopora": "acroporidae",
    "oculinidae": "hard coral",
    "orbicella": "oculinidae",
    "orbicella faveolata": "orbicella",
    "orbicella annularis": "orbicella",
    "macroalgae": None,
}
NAMES = {
    0: "background",
    1: "Hard coral",
    2: "Montipora",
    3: "Isopora",
    4: "Orbicella faveolata",
    5: "Orbicella annularis",
    6: "Macroalgae",
}


def test_class_root_paths_and_credit_levels():
    paths = runner.class_root_paths(NAMES, TREE)
    assert paths[4] == ["hard coral", "oculinidae", "orbicella", "orbicella faveolata"]
    genus, family, category = (runner.credit_matrix(paths, 7, d) for d in (2, 1, 0))
    assert genus[4, 5] and family[4, 5] and category[4, 5]  # same genus
    assert not genus[3, 2] and family[3, 2] and category[3, 2]  # same family only
    assert not genus[4, 1] and not family[4, 1] and category[4, 1]  # parent = category only
    assert category[1, 2] and family[1, 2]  # any hard coral counts for "hard coral"
    assert not category[4, 6]  # different category


def test_summarize_confusion_reports_found_recall_and_credit():
    cm = np.zeros((7, 7), dtype=int)
    cm[4, 4], cm[4, 5], cm[4, 1], cm[4, 6] = 2, 3, 4, 1  # O. faveolata: 10 pixels
    paths = runner.class_root_paths(NAMES, TREE)
    credit = {lvl: runner.credit_matrix(paths, 7, d) for lvl, d in runner.CREDIT_LEVELS.items()}
    out = runner.summarize_confusion(cm, np.zeros(7, int), NAMES, np.zeros(7, int), credit)
    c = out["per_class"]["Orbicella faveolata"]
    assert c["found"] and c["recall"] == 0.2
    assert c["credit"] == {"category": 0.9, "family": 0.5, "genus": 0.5}


def test_group_report_groups_by_points_with_intervals():
    rng = np.random.default_rng(0)
    per_image = np.zeros((40, 49), dtype=np.int32)
    for img in per_image:
        cm = img.reshape(7, 7)
        cm[2, 2] = rng.integers(5, 10)  # Montipora: common, always right
        cm[4, 5] = rng.integers(0, 3)  # O. faveolata: rare, never exactly right
    points = np.array([0, 0, 500, 0, 30, 0, 0])
    paths = runner.class_root_paths(NAMES, TREE)
    credit = {lvl: runner.credit_matrix(paths, 7, d) for lvl, d in runner.CREDIT_LEVELS.items()}
    report = runner.group_report(per_image, points, NAMES, paths, credit, n_boot=50)
    assert report["common"]["classes"] == ["Montipora"] and report["common"]["found"] == 1
    rare = report["rare"]
    assert rare["classes"] == ["Orbicella faveolata"] and rare["found"] == 0
    assert rare["mean_iou"] == 0 and rare["mean_credit_genus"] == 1.0
    lo, hi = report["common"]["mean_iou_ci95"]
    assert lo <= report["common"]["mean_iou"] <= hi
    assert "rare/hard coral" in report and "very_rare" not in report


def _write_root(
    root: Path, source_id: int, image_ids: list[int], colour: int, sizes: dict | None = None
) -> None:
    import pandas as pd
    from PIL import Image

    (root / "images" / f"s{source_id}").mkdir(parents=True)
    rows = []
    for image_id in image_ids:
        Image.new("RGB", (sizes or {}).get(image_id, (4, 4)), (colour, 0, 0)).save(
            root / "images" / f"s{source_id}" / f"{image_id}.jpg"
        )
        rows.append(
            {
                "source_id": source_id,
                "image_id": str(image_id),
                "row": 1,
                "col": 1,
                "coralnet_id": 7,
            }
        )
    pd.DataFrame(rows).to_parquet(root / runner.MANIFEST_NAME)


def test_local_dataset_reads_several_roots_as_one(tmp_path):
    subset, topup = tmp_path / "subset", tmp_path / "topup"
    _write_root(subset, 10, [1, 2], colour=200)
    _write_root(topup, 20, [3], colour=50)
    ds = runner.LocalCoralNetDataset(root=[subset, topup])
    assert sorted(ds.df_images["source_id"].unique().tolist()) == [10, 20]
    # Each image is read from the root that holds its source.
    assert ds.read_image(image_id="1", source_id="10")[0, 0, 0] > 150
    assert ds.read_image(image_id="3", source_id="20")[0, 0, 0] < 100


def test_local_dataset_rejects_a_source_under_two_roots(tmp_path):
    _write_root(tmp_path / "a", 10, [1], colour=0)
    _write_root(tmp_path / "b", 10, [2], colour=0)
    with pytest.raises(ValueError, match=r"sources \[10\] appear under more than one --root"):
        runner.LocalCoralNetDataset(root=[tmp_path / "a", tmp_path / "b"])


def test_as_roots_accepts_old_single_root_runs():
    assert runner.as_roots("data/x") == [Path("data/x")]
    assert runner.as_roots(["data/x", Path("data/y")]) == [Path("data/x"), Path("data/y")]
    assert runner.build_parser().parse_args(["--root", "a", "b"]).root == [Path("a"), Path("b")]


def test_source_fraction_holdout_keeps_whole_sources_apart(tmp_path):
    from mermaidseg.datasets.coralnet_local.coralnet_local_dataset import select_holdout_sources

    sizes = {10: 6, 20: 1, 30: 2, 40: 1}
    for i, (source_id, n) in enumerate(sizes.items()):
        _write_root(tmp_path / f"r{i}", source_id, list(range(source_id, source_id + n)), 0)
    roots = [tmp_path / f"r{i}" for i in range(len(sizes))]
    split = {
        role: runner.build_split(roots, role, None, None, "source-fraction", [], 0.3, None, seed=3)
        for role in ("train", "val")
    }
    val_sources = set(split["val"].df_images["source_id"])
    train_sources = set(split["train"].df_images["source_id"])
    assert val_sources and not val_sources & train_sources
    assert val_sources | train_sources == set(sizes)
    # Same choice as stable's CoralNetLocalDataset for this manifest and seed.
    import pandas as pd

    assert val_sources == select_holdout_sources(pd.Series(sizes), 0.3, 3)


def test_local_dataset_rejects_two_holdouts(tmp_path):
    _write_root(tmp_path / "a", 10, [1, 2], colour=0)
    with pytest.raises(ValueError, match="not both"):
        runner.LocalCoralNetDataset(
            root=tmp_path / "a", image_holdout=("val", 0.5), source_holdout=("val", 0.5)
        )


def test_min_image_side_drops_small_images_before_the_split(tmp_path, caplog):
    sizes = {1: (300, 400), 2: (100, 300), 3: (400, 255)}  # short sides 300, 100, 255
    _write_root(tmp_path / "r", 10, [1, 2, 3], colour=0, sizes=sizes)
    with caplog.at_level("INFO"):
        ds = runner.LocalCoralNetDataset(root=tmp_path / "r", min_image_side=256)
    assert ds.df_images["image_id"].tolist() == ["1"]
    assert "Dropping 2 images with a side under 256 px (sources {10: 2})" in caplog.text
    assert len(runner.LocalCoralNetDataset(root=tmp_path / "r").df_images) == 3


def test_min_image_side_defaults_on_in_the_cli():
    assert runner.build_parser().parse_args([]).min_image_side == runner.DEFAULT_MIN_IMAGE_SIDE


@pytest.fixture
def clean_mlflow_env(monkeypatch):
    """Unset the MLflow env vars connect_local_mlflow writes, and restore them after.

    ``delenv`` on an unset variable records nothing to undo, so set it first: otherwise the
    URI the code under test writes leaks into later tests (e.g. test_logger's unreachable-
    server scenario then finds a live local server).
    """
    for var in ("MLFLOW_TRACKING_URI", "MLFLOW_HTTP_REQUEST_MAX_RETRIES"):
        monkeypatch.setenv(var, "unset")
        monkeypatch.delenv(var)
    header_logger = logging.getLogger("mlflow.tracking.request_header.registry")
    level = header_logger.level
    yield
    header_logger.setLevel(level)


def test_parse_tags_splits_on_first_equals_and_rejects_bare_words():
    assert runner.parse_tags(["purpose=baseline", "q=a=b"]) == {"purpose": "baseline", "q": "a=b"}
    with pytest.raises(ValueError, match="key=value"):
        runner.parse_tags(["baseline"])


@pytest.mark.parametrize(
    "uri",
    ["arn:aws:sagemaker:us-east-1:000000000000:mlflow-app/x", "https://x.sagemaker.aws/mlflow"],
)
@pytest.mark.usefixtures("clean_mlflow_env")
def test_connect_local_mlflow_refuses_the_sagemaker_server(uri):
    with pytest.raises(SystemExit, match="SageMaker"):
        runner.connect_local_mlflow(uri)
    assert "MLFLOW_TRACKING_URI" not in runner.os.environ


@pytest.mark.usefixtures("clean_mlflow_env")
def test_connect_local_mlflow_fails_fast_when_server_is_down(monkeypatch):

    def down(uri):
        raise RuntimeError("Could not connect")

    monkeypatch.setattr(runner, "mlflow_connect", down)
    with pytest.raises(SystemExit, match="make mlflow-local"):
        runner.connect_local_mlflow("http://127.0.0.1:5050")


def test_run_tags_describe_data_split_and_code_and_user_tags_win():
    args = runner.build_parser().parse_args(
        ["--root", "d/subset", "d/topup", "--val-mode", "source-fraction"]
        + ["--tag", "purpose=baseline", "--tag", "split=mine", "--note", "first try"]
    )
    setup = types.SimpleNamespace(
        dataset_dict={("coralnet", "train"): [0] * 5, ("coralnet", "val"): [0] * 2},
        meta_model=types.SimpleNamespace(
            amp_device_type="mps", use_amp=True, amp_dtype=torch.bfloat16
        ),
    )
    prov = {"git_sha": "abc", "git_branch": "b", "git_dirty": False}
    tags = runner.run_tags(args, setup, prov)
    assert tags["source"] == "local" and tags["precision"] == "bfloat16"
    assert tags["data.roots"] == "subset,topup"
    assert (tags["data.train_images"], tags["data.val_images"]) == ("5", "2")
    assert tags["git.sha"] == "abc" and tags["git.dirty"] == "false"
    assert tags["purpose"] == "baseline" and tags["split"] == "mine"
    assert tags["mlflow.note.content"] == "first try"


def test_epoch_recorder_forwards_metrics_system_stats_and_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "system_stats", lambda device: {"swap_used_mb": 1.0})
    calls = []
    fake = types.SimpleNamespace(
        log=lambda d, step: calls.append(("log", step, sorted(d))),
        save_model_checkpoint=lambda m, e, metrics, is_best: calls.append(("ckpt", e, is_best)),
    )
    rec = runner.EpochRecorder("cpu", tmp_path / "w.best.pt", mlflow_logger=fake)
    rec.log({"train/miou": 0.1}, step=0)
    timing = {"train/time_taken": 2.0, "train/samples_per_sec": 4.0, "train/forward_sec": 1.0}
    rec.log(timing, step=0)
    meta = types.SimpleNamespace(model=nn.Linear(2, 2))
    rec.save_model_checkpoint(meta, 0, {"miou": 0.1}, is_best=True)
    assert calls == [
        ("log", 0, ["train/miou"]),
        ("log", 0, sorted(timing)),
        ("log", 0, ["system/swap_used_mb", "system/train_loop_samples_per_sec"]),
        ("ckpt", 0, True),
    ]
    assert (tmp_path / "w.best.pt").exists()


VM_STAT_OUT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   601727.
Pageouts:                                       100.
Swapins:                                       2000.
Swapouts:                                      3000.
"""


def test_read_vm_counters_converts_pages_to_mb(monkeypatch):
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=VM_STAT_OUT)
    )
    assert runner.read_vm_counters() == {
        "swapin": 2000 * 16384 / 1e6,
        "swapout": 3000 * 16384 / 1e6,
        "pageout": 100 * 16384 / 1e6,
    }


def test_memory_sampler_window_reports_mean_and_peak_rates(monkeypatch):
    clock = iter([0.0, 1.0, 2.0, 3.0])
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))
    readings = iter(
        [
            {"swapin": 0.0, "swapout": 0.0, "pageout": 0.0},
            {"swapin": 1.0, "swapout": 10.0, "pageout": 0.0},
            {"swapin": 2.0, "swapout": 12.0, "pageout": 0.0},
            {"swapin": 3.0, "swapout": 12.0, "pageout": 3.0},
        ]
    )
    levels = iter([1, 2, 1, 1])
    sampler = runner.MemorySampler(read=lambda: next(readings), level=lambda: next(levels))
    for _ in range(3):
        sampler.sample()  # t = 0, 1, 2; window() adds t = 3
    stats = sampler.window(since=0.5)  # starts from the last sample at or before 0.5 (t=0)
    assert stats == {
        "swapin_mb_per_s": 1.0,
        "swapout_mb_per_s": 4.0,
        "pageout_mb_per_s": 1.0,
        "peak_swapout_mb_per_s": 10.0,
        "max_pressure_level": 2.0,
    }


def test_memory_sampler_window_is_empty_without_two_samples():
    sampler = runner.MemorySampler(read=lambda: None, level=lambda: None)
    assert sampler.window(since=0.0) == {}


def test_step_memory_peaks_wraps_optimizer_step_and_resets(monkeypatch):
    live = iter([100e6, 300e6, 50e6])
    pool = iter([1e9, 2e9, 1.5e9])
    monkeypatch.setattr(runner.torch.mps, "current_allocated_memory", lambda: next(live))
    monkeypatch.setattr(runner.torch.mps, "driver_allocated_memory", lambda: next(pool))
    steps = []
    meta = types.SimpleNamespace(_optimizer_step=lambda loss: steps.append(loss) or True)
    peaks = runner.StepMemoryPeaks(meta)
    assert meta._optimizer_step("a") is True and meta._optimizer_step("b") is True
    assert steps == ["a", "b"]
    assert peaks.take() == {"peak_mps_live_mb": 300.0, "peak_mps_pool_mb": 2000.0}
    meta._optimizer_step("c")
    assert peaks.take() == {"peak_mps_live_mb": 50.0, "peak_mps_pool_mb": 1500.0}


def test_epoch_recorder_adds_sampler_window_and_step_peaks(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "system_stats", lambda device: {})
    sampler = types.SimpleNamespace(window=lambda since: {"swapout_mb_per_s": 2.0})
    peaks = types.SimpleNamespace(take=lambda: {"peak_mps_live_mb": 9.0})
    rec = runner.EpochRecorder("cpu", tmp_path / "b.pt", sampler=sampler, step_peaks=peaks)
    rec.log({"train/time_taken": 2.0, "train/samples_per_sec": 4.0, "train/forward_sec": 1.0}, 0)
    assert rec.epochs[0]["swapout_mb_per_s"] == 2.0
    assert rec.epochs[0]["peak_mps_live_mb"] == 9.0


def test_engine_flag_defaults_to_legacy():
    assert runner.build_parser().parse_args([]).engine == "legacy"
    assert runner.build_parser().parse_args(["--engine", "lightning"]).engine == "lightning"


def test_run_tags_record_the_engine():
    args = runner.build_parser().parse_args(["--engine", "lightning"])
    setup = types.SimpleNamespace(
        dataset_dict={("coralnet", "train"): [0], ("coralnet", "val"): [0]},
        meta_model=types.SimpleNamespace(amp_device_type="cpu", use_amp=False, amp_dtype=None),
    )
    prov = {"git_sha": "abc", "git_branch": "b", "git_dirty": False}
    assert runner.run_tags(args, setup, prov)["engine"] == "lightning"


def test_local_run_recorder_matches_epoch_recorder(tmp_path, monkeypatch):
    from mermaidseg.model.callbacks import EpochTiming

    monkeypatch.setattr(runner, "system_stats", lambda device: {"swap_used_mb": 1.0})
    live = iter([300e6, 300e6])
    pool = iter([2e9, 2e9])
    monkeypatch.setattr(runner.torch.mps, "current_allocated_memory", lambda: next(live))
    monkeypatch.setattr(runner.torch.mps, "driver_allocated_memory", lambda: next(pool))
    sampler = types.SimpleNamespace(window=lambda since: {"swapout_mb_per_s": 2.0})
    timing = {
        "train/data_loading_sec": 1.0,
        "train/forward_sec": 2.0,
        "train/backward_sec": 1.0,
        "validation/time_taken": 3.0,
        "train/time_taken": 10.0,
        "train/samples_per_sec": 8.0,
        "train/data_loading_pct": 10.0,
    }
    device = torch.device("mps")

    def fake_logger(calls):
        return types.SimpleNamespace(
            log=lambda d, step: calls.append((step, d)),
            save_model_checkpoint=lambda *a, **k: None,
        )

    legacy_calls: list = []
    meta = types.SimpleNamespace(_optimizer_step=lambda loss: True, model=nn.Linear(2, 2))
    legacy = runner.EpochRecorder(
        device,
        tmp_path / "legacy.best.pt",
        mlflow_logger=fake_logger(legacy_calls),
        sampler=sampler,
        step_peaks=runner.StepMemoryPeaks(meta),
    )
    meta._optimizer_step("loss")
    legacy.log(timing, step=0)

    lightning_calls: list = []
    recorder = runner.LocalRunRecorder(
        device, tmp_path / "lightning.best.pt", logger=fake_logger(lightning_calls), sampler=sampler
    )
    epoch_timing = EpochTiming()
    epoch_timing.last_epoch = dict(timing)
    trainer = types.SimpleNamespace(callbacks=[epoch_timing], sanity_checking=False)
    record = types.SimpleNamespace(epoch=0, is_best=False)
    module = types.SimpleNamespace(
        last_record=record, meta_model=types.SimpleNamespace(model=nn.Linear(2, 2))
    )
    recorder.setup(trainer, module, stage="fit")
    recorder.on_before_backward(trainer, module, torch.tensor(1.0))
    recorder.on_train_batch_end(trainer, module, None, None, 0)
    recorder.on_validation_end(trainer, module)

    assert recorder.epochs == legacy.epochs
    assert recorder.epochs[0]["train_loop_samples_per_sec"] == 20.0
    assert recorder.epochs[0]["peak_mps_live_mb"] == 300.0
    # EpochRecorder also forwards train_model's metrics; the recorder logs system/* only
    # (EpochReporter logs the metrics on this engine).
    legacy_system = [(s, d) for s, d in legacy_calls if any(k.startswith("system/") for k in d)]
    assert legacy_system and lightning_calls == legacy_system
    # Not a new best: no weights written.
    assert not (tmp_path / "lightning.best.pt").exists()


def test_local_run_recorder_writes_best_pt_and_needs_epoch_timing(tmp_path, monkeypatch):
    from mermaidseg.model.callbacks import EpochTiming

    monkeypatch.setattr(runner, "system_stats", lambda device: {})
    recorder = runner.LocalRunRecorder(torch.device("cpu"), tmp_path / "w.best.pt", None, None)
    with pytest.raises(RuntimeError, match="EpochTiming"):
        recorder.setup(types.SimpleNamespace(callbacks=[]), None, stage="fit")

    timing = EpochTiming()
    timing.last_epoch = {"train/time_taken": 2.0, "train/samples_per_sec": 4.0}
    trainer = types.SimpleNamespace(callbacks=[timing], sanity_checking=False)
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    model[0].requires_grad_(False)
    module = types.SimpleNamespace(
        last_record=types.SimpleNamespace(epoch=3, is_best=True),
        meta_model=types.SimpleNamespace(model=model),
    )
    recorder.setup(trainer, module, stage="fit")
    recorder.on_validation_end(trainer, module)
    saved = torch.load(tmp_path / "w.best.pt", weights_only=True)
    assert saved["epoch"] == 3 and set(saved["state_dict"]) == {"1.weight", "1.bias"}
    # No train-loop timing keys: loop throughput is NaN, as EpochRecorder reports it.
    assert np.isnan(recorder.epochs[3]["train_loop_samples_per_sec"])


@pytest.mark.smoke
# On MPS the final eval also checks the model is back on the device after fit(), whose
# Trainer teardown moves it to the CPU.
@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.mps)])
def test_lightning_engine_writes_best_pt_in_legacy_format(
    tmp_path, monkeypatch, mock_dinov3_encoder, device
):
    import mermaidseg.model.models
    from mermaidseg.dataset_reconciliation import registry

    def no_network(*args, **kwargs):
        raise AssertionError(f"unexpected network call: {args[1:3]}")

    monkeypatch.setattr(requests.sessions.Session, "request", no_network)
    monkeypatch.setitem(registry._REMOTE_FETCHERS, "coralnet", lambda: {"7": "Sand"})
    mock_dinov3_encoder(mermaidseg.model.models)

    # Source 10 trains, source 20 is the val holdout; the cached hierarchy avoids the API.
    train_root, val_root = tmp_path / "train", tmp_path / "val"
    sizes = dict.fromkeys(range(1, 7), (32, 32))
    _write_root(train_root, 10, [1, 2, 3, 4], colour=200, sizes=sizes)
    _write_root(val_root, 20, [5, 6], colour=50, sizes=sizes)
    (train_root / "benthic_hierarchy.json").write_text(json.dumps({"Sand": None}))
    out = tmp_path / "runs"
    monkeypatch.setattr(
        sys,
        "argv",
        ["local_train_coralnet.py", "--root", str(train_root), str(val_root)]
        + ["--val-mode", "source", "--val-sources", "20", "--min-image-side", "0"]
        + ["--engine", "lightning", "--epochs", "2", "--iters-per-epoch", "2"]
        + ["--val-iters", "1", "--batch-size", "2", "--device", device, "--no-mlflow"]
        + ["--out", str(out)],
    )

    runner.main()

    (best,) = out.glob("*.best.pt")
    saved = torch.load(best, weights_only=True)
    assert set(saved) == {"epoch", "state_dict"} and saved["state_dict"]
    assert all(k.startswith("head.") for k in saved["state_dict"])
    (results_json,) = out.glob("local-coralnet-*.json")
    payload = json.loads(results_json.read_text())
    assert payload["args"]["engine"] == "lightning"
    assert set(payload["results"]) == {"0", "1"}
    assert "validation_metrics" in payload["results"]["0"]
    assert set(payload["epoch_system_stats"]) == {"0", "1"}
    assert "train_loop_samples_per_sec" in payload["epoch_system_stats"]["0"]


def test_early_stopping_is_on_by_default_and_can_be_switched_off():
    parser = runner.build_parser()
    defaults = parser.parse_args([])
    assert (defaults.early_stopping, defaults.early_stopping_patience) == (True, 4)
    assert defaults.early_stopping_min_delta == 0.0
    assert parser.parse_args(["--no-early-stopping"]).early_stopping is False


def test_hierarchy_override_reroutes_a_label_and_leaves_the_input_alone():
    hierarchy = {"Tape": "Other", "Other": None, "Sand": "Bare substrate"}
    patched = runner.apply_hierarchy_overrides(hierarchy, ["Tape = Transect tools"])
    assert patched["tape"] == "transect tools"
    assert patched["sand"] == "bare substrate"
    assert hierarchy["Tape"] == "Other"


@pytest.mark.parametrize("bad", ["tape", "=transect tools", "tape="])
def test_hierarchy_override_rejects_a_malformed_item(bad):
    with pytest.raises(ValueError, match="LABEL=PARENT"):
        runner.apply_hierarchy_overrides({"tape": "other"}, [bad])


def test_override_parent_without_an_output_is_added_once():
    added = runner.classes_added_by_overrides(
        ["tape=Transect tools", "quadrat = transect tools", "xeniidae=soft coral", "x=not a class"],
        ["Transect tools", "Soft coral", "Sand"],
        {"soft coral": 1, "sand": 2},
    )
    assert added == ["transect tools"]


@pytest.mark.parametrize("item", ["tape=tape", "other=tape"])
def test_hierarchy_override_rejects_a_loop(item):
    with pytest.raises(ValueError, match="loop"):
        runner.apply_hierarchy_overrides({"tape": "other", "other": None}, [item])


def test_check_saved_weights_requires_exactly_the_trainable_tensors():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    for parameter in model[0].parameters():
        parameter.requires_grad = False
    full = runner.trainable_state_dict(model)
    runner.check_saved_weights(full, model)
    with pytest.raises(SystemExit, match="missing"):
        runner.check_saved_weights({"1.weight": full["1.weight"]}, model)
    with pytest.raises(SystemExit, match="not in the model"):
        runner.check_saved_weights({**full, "0.weight": model[0].weight}, model)


def test_hierarchy_override_needs_a_hierarchy():
    with pytest.raises(ValueError, match="benthic_hierarchy"):
        runner.apply_hierarchy_overrides(None, ["tape=transect tools"])


def test_results_from_log_reads_finished_epochs_only(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(
        "INFO mermaidseg.model.callbacks: EPOCH: 0\n"
        "INFO mermaidseg.model.callbacks: LOSS train 1.5\n"
        "INFO mermaidseg.model.callbacks: TRAIN METRICS: accuracy=0.4 miou=0.2\n"
        "  iou_per_class (2/3 non-zero, others 0): sand 0.5\n"
        "INFO mermaidseg.model.callbacks: LOSS valid 1.7\n"
        "INFO mermaidseg.model.callbacks: VALID METRICS: accuracy=0.3 miou=0.1 "
        "ancestor_accuracy/hard coral=0.7 loss/classification=1.7\n"
        "INFO mermaidseg.model.callbacks: EPOCH: 1\n"
        "INFO mermaidseg.model.callbacks: LOSS train 1.2\n"
    )
    results = runner.results_from_log(log)
    assert list(results) == [0]
    assert results[0]["loss"] == {"train/loss": 1.5, "validation/loss": 1.7}
    assert results[0]["train_metrics"] == {"accuracy": 0.4, "miou": 0.2}
    assert results[0]["validation_metrics"] == {
        "accuracy": 0.3,
        "miou": 0.1,
        "ancestor_accuracy/hard coral": 0.7,
        "loss/classification": 1.7,
    }
