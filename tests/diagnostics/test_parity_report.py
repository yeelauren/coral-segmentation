"""scripts/diagnostics/parity_report.py: load results JSONs and judge engine parity."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/diagnostics/parity_report.py"
spec = importlib.util.spec_from_file_location("parity_report", SCRIPT)
parity = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = parity
spec.loader.exec_module(parity)

TODO_BAND = pytest.mark.xfail(strict=True, reason="TODO(Lauren): implement band_verdict")


def _write_run(
    path: Path, *, engine: str | None, tag: list[str], seed: int = 0, epochs: int = 3
) -> None:
    args = {
        "seed": 0,
        "train_seed": seed,
        "config_training": "configs/training_config_dinov3_linear.yaml",
        "config_model": "configs/model_config_dinov3_base.yaml",
        "epochs": epochs,
        "iters_per_epoch": 20,
        "batch_size": 8,
        "tag": tag,
    }
    if engine is not None:
        args["engine"] = engine

    def epoch(miou: float, loss: float) -> dict:
        metrics = {"accuracy": 0.9, "miou": miou, "miou_weighted": 0.6}
        return {
            "train_metrics": metrics,
            "validation_metrics": {**metrics, "mean_tree_distance": 1.5},
            "loss": {"train/loss": loss},
        }

    results = {"0": epoch(0.1, 4.0), "1": epoch(0.2, 2.0), "2": epoch(0.3, 1.0)}
    path.write_text(json.dumps({"args": args, "results": results}))


@TODO_BAND
def test_band_verdict_inside():
    assert parity.band_verdict([0.10, 0.104, 0.099], [0.101, 0.102, 0.100])


@TODO_BAND
def test_band_verdict_widened_edge():
    legacy = [0.10, 0.104, 0.099]
    assert parity.band_verdict(legacy, [0.1055])
    assert not parity.band_verdict(legacy, [0.107])


@TODO_BAND
def test_band_verdict_zero_range():
    assert parity.band_verdict([0.1, 0.1, 0.1], [0.1])
    assert not parity.band_verdict([0.1, 0.1, 0.1], [0.1001])


def test_load_runs_groups_by_engine(tmp_path):
    _write_run(tmp_path / "a.json", engine="legacy", tag=["parity=lin"])
    _write_run(tmp_path / "b.json", engine="lightning", tag=["parity=lin"])
    df = parity.load_runs(tmp_path, "parity")
    assert sorted(df["engine"]) == ["legacy", "lightning"]
    assert len(df) == 2
    row = df.iloc[0]
    assert row["final_miou"] == pytest.approx(0.3)
    assert row["final_accuracy"] == pytest.approx(0.9)
    assert row["final_miou_weighted"] == pytest.approx(0.6)
    assert row["late_train_loss"] == pytest.approx(1.5)
    assert row["final_tree_distance"] == pytest.approx(1.5)
    assert set(df["group"]) == {"lin"}


def test_load_runs_missing_engine_is_legacy_and_filters_by_tag_key(tmp_path):
    _write_run(tmp_path / "a.json", engine=None, tag=["parity=lora"])
    _write_run(tmp_path / "b.json", engine="lightning", tag=["recipe=short"])
    _write_run(tmp_path / "c.json", engine="lightning", tag=["parity2=x"])
    (tmp_path / "notes.json").write_text("{}")
    df = parity.load_runs(tmp_path, "parity")
    assert list(df["engine"]) == ["legacy"]
    assert list(df["group"]) == ["lora"]


def test_load_runs_without_tree_distance_gives_nan(tmp_path):
    p = tmp_path / "a.json"
    _write_run(p, engine="legacy", tag=["parity=lin"])
    d = json.loads(p.read_text())
    for e in d["results"].values():
        del e["validation_metrics"]["mean_tree_distance"]
    p.write_text(json.dumps(d))
    df = parity.load_runs(tmp_path, "parity")
    assert math.isnan(df.iloc[0]["final_tree_distance"])


def test_load_runs_sorts_epochs_numerically(tmp_path):
    p = tmp_path / "a.json"
    _write_run(p, engine="legacy", tag=["parity=lin"])
    d = json.loads(p.read_text())
    # Text order would put "11" before "2"; the last numeric epoch is "11".
    d["results"] = {
        str(i): {
            "train_metrics": {},
            "validation_metrics": {"miou": i / 100, "accuracy": 0.9},
            "loss": {"train/loss": float(i)},
        }
        for i in range(12)
    }
    p.write_text(json.dumps(d))
    row = parity.load_runs(tmp_path, "parity").iloc[0]
    assert row["final_miou"] == pytest.approx(0.11)
    assert row["late_train_loss"] == pytest.approx(10.5)


def test_load_runs_seed_prefers_train_seed(tmp_path):
    _write_run(tmp_path / "a.json", engine="legacy", tag=["parity=lin"], seed=7)
    p = tmp_path / "b.json"
    _write_run(p, engine="legacy", tag=["parity=lin"], seed=3)
    d = json.loads(p.read_text())
    del d["args"]["train_seed"]
    d["args"]["seed"] = 5
    p.write_text(json.dumps(d))
    df = parity.load_runs(tmp_path, "parity").set_index(["seed"])
    assert sorted(df.index) == [5, 7]


def test_config_label_has_run_shape(tmp_path):
    _write_run(tmp_path / "a.json", engine="legacy", tag=["parity=lin"])
    df = parity.load_runs(tmp_path, "parity")
    assert df.iloc[0]["config"] == (
        "training_config_dinov3_linear + model_config_dinov3_base epochs=3 iters=20 batch=8"
    )


def test_run_that_stopped_early_is_kept_apart(tmp_path):
    _write_run(tmp_path / "a.json", engine="legacy", tag=["parity=lin"], epochs=3)
    stopped = tmp_path / "b.json"
    _write_run(stopped, engine="lightning", tag=["parity=lin"], epochs=3)
    payload = json.loads(stopped.read_text())
    payload["results"].pop(max(payload["results"], key=int))
    stopped.write_text(json.dumps(payload))
    configs = set(parity.load_runs(tmp_path, "parity")["config"])
    assert len(configs) == 2
    assert any(c.endswith("trained=2") for c in configs)


def test_runs_differing_only_in_epochs_are_not_pooled(tmp_path):
    for name, engine, epochs in [
        ("a", "legacy", 3),
        ("b", "lightning", 3),
        ("c", "legacy", 5),
        ("d", "lightning", 5),
    ]:
        _write_run(tmp_path / f"{name}.json", engine=engine, tag=["parity=lin"], epochs=epochs)
    table = parity.build_table(parity.load_runs(tmp_path, "parity"))
    miou = table[table["metric"] == "miou"]
    assert len(miou) == 2
    assert miou["config"].str.contains("epochs=3").sum() == 1
    assert miou["config"].str.contains("epochs=5").sum() == 1
    assert all(len(r["legacy"]) == 1 and len(r["lightning"]) == 1 for _, r in miou.iterrows())


def _two_engine_dir(tmp_path):
    _write_run(tmp_path / "a.json", engine="legacy", tag=["parity=lin"])
    _write_run(tmp_path / "b.json", engine="lightning", tag=["parity=lin"])
    return ["--runs-dir", str(tmp_path), "--tag", "parity"]


def test_main_exits_0_when_every_row_passes(tmp_path, monkeypatch):
    argv = _two_engine_dir(tmp_path)
    monkeypatch.setattr(parity, "band_verdict", lambda *a, **k: True)
    parity.main(argv)


def test_main_exits_nonzero_when_a_row_fails(tmp_path, monkeypatch):
    argv = _two_engine_dir(tmp_path)
    monkeypatch.setattr(parity, "band_verdict", lambda *a, **k: False)
    with pytest.raises(SystemExit) as exc:
        parity.main(argv)
    assert exc.value.code not in (0, None)


def test_main_exits_2_with_todo_message_while_band_verdict_is_a_stub(tmp_path, monkeypatch, capsys):
    argv = _two_engine_dir(tmp_path)

    def stub(*a, **k):
        raise NotImplementedError("TODO(Lauren): implement band_verdict")

    monkeypatch.setattr(parity, "band_verdict", stub)
    with pytest.raises(SystemExit) as exc:
        parity.main(argv)
    out = capsys.readouterr()
    assert exc.value.code == 2
    assert "TODO" in out.out and "TODO" in out.err
