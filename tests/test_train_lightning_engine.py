"""``scripts/train.py --engine lightning``: the dry run, and SIGTERM during ``fit()``.

Offline and on CPU: ``tests/_train_harness.py`` swaps in synthetic datasets and a stub encoder.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import pytest

from tests._train_harness import REPO, offline_mocks, write_configs

pytestmark = pytest.mark.filterwarnings("ignore:GPU available but not used")

HARNESS = REPO / "tests" / "_train_harness.py"


def _validation_miou(tracking_uri: Path) -> list[tuple[int, float]]:
    client = mlflow.MlflowClient(tracking_uri=str(tracking_uri))
    (experiment,) = client.search_experiments(filter_string="name = 'harness'")
    (run,) = client.search_runs([experiment.experiment_id])
    return [
        (m.step, m.value) for m in client.get_metric_history(run.info.run_id, "validation/miou")
    ]


@pytest.fixture()
def restore_sigterm():
    """``main()`` installs a SIGTERM handler; put the original back."""
    original = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, original)


@pytest.mark.smoke
def test_dry_run_lightning_engine(tmp_path, monkeypatch, restore_sigterm):
    """``--dry-run --engine lightning`` exits 0 and logs ``validation/miou`` from step 0;
    the 5 configured epochs are capped at 3."""
    from scripts.train import main

    monkeypatch.chdir(tmp_path)
    store = tmp_path / "mlruns"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", str(store))
    argv = [
        "train.py",
        *write_configs(tmp_path),
        "--dry-run",
        "--engine",
        "lightning",
        "--log-dir",
        str(tmp_path / "logs"),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with offline_mocks():
        main()  # a failed run exits 1 (SystemExit), failing the test

    history = _validation_miou(store)
    assert [step for step, _ in history] == [0, 1, 2]
    assert not (tmp_path / "logs" / "train.pid").exists()


@pytest.mark.smoke
def test_sigterm_during_lightning_fit_exits_cleanly(tmp_path):
    """Lightning composes its SIGTERM notifier with the handler installed before
    ``Trainer.fit``; ours still runs: exit code 0 and ``train.pid`` removed."""
    log_dir = tmp_path / "logs"
    stall_file = tmp_path / "stalled"
    command = [
        sys.executable,
        str(HARNESS),
        *write_configs(tmp_path),
        "--dry-run",
        "--engine",
        "lightning",
        "--log-dir",
        str(log_dir),
    ]
    env = {
        **os.environ,
        "MLFLOW_TRACKING_URI": str(tmp_path / "mlruns"),
        "HARNESS_STALL_FILE": str(stall_file),
    }
    child = subprocess.Popen(
        command, cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        deadline = time.monotonic() + 120
        while not stall_file.exists():
            assert child.poll() is None, f"child exited early:\n{child.communicate()[0]}"
            assert time.monotonic() < deadline, "child never reached the first training batch"
            time.sleep(0.2)
        assert (log_dir / "train.pid").exists()
        child.send_signal(signal.SIGTERM)
        output, _ = child.communicate(timeout=60)
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate()

    assert child.returncode == 0, output
    assert "SIGTERM received" in output
    assert not (log_dir / "train.pid").exists()


class _FakeLogger:
    def __init__(self, *, resumed: bool, latest: str | None):
        self.resumed = resumed
        self.latest = latest
        self.downloads = 0

    def download_latest_checkpoint(self) -> str | None:
        self.downloads += 1
        return self.latest


@pytest.mark.parametrize(
    ("resumed", "latest", "expected", "downloads", "warning"),
    [
        (True, "/tmp/run/model_epoch3.ckpt", "/tmp/run/model_epoch3.ckpt", 1, None),
        (True, "/tmp/run/epoch3.pt", None, 1, "legacy checkpoints can't resume"),
        (True, None, None, 1, "found no checkpoint artifact"),
        (False, "/tmp/run/model_epoch3.ckpt", None, 0, None),
    ],
    ids=["ckpt", "legacy-pt", "no-artifact", "not-resumed"],
)
def test_lightning_resume_ckpt_choice(resumed, latest, expected, downloads, warning, caplog):
    """A spot restart resumes only from a ``.ckpt``; anything else starts fresh, loudly."""
    from scripts.train import _lightning_resume_ckpt

    fake = _FakeLogger(resumed=resumed, latest=latest)
    with caplog.at_level("WARNING"):
        assert _lightning_resume_ckpt(fake) == expected
    assert fake.downloads == downloads
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    if warning is None:
        assert warnings == []
    else:
        assert any(warning in message for message in warnings)
