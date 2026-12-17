"""``scripts/train.py`` helpers (parser, dry-run batches, failure reports, ``main``) and the
load-failure rate check the training callbacks use."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest
import torch
from pydantic import ValidationError

import scripts.train as train_script
from mermaidseg.model.callbacks import _enforce_load_failure_rate, _loader_load_failure_count
from scripts.train import (
    _build_parser,
    _configure_third_party_loggers,
    _save_failure_report_if_available,
    _save_failure_reports_if_available,
    _take_first_non_empty_batch,
)


def test_cli_metric_of_interest_argument_is_supported() -> None:
    parser = _build_parser()
    ns = parser.parse_args(["--metric-of-interest", "miou_weighted"])
    assert ns.metric_of_interest == "miou_weighted"

    with pytest.raises(SystemExit):
        parser.parse_args(["--metric-of-interest", "precision"])


def test_configure_third_party_loggers_suppresses_botocore_token_info() -> None:
    botocore_logger = logging.getLogger("botocore.tokens")
    original_level = botocore_logger.level
    try:
        botocore_logger.setLevel(logging.INFO)
        _configure_third_party_loggers()
        assert botocore_logger.level == logging.WARNING
    finally:
        botocore_logger.setLevel(original_level)


def test_take_first_non_empty_batch_skips_empty_batch() -> None:
    empty = (torch.tensor([]), torch.tensor([]))
    valid = (
        torch.zeros(1, 3, 8, 8),
        torch.zeros(1, 8, 8, dtype=torch.long),
    )
    picked = _take_first_non_empty_batch([empty, valid], "train")
    assert picked[0].shape[0] == 1


def test_take_first_non_empty_batch_raises_if_none_found() -> None:
    with pytest.raises(RuntimeError, match="non-empty batch"):
        _take_first_non_empty_batch([(torch.tensor([]), torch.tensor([]))], "train")


def test_save_failure_report_if_available_returns_none_without_failures(tmp_path: Path) -> None:
    class _Dataset:
        @staticmethod
        def num_load_failures() -> int:
            return 0

        @staticmethod
        def save_load_failures(_path):
            raise AssertionError(
                "save_load_failures should not be called when there are no failures"
            )

    assert _save_failure_report_if_available(_Dataset(), tmp_path) is None


def test_save_failure_report_if_available_writes_parquet(tmp_path: Path) -> None:
    class _Dataset:
        @staticmethod
        def num_load_failures() -> int:
            return 2

        @staticmethod
        def save_load_failures(path):
            pd.DataFrame([{"image_id": "a"}, {"image_id": "b"}]).to_parquet(path, index=False)
            return Path(path)

    report_path = _save_failure_report_if_available(_Dataset(), tmp_path)
    assert report_path is not None
    assert report_path.exists()
    assert report_path.suffix == ".parquet"


class _FailingDataset:
    def __init__(self, n_failures: int) -> None:
        self._n_failures = n_failures

    def num_load_failures(self) -> int:
        return self._n_failures

    def save_load_failures(self, path):
        pd.DataFrame([{"image_id": "a"}] * self._n_failures).to_parquet(path, index=False)
        return Path(path)


def test_save_failure_reports_if_available_writes_one_report_per_failing_dataset(
    tmp_path: Path,
) -> None:
    dataset_dict = {
        ("mermaid", "train"): _FailingDataset(3),
        ("mermaid", "val"): _FailingDataset(0),
        ("coralnet", "train"): _FailingDataset(1),
    }
    paths = _save_failure_reports_if_available(dataset_dict, tmp_path)
    assert len(paths) == 2
    for path in paths:
        assert path.exists()
        assert path.suffix == ".parquet"


def test_save_failure_reports_if_available_returns_empty_without_any_failures(
    tmp_path: Path,
) -> None:
    dataset_dict = {
        ("mermaid", "train"): _FailingDataset(0),
        ("coralnet", "train"): _FailingDataset(0),
    }
    assert _save_failure_reports_if_available(dataset_dict, tmp_path) == []


def test_save_failure_reports_if_available_suffixes_explicit_output_path(tmp_path: Path) -> None:
    dataset_dict = {
        ("mermaid", "train"): _FailingDataset(2),
        ("coralnet", "train"): _FailingDataset(1),
    }
    explicit = tmp_path / "failures.parquet"
    paths = _save_failure_reports_if_available(dataset_dict, tmp_path, str(explicit))
    names = {p.name for p in paths}
    assert names == {"failures_mermaid_train.parquet", "failures_coralnet_train.parquet"}


class _FakeFailDataset:
    """Dataset stub exposing the load-failure tracking API used by the rate guard."""

    def __init__(self, size: int, failures: int) -> None:
        self._size = size
        self._failures = failures

    def __len__(self) -> int:
        return self._size

    def num_load_failures(self) -> int:
        return self._failures


class _FakeLoader:
    def __init__(self, dataset: object) -> None:
        self.dataset = dataset


class _FakeConcat:
    """Mimics torch ConcatDataset: no num_load_failures of its own, exposes
    .datasets."""

    def __init__(self, datasets: list) -> None:
        self.datasets = list(datasets)

    def __len__(self) -> int:
        return sum(len(d) for d in self.datasets)


def test_loader_load_failure_count_returns_none_for_untracked_dataset() -> None:
    assert _loader_load_failure_count(_FakeLoader(object())) is None
    assert _loader_load_failure_count(_FakeLoader(_FakeFailDataset(100, 7))) == 7


def test_loader_load_failure_count_sums_concat_dataset_children() -> None:
    # The real training path wraps per-source datasets in a ConcatDataset, which has no
    # num_load_failures of its own; the count must sum the tracked children (else the guard
    # silently no-ops on every real run).
    concat = _FakeConcat([_FakeFailDataset(50, 3), _FakeFailDataset(50, 4)])
    assert _loader_load_failure_count(_FakeLoader(concat)) == 7


def test_enforce_load_failure_rate_raises_above_threshold() -> None:
    # 10 new failures out of 100 attempts (90 processed + 10 failed) = 10% > 5% -> raise.
    loader = _FakeLoader(_FakeFailDataset(size=1000, failures=10))
    with pytest.raises(RuntimeError, match="load-failure rate"):
        _enforce_load_failure_rate(
            loader, failures_before=0, max_rate=0.05, epoch=0, samples_processed=90
        )


def test_enforce_load_failure_rate_uses_per_epoch_delta() -> None:
    # 100 cumulative failures but only 2 new this epoch; 2/(98+2)=2% < 5% -> no raise.
    loader = _FakeLoader(_FakeFailDataset(size=1000, failures=100))
    _enforce_load_failure_rate(
        loader, failures_before=98, max_rate=0.05, epoch=3, samples_processed=98
    )


def test_enforce_load_failure_rate_rate_is_over_epoch_attempts_not_dataset_size() -> None:
    # Regression: denominator is per-epoch attempts, NOT len(dataset). 10 failures over a
    # huge 1e6-item dataset but only 90 processed this epoch -> 10% -> must still raise.
    loader = _FakeLoader(_FakeFailDataset(size=1_000_000, failures=10))
    with pytest.raises(RuntimeError, match="load-failure rate"):
        _enforce_load_failure_rate(
            loader, failures_before=0, max_rate=0.05, epoch=0, samples_processed=90
        )


def test_enforce_load_failure_rate_allows_below_threshold() -> None:
    loader = _FakeLoader(_FakeFailDataset(size=1000, failures=3))
    _enforce_load_failure_rate(
        loader, failures_before=0, max_rate=0.05, epoch=0, samples_processed=97
    )


def test_enforce_load_failure_rate_disabled_when_none() -> None:
    loader = _FakeLoader(_FakeFailDataset(size=1000, failures=99))
    _enforce_load_failure_rate(
        loader, failures_before=0, max_rate=None, epoch=0, samples_processed=1
    )


def test_enforce_load_failure_rate_noop_for_untracked_dataset() -> None:
    # Untracked dataset -> failures_before is None -> guard is a no-op (does not raise).
    _enforce_load_failure_rate(
        _FakeLoader(object()), failures_before=None, max_rate=0.05, epoch=0, samples_processed=100
    )


def test_main_reads_process_flags_from_override_defaults(tmp_path, monkeypatch) -> None:
    """The generated parser suppresses defaults, so ``main`` must take ``log_dir`` and
    ``auto_shutdown`` from ``Overrides`` rather than from the parsed namespace."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["train.py"])
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        train_script, "_setup_logging", lambda log_dir: seen.setdefault("log_dir", log_dir)
    )
    monkeypatch.setattr(train_script, "_run_training", lambda args: seen.setdefault("ran", True))
    monkeypatch.setattr(train_script.signal, "signal", lambda *_: None)
    monkeypatch.setattr(train_script.faulthandler, "enable", lambda: None)
    monkeypatch.setattr(
        train_script, "_stop_current_space", lambda: seen.setdefault("shutdown", True)
    )

    train_script.main()

    assert seen == {"log_dir": Path("logs"), "ran": True}


def test_main_reads_process_flags_from_run_yaml(tmp_path, monkeypatch) -> None:
    """``--run-yaml`` overrides reach the process flags too, not only the training
    config."""
    run_yaml = tmp_path / "run.yaml"
    run_yaml.write_text("config:\n  overrides:\n    log-dir: yaml_logs\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["train.py", "--run-yaml", str(run_yaml)])
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        train_script, "_setup_logging", lambda log_dir: seen.setdefault("log_dir", log_dir)
    )
    monkeypatch.setattr(train_script, "_run_training", lambda args: seen.setdefault("ran", True))
    monkeypatch.setattr(train_script.signal, "signal", lambda *_: None)
    monkeypatch.setattr(train_script.faulthandler, "enable", lambda: None)

    train_script.main()

    assert seen == {"log_dir": Path("yaml_logs"), "ran": True}


def test_main_rejects_a_bad_run_yaml_before_training(tmp_path, monkeypatch) -> None:
    """A mistyped override in the run YAML stops ``main`` before logging or training
    start (this is the validation the SageMaker entrypoint relies on)."""
    run_yaml = tmp_path / "run.yaml"
    run_yaml.write_text("config:\n  overrides:\n    epoch: 3\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["train.py", "--run-yaml", str(run_yaml)])
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        train_script, "_setup_logging", lambda log_dir: seen.setdefault("log_dir", log_dir)
    )
    monkeypatch.setattr(train_script, "_run_training", lambda args: seen.setdefault("ran", True))
    monkeypatch.setattr(train_script.faulthandler, "enable", lambda: None)

    with pytest.raises(ValidationError, match="epoch"):
        train_script.main()

    assert seen == {}


def test_main_warns_about_run_yaml_job_env_missing_locally(tmp_path, monkeypatch, caplog) -> None:
    """``job.env`` is exported by the SageMaker launcher and entrypoint, not by
    ``train.py``. A local ``--run-yaml`` run must say which of those variables are
    unset, or it silently trains on something else (e.g. another CoralNet parquet)."""
    run_yaml = tmp_path / "run.yaml"
    run_yaml.write_text(
        "job:\n  env:\n    PINNED_BY_THE_JOB: some/key.parquet\n    ALREADY_EXPORTED: x\n"
        "config: {}\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PINNED_BY_THE_JOB", raising=False)
    monkeypatch.setenv("ALREADY_EXPORTED", "local-value")
    monkeypatch.setattr("sys.argv", ["train.py", "--run-yaml", str(run_yaml)])
    monkeypatch.setattr(train_script, "_setup_logging", lambda log_dir: None)
    monkeypatch.setattr(train_script, "_run_training", lambda args: None)
    monkeypatch.setattr(train_script.signal, "signal", lambda *_: None)
    monkeypatch.setattr(train_script.faulthandler, "enable", lambda: None)

    with caplog.at_level(logging.WARNING):
        train_script.main()

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("PINNED_BY_THE_JOB=some/key.parquet" in w for w in warnings), warnings
    assert not any("ALREADY_EXPORTED" in w for w in warnings), warnings
