"""Tests for the experiment module (``mermaidseg.experiment``): offline validation, the
override merge and CLI generation, and offline dry-run assembly."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import yaml
from pydantic import ValidationError

from mermaidseg.config_schema import LoggerConfig, ModelConfig, TrainingConfig
from mermaidseg.experiment import (
    Experiment,
    ExperimentSpec,
    Overrides,
    offline_target_universe,
)
from mermaidseg.io import setup_config

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"

# Real committed configs used as valid fixtures for the tmp-run-YAML tests.
DATA = CONFIGS / "data_config_coralnet_mermaid.yaml"
MODEL = CONFIGS / "model_config.yaml"
TRAINING = CONFIGS / "training_config_dinov3_linear.yaml"
LOGGER = CONFIGS / "logger_config.yaml"

_ALL_REGISTRY_DATASETS = (
    "pacific_labeled_corals",
    "moorea_labeled_corals",
    "catlin_seaview",
    "mermaid",
    "coralnet",
    "coralscapes",
    "coralscapes_v2",
    "benthos_yuval",
    "coralnet_local",
)


def _write(tmp_path: Path, doc: dict, name: str = "run.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _config_block(**overrides_and_paths) -> dict:
    """A `config:` block pointing at the real committed configs, with optional
    path/override subs."""
    overrides = overrides_and_paths.pop("overrides", {})
    block = {
        "config_data": overrides_and_paths.pop("config_data", str(DATA)),
        "config_model": overrides_and_paths.pop("config_model", str(MODEL)),
        "config_training": overrides_and_paths.pop("config_training", str(TRAINING)),
        "config_logger": overrides_and_paths.pop("config_logger", str(LOGGER)),
    }
    if overrides:
        block["overrides"] = overrides
    assert not overrides_and_paths, f"unused kwargs: {overrides_and_paths}"
    return block


# --------------------------------------------------------------------------------------
# Happy path — the committed run YAMLs validate (run from the repo root for relative paths).
# --------------------------------------------------------------------------------------


def test_issue12_run_yaml_validates(monkeypatch):
    monkeypatch.chdir(REPO)
    report = Experiment.validate(REPO / "sagemaker/runs/issue_12_dinov3_baseline.yaml")
    assert report.ok, report.errors
    assert report.summary["metric_of_interest"] == "miou"
    assert report.summary["datasets_enabled"].get("coralnet") == ["train", "val"]
    assert report.summary["datasets_enabled"].get("mermaid") == ["train", "val"]


def test_example_run_yaml_validates(monkeypatch):
    monkeypatch.chdir(REPO)
    report = Experiment.validate(REPO / "sagemaker/runs/example-training.yaml")
    assert report.ok, report.errors


# --------------------------------------------------------------------------------------
# Schema errors (caught before any config file is opened).
# --------------------------------------------------------------------------------------


def test_unknown_metric_is_error(tmp_path):
    run = _write(tmp_path, {"config": _config_block(overrides={"metric-of-interest": "nope"})})
    report = Experiment.validate(run)
    assert not report.ok
    assert any("metric_of_interest" in err for err in report.errors)


def test_typo_override_key_is_error(tmp_path):
    # `epoch` instead of `epochs` — extra="forbid" turns it into an error, not a silent no-op.
    run = _write(tmp_path, {"config": _config_block(overrides={"epoch": 1})})
    report = Experiment.validate(run)
    assert not report.ok
    assert any("epoch" in err for err in report.errors)


def test_missing_config_block_is_error(tmp_path):
    run = _write(tmp_path, {"job": {"name_prefix": "x"}})
    report = Experiment.validate(run)
    assert not report.ok
    assert any("config:" in err for err in report.errors)


# --------------------------------------------------------------------------------------
# Worker/instance sizing advisories (warnings, never blocking).
# --------------------------------------------------------------------------------------


def _job_block(instance_type: str) -> dict:
    return {
        "name_prefix": "sizing-test",
        "image": "img:latest",
        "entrypoint": "scripts/sagemaker_train_entrypoint.py",
        "instance_type": instance_type,
        "volume_gb": 200,
        "max_runtime_hours": 4,
    }


def test_worker_sizing_flags_persistent_on_small_ram(monkeypatch, tmp_path):
    monkeypatch.chdir(REPO)
    # g6.2xlarge (8 vCPU / 32 GiB) + num_workers=8 + persistent (default) = the r8 OOM config.
    run = _write(
        tmp_path,
        {"job": _job_block("ml.g6.2xlarge"), "config": _config_block(overrides={"num-workers": 8})},
    )
    report = Experiment.validate(run)
    assert report.ok, report.errors
    assert any("persistent_workers=True" in w for w in report.warnings)


def test_worker_sizing_flags_oversubscription(monkeypatch, tmp_path):
    monkeypatch.chdir(REPO)
    run = _write(
        tmp_path,
        {
            "job": _job_block("ml.g6.2xlarge"),
            "config": _config_block(overrides={"num-workers": 32}),
        },
    )
    report = Experiment.validate(run)
    assert any("oversubscribed" in w for w in report.warnings)


def test_worker_sizing_quiet_when_persistent_disabled(monkeypatch, tmp_path):
    monkeypatch.chdir(REPO)
    run = _write(
        tmp_path,
        {
            "job": _job_block("ml.g6.2xlarge"),
            "config": _config_block(overrides={"num-workers": 8, "persistent-workers": False}),
        },
    )
    report = Experiment.validate(run)
    assert not any("persistent_workers=True" in w for w in report.warnings)


def test_worker_sizing_unknown_instance_warns(monkeypatch, tmp_path):
    monkeypatch.chdir(REPO)
    run = _write(
        tmp_path,
        {"job": _job_block("ml.zz.unknown"), "config": _config_block(overrides={"num-workers": 8})},
    )
    report = Experiment.validate(run)
    assert any("not in the known-specs table" in w for w in report.warnings)


# --------------------------------------------------------------------------------------
# Static semantic errors (need the merged config).
# --------------------------------------------------------------------------------------


def test_missing_config_file_is_error(tmp_path):
    run = _write(
        tmp_path,
        {"config": _config_block(config_data=str(tmp_path / "does_not_exist.yaml"))},
    )
    report = Experiment.validate(run)
    assert not report.ok
    assert any("data config file not found" in err for err in report.errors)


def test_unknown_dataset_is_error(tmp_path):
    data_cfg = _write(
        tmp_path,
        {"data": {name: {} for name in (*_ALL_REGISTRY_DATASETS, "bogus_ds")}},
        name="data.yaml",
    )
    run = _write(tmp_path, {"config": _config_block(config_data=str(data_cfg))})
    report = Experiment.validate(run)
    assert not report.ok
    assert any("unknown dataset 'bogus_ds'" in err for err in report.errors)


def test_missing_dataset_is_error(tmp_path):
    # Declare only two of the eight registry datasets — _run_training would KeyError on the rest.
    data_cfg = _write(tmp_path, {"data": {"coralnet": {}, "mermaid": {}}}, name="data.yaml")
    run = _write(tmp_path, {"config": _config_block(config_data=str(data_cfg))})
    report = Experiment.validate(run)
    assert not report.ok
    assert any("missing dataset 'benthos_yuval'" in err for err in report.errors)


def test_bad_class_subset_name_is_warning_not_error(tmp_path):
    training_cfg = _write(
        tmp_path,
        {
            "training": {
                "training_mode": "standard",
                "padding": 3,
                "batch_size": 4,
                "optimizer": {"type": "AdamW", "lr": 5e-5},
                "class_subset": ["Acropora", "ZZZ_NOT_A_REAL_LABEL"],
            }
        },
        name="training.yaml",
    )
    run = _write(tmp_path, {"config": _config_block(config_training=str(training_cfg))})
    report = Experiment.validate(run)
    assert report.ok, report.errors  # an unknown class name is advisory, not fatal
    assert any("ZZZ_NOT_A_REAL_LABEL" in warn for warn in report.warnings)


# --------------------------------------------------------------------------------------
# Split-config schema + value validation (via Experiment.validate).
# --------------------------------------------------------------------------------------

MODEL_CBM = CONFIGS / "model_config_cbm.yaml"


def _broken_training(tmp_path: Path, **over) -> Path:
    """A valid standard training block written to a tmp file, with fields overridden."""
    block = {
        "training_mode": "standard",
        "optimizer": {"type": "AdamW", "lr": 5e-5},
        "class_subset": ["Acropora"],
        "padding": 3,
        "batch_size": 4,
    }
    block.update(over)
    return _write(tmp_path, {"training": block}, name="training.yaml")


@pytest.mark.parametrize(
    "override, expect",
    [
        ({"optimizer": {"type": "Adamw", "lr": 5e-5}}, "optimizer.type 'Adamw'"),
        ({"scheduler": {"type": "PolynomialLr"}}, "scheduler.type 'PolynomialLr'"),
        ({"loss": {"type": "FocalLoss"}}, "loss.type 'FocalLoss'"),
    ],
)
def test_bad_component_type_is_error(tmp_path, override, expect):
    training = _broken_training(tmp_path, **override)
    run = _write(tmp_path, {"config": _config_block(config_training=str(training))})
    report = Experiment.validate(run)
    assert not report.ok
    assert any(expect in e for e in report.errors)


def test_bad_model_name_is_error(tmp_path):
    model = _write(
        tmp_path,
        {"model": {"name": "LinearDinov3", "encoder_name": "x", "input_size": [512, 512]}},
        name="model.yaml",
    )
    run = _write(tmp_path, {"config": _config_block(config_model=str(model))})
    report = Experiment.validate(run)
    assert not report.ok
    assert any("model.name 'LinearDinov3'" in e for e in report.errors)


@pytest.mark.parametrize("building_block", ["DPTHead", "LinearClassifier", "ConceptHead"])
def test_building_block_is_not_a_valid_model_name(building_block):
    # Real nn.Module subclasses in models.py, but not user-selectable models — they'd crash at
    # construction, so valid_model_names must exclude them (require freeze_encoder).
    from mermaidseg.config_schema import resolve_model_name, valid_model_names

    assert resolve_model_name(building_block) is not None
    assert building_block not in valid_model_names()
    assert resolve_model_name("LinearDINOv3") is None


def test_missing_required_training_field_is_error(tmp_path):
    # A training block with no optimizer — MetaModel reads training_kwargs.optimizer unconditionally.
    training = _write(
        tmp_path,
        {
            "training": {
                "training_mode": "standard",
                "class_subset": ["Acropora"],
                "padding": 3,
                "batch_size": 4,
            }
        },
        name="training.yaml",
    )
    run = _write(tmp_path, {"config": _config_block(config_training=str(training))})
    report = Experiment.validate(run)
    assert not report.ok
    assert any("training: config is invalid" in e and "optimizer" in e for e in report.errors)


def test_cbm_missing_concept_mapping_is_error(tmp_path):
    training = _broken_training(
        tmp_path,
        training_mode="concept-bottleneck",
        loss={"type": "ConceptBottleneckLoss"},
    )
    run = _write(
        tmp_path,
        {"config": _config_block(config_training=str(training), config_model=str(MODEL_CBM))},
    )
    report = Experiment.validate(run)
    assert not report.ok
    assert any("concept_mapping_path is required" in e for e in report.errors)


def test_cbm_mode_with_plain_model_is_error(tmp_path):
    # concept-bottleneck mode with the default standard LinearDINOv3 model → AttributeError at runtime.
    training = _broken_training(
        tmp_path,
        training_mode="concept-bottleneck",
        concept_mapping_path="configs/class_to_concepts.csv",
        loss={"type": "ConceptBottleneckLoss"},
    )
    run = _write(tmp_path, {"config": _config_block(config_training=str(training))})
    report = Experiment.validate(run)
    assert not report.ok
    assert any("emits concept outputs" in e for e in report.errors)


def test_concept_mode_with_plain_model_is_ok(tmp_path):
    # Plain `concept` mode reads .logits (every model has it) — a Linear model is a valid pairing,
    # so the mode<->model coupling must NOT flag it (regression guard for the string-heuristic fix).
    training = _broken_training(
        tmp_path,
        training_mode="concept",
        concept_mapping_path="configs/class_to_concepts.csv",
        loss={"type": "BCEWithLogitsLoss"},
    )
    run = _write(tmp_path, {"config": _config_block(config_training=str(training))})
    report = Experiment.validate(run)
    assert not any("concept" in e and "model" in e for e in report.errors), report.errors


def test_cbm_wrong_loss_is_error(tmp_path):
    training = _broken_training(
        tmp_path,
        training_mode="concept-bottleneck",
        concept_mapping_path="configs/class_to_concepts.csv",
        loss={"type": "CrossEntropyLoss"},
    )
    run = _write(
        tmp_path,
        {"config": _config_block(config_training=str(training), config_model=str(MODEL_CBM))},
    )
    report = Experiment.validate(run)
    assert not report.ok
    assert any("ConceptBottleneckLoss" in e for e in report.errors)


def test_typo_logger_key_is_error(tmp_path):
    logger = _write(
        tmp_path,
        {
            "logger": {
                "uri": "seg",
                "experiment_name": "m",
                "system_metrics": True,
                "system_metrics_sampling_interval": 10,
                "keep_last_n_checkpoints": 3,
                "save_full_state_dict": False,
                "sytem_metrics": True,  # typo of an existing key → forbid rejects
            }
        },
        name="logger.yaml",
    )
    run = _write(tmp_path, {"config": _config_block(config_logger=str(logger))})
    report = Experiment.validate(run)
    assert not report.ok
    assert any("logger: config is invalid" in e for e in report.errors)


# Forbid safety-net: every committed split config must pass its schema, or strict `extra="forbid"`
# would silently start rejecting a real config the moment a new field is added.


@pytest.mark.parametrize(
    "path", sorted(CONFIGS.glob("training_config*.yaml")), ids=lambda p: p.name
)
def test_committed_training_configs_pass_schema(path):
    doc = yaml.safe_load(path.read_text())
    TrainingConfig.model_validate(doc.get("training", doc))


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("model_config*.yaml")), ids=lambda p: p.name)
def test_committed_model_configs_pass_schema(path):
    doc = yaml.safe_load(path.read_text())
    ModelConfig.model_validate(doc.get("model", doc))


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("logger_config*.yaml")), ids=lambda p: p.name)
def test_committed_logger_configs_pass_schema(path):
    doc = yaml.safe_load(path.read_text())
    LoggerConfig.model_validate(doc.get("logger", doc))


# --------------------------------------------------------------------------------------
# Units.
# --------------------------------------------------------------------------------------


def test_spec_parses_hyphenated_override_aliases():
    spec = ExperimentSpec.model_validate(
        {
            "config_data": "d",
            "config_model": "m",
            "config_training": "t",
            "overrides": {
                "metric-of-interest": "miou",
                "early-stopping": True,
                "early-stopping-patience": 20,
                "num-workers": 8,
            },
        }
    )
    assert spec.overrides.metric_of_interest == "miou"
    assert spec.overrides.early_stopping is True
    assert spec.overrides.early_stopping_patience == 20
    assert spec.overrides.num_workers == 8
    assert spec.mapping_source == "remote"  # additive default


def test_offline_universe_is_nonempty_and_has_snapshot_names():
    universe = offline_target_universe()
    assert "acropora" in universe  # from the committed CoralNet snapshot
    assert all(name == name.lower() for name in universe)


# --------------------------------------------------------------------------------------
# Loader: config-merge equivalence, YAML loading, and offline dry-run assembly.
# --------------------------------------------------------------------------------------


_FOUR_PATHS = {
    "data": "configs/data_config_coralnet_mermaid.yaml",
    "model": "configs/model_config.yaml",
    "training": "configs/training_config_dinov3_linear.yaml",
    "logger": "configs/logger_config.yaml",
}


def test_overrides_apply_writes_nine_config_paths(monkeypatch):
    monkeypatch.chdir(REPO)
    cfg = setup_config(_FOUR_PATHS)
    Overrides(
        run_name="rn",
        model="m",
        model_checkpoint="ck",
        epochs=7,
        batch_size=16,
        lr=0.002,
        iterations_per_train_epoch=3,
        iterations_per_val_epoch=2,
        log_epochs=5,
    ).apply(cfg)
    assert cfg.run_name == "rn"
    assert cfg.model.name == "m" and cfg.model.checkpoint == "ck"
    assert cfg.training.epochs == 7 and cfg.training.batch_size == 16
    assert cfg.training.optimizer.lr == 0.002
    assert cfg.training.iterations_per_train_epoch == 3
    assert cfg.training.iterations_per_val_epoch == 2
    assert cfg.logger.log_epochs == 5


def test_overrides_apply_skips_none_but_writes_zero(monkeypatch):
    monkeypatch.chdir(REPO)
    cfg = setup_config(_FOUR_PATHS)
    before = cfg.training.epochs
    Overrides(epochs=None, iterations_per_train_epoch=0).apply(cfg)
    assert cfg.training.epochs == before
    assert cfg.training.iterations_per_train_epoch == 0


# --------------------------------------------------------------------------------------
# CLI generation: the parser is derived from Overrides / ExperimentSpec, never hand-written.
# --------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    ExperimentSpec.add_cli_arguments(p)
    return p


def test_cli_flags_cover_every_override_and_config_field():
    dests = {a.dest for a in _parser()._actions if a.dest != "help"}
    assert dests == set(Overrides.model_fields) | {
        "config_data",
        "config_model",
        "config_training",
        "config_logger",
    }


def test_cli_defaults_live_only_in_overrides():
    assert vars(_parser().parse_args([])) == {}
    assert Overrides.from_namespace(argparse.Namespace()).per_class_metrics is None


def test_cli_bool_flags_accept_both_forms():
    ns = _parser().parse_args(["--early-stopping", "--no-persistent-workers"])
    o = Overrides.from_namespace(ns)
    assert o.early_stopping is True and o.persistent_workers is False


def test_overrides_device_default_and_no_engine_flag():
    o = Overrides()
    assert o.device == "auto"
    ns = _parser().parse_args(["--device", "cpu"])
    assert Overrides.from_namespace(ns).device == "cpu"
    # The engine switch went with the train_model loop.
    for bad in (["--engine", "lightning"], ["--device", "tpu"]):
        with pytest.raises(SystemExit):
            _parser().parse_args(bad)


def _bare_experiment(**overrides) -> Experiment:
    return Experiment(ExperimentSpec(overrides=overrides), SimpleNamespace())


def test_auto_device_prefers_mps_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert _bare_experiment().device == torch.device("mps")


def test_auto_device_prefers_cuda_over_mps(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert _bare_experiment().device == torch.device("cuda")


def test_auto_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert _bare_experiment().device == torch.device("cpu")


def test_named_device_override_and_explicit_argument(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _bare_experiment(device="cpu").device == torch.device("cpu")
    explicit = Experiment(
        ExperimentSpec(overrides={"device": "mps"}), SimpleNamespace(), device=torch.device("cpu")
    )
    assert explicit.device == torch.device("cpu")


def test_cli_unknown_metric_fails_at_parse_time():
    with pytest.raises(SystemExit):
        _parser().parse_args(["--metric-of-interest", "bogus"])


def test_cli_typo_flag_fails_at_parse_time():
    # Not `--epoch`: argparse accepts an unambiguous prefix of `--epochs` (allow_abbrev).
    with pytest.raises(SystemExit):
        _parser().parse_args(["--epocs", "3"])


def test_from_namespace_over_base_keeps_untouched_fields():
    base = Overrides(seed=7, early_stopping=True)
    o = Overrides.from_namespace(argparse.Namespace(epochs=3), base=base)
    assert (o.seed, o.early_stopping, o.epochs) == (7, True, 3)


def test_from_run_yaml_loads_spec_and_applies_overrides(monkeypatch):
    monkeypatch.chdir(REPO)
    exp = Experiment.from_run_yaml("sagemaker/runs/issue_12_dinov3_baseline.yaml")
    assert exp.spec.overrides.metric_of_interest == "miou"
    assert exp.spec.overrides.early_stopping is True
    assert exp.config.training.epochs == 200  # override merged into the config
    assert exp.config.training.training_mode == "standard"


def test_from_args_run_yaml_then_explicit_flags_win(monkeypatch):
    monkeypatch.chdir(REPO)
    args = argparse.Namespace(run_yaml="sagemaker/configs/focal/run.yaml", epochs=3)
    exp = Experiment.from_args(args)
    assert exp.config.training.epochs == 3  # flag beat the YAML's 200
    assert exp.overrides.early_stopping is True  # YAML value kept
    assert exp.overrides.early_stopping_patience == 20
    assert exp.spec.config_training == "configs/training_config_dinov3_focal.yaml"


def test_run_yaml_device_override_reaches_train_py_and_engine_is_rejected(tmp_path):
    """The SageMaker entrypoint passes only ``--run-yaml``, so ``device:`` in the YAML's
    overrides is how a launched job picks its device; a flag still wins. ``engine:`` went
    with the ``train_model`` loop, so a run YAML that still sets it fails validation."""
    run = _write(tmp_path, {"config": _config_block(overrides={"device": "cuda"})})
    spec = ExperimentSpec.from_args(argparse.Namespace(run_yaml=str(run)))
    assert spec.overrides.device == "cuda"
    spec = ExperimentSpec.from_args(argparse.Namespace(run_yaml=str(run), device="cpu"))
    assert spec.overrides.device == "cpu"

    old = tmp_path / "old"
    old.mkdir()
    run = _write(old, {"config": _config_block(overrides={"engine": "legacy"})})
    with pytest.raises(ValidationError, match="engine"):
        ExperimentSpec.from_args(argparse.Namespace(run_yaml=str(run)))


def test_run_yaml_false_bool_override_is_applied(tmp_path, monkeypatch):
    """A YAML ``false`` for a bool override survives ``--run-yaml`` (the argv round-trip
    used to drop it for store_true flags)."""
    monkeypatch.chdir(REPO)
    run = _write(
        tmp_path,
        {"config": _config_block(overrides={"early-stopping": False, "persistent-workers": False})},
    )
    exp = Experiment.from_args(argparse.Namespace(run_yaml=str(run)))
    assert exp.overrides.early_stopping is False
    assert exp.overrides.persistent_workers is False


def test_dataloader_timeout_can_be_configured_for_slow_s3_batches(monkeypatch):
    monkeypatch.setenv("MERMAIDSEG_DATALOADER_TIMEOUT_SECONDS", "600")
    experiment = Experiment(
        ExperimentSpec(overrides={"num_workers": 8}),
        SimpleNamespace(training=SimpleNamespace(batch_size=32)),
        device=torch.device("cpu"),
    )

    assert experiment._base_loader_kwargs()["timeout"] == 600


class _SyntheticDataset:
    """Minimal dataset matching the SourceLabelRegistry / DataLoader interface (no
    S3)."""

    def __init__(self, name: str, num_samples: int = 8, **_ignored):
        self.SOURCE_NAME = name
        self._num_samples = num_samples
        self.source_id2name = {0: "background", 1: "coral"}
        self.source_name2id = {"background": 0, "coral": 1}
        self.num_source_classes = 2
        self._global_offset = 0

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, _idx: int):
        return torch.zeros(3, 512, 512), torch.zeros(512, 512, dtype=torch.long)

    def set_global_offset(self, offset: int) -> None:
        self._global_offset = offset

    def num_load_failures(self) -> int:
        return 0


def test_meta_model_passes_the_warm_start_path_not_a_model_kwarg(monkeypatch):
    """``--model-checkpoint`` writes ``model.checkpoint``; it is the file to load weights
    from, not an argument of the model class."""
    import types

    import mermaidseg.experiment as experiment_module
    from mermaidseg.io import ConfigDict

    seen: dict = {}
    monkeypatch.setattr(experiment_module, "MetaModel", lambda **kwargs: seen.update(kwargs))
    registry = types.SimpleNamespace(
        target_id2label={1: "coral"},
        num_target_classes=2,
        num_concepts=0,
        source_to_target=None,
        source_to_concepts=None,
        concept_matrix=None,
        conceptid2labelid=lambda: None,
        concept_value2id=None,
    )
    config = ConfigDict(
        {
            "run_name": "warm",
            "model": {"name": "LinearDINOv3", "checkpoint": "weights.ckpt"},
            "training": {},
        }
    )
    fake = types.SimpleNamespace(config=config, registry=registry, device="cpu")
    experiment_module.Experiment.meta_model(fake)
    assert seen["model_checkpoint"] == "weights.ckpt"
    assert "checkpoint" not in seen["model_kwargs"]
    assert config.model.checkpoint == "weights.ckpt"  # the run config is left as it was


def test_dry_run_assembles_offline(tmp_path, monkeypatch):
    """dry_run() assembles datasets -> registry -> (mocked) model -> evaluator and pulls
    one batch, offline: only MERMAID is active (identity mapping, no live API),
    label_roll_up off."""
    monkeypatch.chdir(REPO)
    data_doc = {"data": {name: {"train": "None", "val": "None"} for name in _ALL_REGISTRY_DATASETS}}
    data_doc["data"]["mermaid"] = {
        "train": {},
        "val": {},
    }  # both splits active (ConcatDataset needs val)
    data_cfg = _write(tmp_path, data_doc, name="data.yaml")
    training_cfg = _write(
        tmp_path,
        {
            "training": {
                "training_mode": "standard",
                "padding": 3,
                "batch_size": 4,
                "label_roll_up": False,
                "class_subset": ["coral"],  # MERMAID's identity map emits "coral"
            }
        },
        name="training.yaml",
    )
    spec = ExperimentSpec(
        config_data=str(data_cfg),
        config_model=str(MODEL),
        config_training=str(training_cfg),
        config_logger=str(LOGGER),
        overrides={"run_name": "dry-run-test"},  # meta_model() reads cfg.run_name
    )
    override = {"mermaid": lambda **kw: _SyntheticDataset("mermaid")}
    with (
        patch.dict("mermaidseg.experiment.DATASET_REGISTRY", override),
        patch("mermaidseg.experiment.MetaModel"),
    ):
        experiment = Experiment.from_spec(spec, device=torch.device("cpu"))
        summary = experiment.dry_run()

    assert summary["datasets"] == ["mermaid"]
    assert summary["train_batches"] == 2  # 8 synthetic samples / batch 4, drop_last
    assert summary["train_batch_image_shape"] == (4, 3, 512, 512)


def _offline_standard_experiment(tmp_path: Path) -> Experiment:
    """A standard-mode Experiment over one synthetic MERMAID split (no S3/API)."""
    data_doc = {"data": {name: {"train": "None", "val": "None"} for name in _ALL_REGISTRY_DATASETS}}
    data_doc["data"]["mermaid"] = {"train": {}, "val": {}}
    training_cfg = _write(
        tmp_path,
        {
            "training": {
                "training_mode": "standard",
                "padding": 3,
                "batch_size": 4,
                "label_roll_up": False,
                "class_subset": ["coral"],
            }
        },
        name="training.yaml",
    )
    spec = ExperimentSpec(
        config_data=str(_write(tmp_path, data_doc, name="data.yaml")),
        config_model=str(MODEL),
        config_training=str(training_cfg),
        config_logger=str(LOGGER),
    )
    return Experiment.from_spec(spec, device=torch.device("cpu"))


def test_evaluator_defaults_follow_training_config(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    override = {"mermaid": lambda **kw: _SyntheticDataset("mermaid")}
    with patch.dict("mermaidseg.experiment.DATASET_REGISTRY", override):
        evaluator = _offline_standard_experiment(tmp_path).evaluator()
    assert "f1_per_class" in evaluator.metric_dict  # standard mode -> per-class on
    assert evaluator.hierarchy_metrics is False  # no taxonomical loss configured


def test_evaluator_keyword_overrides_force_metric_banks(tmp_path, monkeypatch):
    """Comparing models trained with different losses needs the same metric bank for
    each, so evaluator() lets callers force per-class and hierarchy metrics."""
    monkeypatch.chdir(REPO)
    override = {"mermaid": lambda **kw: _SyntheticDataset("mermaid")}
    with (
        patch.dict("mermaidseg.experiment.DATASET_REGISTRY", override),
        patch(
            "mermaidseg.experiment.initialize_benthic_hierarchy",
            return_value={"coral": None},
        ),
    ):
        evaluator = _offline_standard_experiment(tmp_path).evaluator(
            per_class_metrics=False, hierarchy_metrics=True
        )
    assert "f1_per_class" not in evaluator.metric_dict
    assert evaluator.hierarchy_metrics is True
