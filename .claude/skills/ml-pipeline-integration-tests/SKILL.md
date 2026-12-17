---
name: ml-pipeline-integration-tests
description: >-
  Write and run MermaidSeg integration and smoke tests that check the
  training pipeline is wired together: config → MetaModel → dataloader → loss
  → backward → optimizer step → validation, and scripts/train.py end to end on
  synthetic data with no S3 or model download. Use when a change touches
  scripts/train.py, Experiment, MetaModel, the registry or the training loop,
  when a smoke/integration test fails, or when asked how to prove a new model,
  loss or training mode runs end to end before paying for a SageMaker job. For
  single-model unit tests use /pytest-models.
---

# Pipeline integration and smoke tests

Unit tests check one function. These check that the pieces fit: a new loss that returns the wrong shape for the evaluator, or a training mode that loads concepts it shouldn't, passes unit tests and only fails here (or 40 minutes into a paid job).

## What already exists

| File | Marker | Covers |
|---|---|---|
| `tests/test_integration.py` | `integration` | `MetaModel` from a config, one train step (forward, loss, backward, step), weights actually change, one val step |
| `tests/test_standard_pipeline_smoke.py` | `smoke` | `scripts/train.py:_run_training` wiring in standard mode (dry run): synthetic datasets patched into `DATASET_REGISTRY` and **`MetaModel` mocked**, so the real model, loss and optimizer aren't exercised here (`test_integration.py` covers those) |
| `tests/model/test_fit.py` | — (one `mps` test) | `fit()` (the training loop) with tiny models on CPU (one test on MPS): Trainer wiring, early stopping, resume |
| `tests/test_train_script.py` | `smoke` (two of its tests) | `scripts/train.py` end to end offline: dry run, SIGTERM during `fit()`, which checkpoint a spot restart resumes from |
| `tests/test_split_wiring.py`, `tests/test_experiment.py` | — | split-config wiring and `Experiment` assembly |

Extend these before creating a new file.

## Fixtures to reuse (`tests/conftest.py`)

- `minimal_config` — a `ConfigDict` for `LinearDINOv3` in standard mode with SGD and `CrossEntropyLoss`. Copy and edit it for another model, loss or `training_mode`.
- `make_meta_model(config, run_name=..., num_classes=...)` — builds a real `MetaModel` with the DINOv3 encoder mocked (`mock_dinov3_encoder`), so no download.
- `tiny_batch` / `tiny_loader` — one batch of 2 images at `IMAGE_SIZE` with masks.

A one-step test for a new loss, following `test_one_train_step_forward_backward`:

```python
@pytest.mark.integration
def test_focal_loss_train_step(minimal_config, tiny_loader, make_meta_model):
    # ConfigDict supports both item and attribute assignment; nested dicts are wrapped.
    minimal_config.training["loss"] = {"type": "ClassWeightedFocalLoss"}
    meta = make_meta_model(minimal_config, run_name="test-focal")
    images, masks = next(iter(tiny_loader))
    outputs = meta.model(images)
    loss, _ = meta.loss(outputs.logits, masks)
    assert torch.isfinite(loss)
    loss.backward()
    meta.optimizer.step()
```

## End-to-end smoke of `scripts/train.py`

`test_standard_pipeline_smoke.py` shows the pattern: `monkeypatch.chdir` to the repo root, point `MLFLOW_TRACKING_URI` at `tmp_path`, patch `mermaidseg.experiment.DATASET_REGISTRY` entries with a tiny synthetic dataset (it needs `__len__`, `__getitem__`, `SOURCE_NAME`, `source_id2name`, `source_name2id`, `num_source_classes`, `set_global_offset`, `num_load_failures`), mock `MetaModel`, then call `_run_training` with `dry_run=True`. Because the model is mocked, use it to test wiring; test real model/loss behaviour with the `integration` fixtures above. Assert on behaviour that matters for the change, for example that concept loading is skipped in standard mode.

Add a smoke test like this for any new `training_mode` or a change to how `_run_training` assembles the run.

## Other checks before a paid run

- `make train-local` (and `train-local-taxonomical`, `train-local-dual`): offline model → loss → hierarchy-eval run on synthetic batches with the cached backbone. See `docs/local-loss-testing.md`.
- `make sm-validate SM_RUN_CONFIG=<run.yaml>`: offline run YAML validation.
- `make sm-smoke`: builds the training image and runs it locally (`docker/jobs/local_smoke.sh`).

## Running

```bash
uv run --extra all --group tests pytest -m integration -v
uv run --extra all --group tests pytest -m smoke -v
uv run --extra all --group tests pytest tests/test_standard_pipeline_smoke.py -vv -s
```

Markers are registered in `pyproject.toml` (`slow`, `integration`, `live`, `smoke`, `mps`) and pytest runs with `--strict-markers`, so a typo'd marker fails. CI (`.github/workflows/tests.yml`) skips `slow`, `integration`, `live` and `mps` (so `smoke` tests do run in CI; `mps` tests run only on Apple silicon and are auto-skipped elsewhere by `tests/conftest.py`); run integration tests yourself before opening a PR that touches the training path. `live` tests need S3 and/or CoralNet access and are deselected by default.
