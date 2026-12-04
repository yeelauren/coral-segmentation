---
name: run-experiment-project
description: >-
  Validate, dry-run and launch a MermaidSeg training experiment: the four split
  configs plus a SageMaker run YAML, make sm-validate, python -m
  mermaidseg.experiment dry-run, scripts/train.py --dry-run, make sm-launch and
  job monitoring. Use when someone wants to start a training run, check a run
  YAML or config before launching, set up a new experiment variant, or asks how
  to run training locally or on SageMaker.
---

# Run Experiment (Validator + Launcher)

Validate an experiment before launching it, then run it.

An experiment is **four split config files** plus, for SageMaker, a **run YAML** that names them. There is no single experiment config file and no `configs/experiments/` directory. Read `references/split-config-schema.md` for the per-file schema, valid model names and loss/mode pairing.

## Step 1: The pieces

| Piece | Where | Holds |
|---|---|---|
| Data config | `configs/data_config*.yaml` | datasets, splits, transforms |
| Model config | `configs/model_config*.yaml` | `model.name` and backbone settings |
| Training config | `configs/training_config*.yaml` | `training_mode`, epochs, loss, optimizer, scheduler, `class_subset` |
| Logger config | `configs/logger_config*.yaml` | MLflow settings |
| Run YAML (SageMaker) | `sagemaker/runs/<name>.yaml` or `sagemaker/configs/<name>/run.yaml` | `job:` (image, instance, runtime, `env:`) and `config:` (the four paths + `overrides:`) |

A run YAML looks like this (see `sagemaker/configs/baseline/run.yaml`):

```yaml
job:
  name_prefix: mermaidseg-issue-129-baseline
  image: mermaid-segmentation-jobs:training-latest
  entrypoint: scripts/sagemaker_train_entrypoint.py
  instance_type: ml.g5.2xlarge
  volume_gb: 200
  max_runtime_hours: 48

config:
  config_model: configs/model_config_dinov3_base.yaml
  config_training: configs/training_config_dinov3_base.yaml
  config_data: configs/data_config_dinov3_base.yaml
  config_logger: configs/logger_config.yaml
  overrides:            # Overrides fields, spelled like the scripts/train.py flags
    run-name: issue-129-dinov3-baseline-mermaid-coralnet-tiela
    experiment-name: baselines
    epochs: 200
    seed: 42
    num-workers: 8
    metric-of-interest: miou
    early-stopping: true
    early-stopping-patience: 20
```

## Step 2: Validate offline

No AWS, Hugging Face or network needed:

```bash
make sm-validate SM_RUN_CONFIG=sagemaker/configs/baseline/run.yaml
# same as: uv run --extra training python -m mermaidseg.experiment validate <run.yaml> [<run.yaml> ...]
```

Errors (must fix):
- `job:` and `config:` schemas, including override names.
- The four config files exist, merge, and pass their pydantic schemas (`mermaidseg/config_schema.py`, unknown keys rejected); `optimizer`/`scheduler`/`loss` types and `model.name` resolve.
- The data config declares **exactly** the registered datasets (`pacific_labeled_corals`, `moorea_labeled_corals`, `catlin_seaview`, `mermaid`, `coralnet`, `coralscapes`, `coralscapes_v2`, `benthos_yuval`, `coralnet_local`): a missing one is an error, so disable unwanted datasets with `None` splits rather than deleting them.
- Concept-bottleneck runs: the model must emit `ConceptBottleneckOutput` and the loss must be `ConceptBottleneckLoss`.

Warnings (advisory): `class_subset` names missing from the committed label mapping, `standard` mode with a concept model, worker sizing. It does not check `LinearDual*` + `DualTaxonomicalLoss`; the reviewer agents cover the remaining pairings.

For a second opinion, route to the `mermaid-experiment-reviewer` agent (field-by-field checklist) or `mermaid-experiment-reviewer-internals` (checks the configs against the model/loss code). Both are read-only.

## Step 3: Common issues

| Issue | Fix |
|---|---|
| `model.name` not a class in `mermaidseg/model/models.py` | Use a name from the schema reference; names resolve by `getattr` |
| Loss doesn't match `training_mode` | `standard` → CE / focal / taxonomical; `LinearDual*` → `DualTaxonomicalLoss`; `concept-bottleneck` → `ConceptBottleneckLoss` |
| `scheduler.total_iters` ≠ epochs | Make them match. The epoch scheduler only starts stepping after LR warmup (`scheduler.warmup_iters`, default 2000 iterations if unset). Configs differ: 0 for frozen linear probes, 200 for LoRA, 2000 in `training_config.yaml` and the CBM config |
| Selecting on accuracy | Use `metric-of-interest: miou`; benthic classes are heavily imbalanced |
| `num-workers` > vCPU, or persistent workers with `num-workers` ≥ vCPU on a ≤32 GiB instance | `sm-validate` warns; lower it, or set `persistent-workers: false` (see `wiki/SageMaker-Jobs.md`, "Instance sizing") |
| Data config missing a registered dataset | Add it with `train: None` / `val: None` (validation error otherwise) |
| `run_name` in a YAML config | Not read from YAML; set `run-name` under `overrides:` (or `--run-name`) |
| Config added or changed since the image was built | Rebuild and push the image; configs are baked in at build time |

## Step 4: Dry run

Assemble the whole run (datasets, model, evaluator) without training. This needs S3, Hugging Face and credentials:

```bash
uv run --extra training python -m mermaidseg.experiment dry-run sagemaker/configs/baseline/run.yaml
```

Or run `scripts/train.py` locally with `--dry-run`, which caps training at 3 epochs of 1 batch each:

```bash
uv run --extra training python scripts/train.py \
  --config-data configs/data_config_dinov3_base.yaml \
  --config-model configs/model_config_dinov3_base.yaml \
  --config-training configs/training_config_dinov3_base.yaml \
  --config-logger configs/logger_config.yaml \
  --run-name issue-129-local-check \
  --dry-run
```

For an offline check of model → loss wiring with no S3 or network, use `make train-local` (see `docs/local-loss-testing.md`).

## Step 5: Launch on SageMaker

Needs `SM_ROLE_ARN`, `MLFLOW_TRACKING_URI` and `SM_AWS_PROFILE` in `.env` (see `.env.example`).

```bash
make sm-dry-run SM_RUN_CONFIG=sagemaker/configs/baseline/run.yaml   # print what would be submitted
make sm-launch  SM_RUN_CONFIG=sagemaker/configs/baseline/run.yaml
```

Monitor with the run-id printed at launch:

```bash
make sm-jobs                    # recent jobs + status
make sm-status JOB=<run-id>     # status + FailureReason
make sm-logs   JOB=<run-id>     # follow CloudWatch logs
make sm-errors JOB=<run-id>     # tracebacks / OOM / disk-full
```

See `wiki/SageMaker-Jobs.md` for failures and instance sizing.

## Resuming

- **Spot interruptions resume automatically** (spot is opt-in: `use_spot: true` under `job:`). The launcher gives each job a `MERMAIDSEG_RUN_ID`; on restart the logger reattaches to the same MLflow run and `scripts/train.py` restores model, optimizer, scheduler and epoch from the latest checkpoint.
- **There is no `--resume` flag.** `--model-checkpoint <path>` only loads model weights before training (a warm start). The optimizer, scheduler and epoch count start fresh, so treat it as a new run with a new `run-name`.
- To change hyperparameters, write a new run YAML (fork) rather than editing one that has already run. See `/training-reproducibility-runbook`.

## Naming

Tie runs to GitHub issues:

- Run YAML: `sagemaker/runs/issue_<n>_<description>.yaml` (e.g. `issue_129_dinov3_baseline.yaml`) or `sagemaker/configs/<variant>/run.yaml`
- `job.name_prefix`: `mermaidseg-issue-<n>-<short>`
- `overrides.run-name`: `issue-<n>-<description>`; `overrides.experiment-name` groups runs in MLflow (e.g. `baselines`)

## Reference

- `references/split-config-schema.md` — per-file schema, valid model names, loss/mode pairing, and deprecated patterns to flag.
