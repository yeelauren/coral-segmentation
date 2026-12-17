---
name: training-reproducibility-runbook
description: >-
  Reproducibility checklist for MermaidSeg training runs: what the code seeds
  and what it doesn't, determinism, pinning the image and data version,
  checkpoint layout, spot resume vs warm start vs fork, and what gets logged to
  MLflow. Use when planning a run you will report on, when two runs with the
  same seed disagree, or when deciding whether to resume or start a new run
  after changing hyperparameters.
---

# Training Reproducibility Checklist

Make a MermaidSeg run reproducible and traceable. Each item says what the code already does and what you have to do yourself.

**Reproducibility = run YAML + the four split configs + data version + code (image tag / git SHA) + seed.**

## Before the run

- [ ] **Everything is in a committed run YAML.** The run YAML's `config:` block names the four split configs, and `overrides:` holds every CLI value (see `/run-experiment-project`). Don't pass one-off flags by hand for a run you might report on.

- [ ] **Seed set.** `seed` defaults to 42 (`--seed`, or `seed:` under `overrides:`). Set it explicitly anyway so it shows in the run YAML.
  - What the code seeds (`scripts/train.py`): `torch.manual_seed` and `torch.cuda.manual_seed_all`.
  - What it does **not** seed: augmentation. Albumentations 2.x gives each `A.Compose` its own RNG, seeded from OS entropy when no `seed=` is passed, and `mermaidseg/io.py` builds the pipelines without one. Seeding global `random`/NumPy does **not** change augmentation. To make it reproducible, pass `seed=` to `A.Compose` and reseed per DataLoader worker (e.g. `transform.set_random_seed(base_seed + worker_id)` in `worker_init_fn`); otherwise forked workers start from copies of the same augmentation RNG.

- [ ] **Determinism only if you need bit-exact runs.** Nothing in the repo sets `torch.backends.cudnn.deterministic` or `torch.use_deterministic_algorithms`. Turning them on is slower; do it only for CI or a paper's final numbers.

- [ ] **Data version pinned.** CoralNet runs read the parquet named in the run YAML's `job.env` (e.g. `MERMAID_CORALNET_ANNOTATIONS_PATH: etl-outputs/coralnet/<version>/...`). Keep the version in that path; don't point at a "latest".

- [ ] **Code version pinned.** SageMaker runs use the image named in `job.image`. Push a dated tag (`training-YYYY-MM-DD`, see `docker/jobs/CLAUDE.md`) and use it for runs you will report on; `training-latest` moves. The image has no `.git`, so the image tag is your code version.

- [ ] **Validated.** `make sm-validate SM_RUN_CONFIG=<run.yaml>` passes.

## Checkpoints (what the code does)

During training, `CheckpointExport` (`mermaidseg/model/checkpoint_export.py`) writes a Lightning
checkpoint to `<checkpoint_dir>/model_checkpoints/<run_name>/model_epoch<N>.ckpt` on a new best
epoch or every `log_checkpoint` epochs, and hands it to `Logger.save_model_checkpoint`
(`mermaidseg/logger.py`). The file contains:

- Lightning's resume state (`state_dict`, optimizer state, callback state including early stopping, loop counters) plus `batches_seen`, `scheduler_state`, `warmup_state` (LR-warmup progress), `best_monitor` and `excludes_frozen_params`

On a new best epoch it also logs a lean `best-model/model.pt` (weights and metrics only, no
optimizer, scheduler or warmup state) plus `best-model/metadata.json`, and sets the `best_model_logged` /
`best_model_epoch` tags. That file is for inference: it can't be used to resume. Periodic
checkpoints (`log_checkpoint`) also go to `checkpoints/`; local copies are pruned to
`keep_last_n_checkpoints` (default 3).

It also uploads the file to the MLflow run under `checkpoints/`. Names come from `run-name` and the epoch, so keep `run-name` unique per run: the same `run-name` and `checkpoint_dir` overwrites earlier files.

## Resume vs fork

- **Resume** (same run, interrupted) is automatic for SageMaker spot interruptions. The launcher sets `MERMAIDSEG_RUN_ID`; on restart the logger reattaches to that MLflow run and `scripts/train.py` passes its latest `.ckpt` to `fit(ckpt_path=...)`, which restores weights, optimizer, schedulers, LR-warmup progress, early-stopping patience and the epoch count. RNG state is not in the checkpoint, so a resumed run isn't bit-identical. The AMP `GradScaler` state is saved and restored where Lightning uses a scaler (`16-mixed`; `bf16-mixed` has none); this is read from Lightning 2.6.6's code, not exercised by a test here. If the latest checkpoint is not a `.ckpt` (a run started before the Lightning loop), it can't be resumed: `scripts/train.py` logs a warning and starts from epoch 0. There is no manual `--resume` flag.
- **Warm start** (`--model-checkpoint <path>`) loads model weights only, from `best-model/model.pt` or a training `.ckpt`. The optimizer, scheduler and epoch start fresh, so it's a new run: give it a new `run-name`.
- **Fork** (any hyperparameter change): copy the run YAML to a new file, change it, and give it a new `run-name`. Never edit a run YAML that has already run. A run trained with mixed hyperparameters can't be reproduced.

## What gets logged to MLflow

Already logged by `mermaidseg/logger.py`:

- Params from the merged config: scalars under `training` (`training_<key>`) and `model` (`model_<key>`), plus `num_classes`, `run_name`, `log_epochs`, `log_checkpoint`; the full config as `config/config.json`
- Tags `model_type` and `framework`; `resumed_from_run_id` on resumed runs
- Per-epoch train/val metrics; `metric-of-interest` (default `miou`) picks the best checkpoint and drives early stopping
- Checkpoints under `checkpoints/`

Add yourself if you need them:

- The image tag and data version, as tags (`mlflow.set_tag`). They aren't logged automatically.
- Git branch and SHA are tagged only by `Logger.log_benchmark_context` (`benchmark.git_branch`, `benchmark.git_sha`), and show as `unknown` inside the SageMaker image.

## Debugging irreproducibility

Same seed and config, different numbers? Check in this order:

1. **Different image or data.** Compare `job.image` and the data path in `job.env` between the two runs.
2. **Augmentation randomness.** Each `A.Compose` has its own unseeded RNG (see above); this is the usual cause.
3. **DataLoader workers.** PyTorch already reseeds global `random`, NumPy and torch per worker. The gap is the augmentation RNG: forked workers inherit copies of the same `A.Compose` state. `worker_init_fn` (`mermaidseg/datasets/base_dataset.py`) only sets up logging and S3 clients.
4. **Non-deterministic CUDA kernels.** Expected unless determinism is on. Differences around 1e-6 are normal.
5. **Spot resume.** A resumed run continues from the last saved epoch, so the epochs between that checkpoint and the interruption are replayed with different randomness.

## After the run

- [ ] The run appears in the right MLflow experiment (`experiment-name`) with the expected `run-name`.
- [ ] The best checkpoint loads: `torch.load(path, map_location="cpu", weights_only=False)["epoch"]`. `weights_only=False` is needed because the checkpoint holds the config; use it only on checkpoints your own runs produced.
- [ ] The run YAML and split configs haven't changed since launch: `git log --oneline -- <run.yaml> configs/<files>`.
