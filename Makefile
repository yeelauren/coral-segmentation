.PHONY: sync logs lcc-log check kernel \
	train-local train-local-taxonomical train-local-dual compare-local compare-local-coralnet \
	local-coralnet local-coralnet-smoke local-coralnet-short local-coralnet-long \
	render-predictions label-studio label-studio-setup \
	sm-sync sm-check sm-validate sm-dry-run sm-launch sm-smoke sm-require-env \
	sm-jobs sm-status sm-logs sm-errors sm-metrics sm-require-job

# Re-sync the uv environment and Jupyter kernel from the current branch.
# Equivalent to re-running the LCC without restarting the space.
sync:
	bash scripts/sync_env.sh

# Register the Jupyter kernel only (no git pull, no uv sync).
# Useful after a full uv sync already ran.
kernel:
	uv run python -m ipykernel install \
		--user \
		--name=mermaid-seg \
		--display-name "Python (mermaid-seg)"

# Tail training logs. Requires at least one logs/train_*.log file to exist.
logs:
	tail -f logs/train_*.log

# Tail the LCC startup log on EFS.
# Shows progress of the background uv sync + kernel registration.
lcc-log:
	tail -f ~/lcc-setup.log

# Validate the notebook environment: env vars, AWS session, MLflow version.
check:
	uv run python -c "\
from nbs.nb_setup import check_env, check_aws_session, check_mlflow_version; \
check_env(); \
check_aws_session(); \
check_mlflow_version()"

# --- Local loss smoke test (see docs/local-loss-testing.md) ---
# Fully OFFLINE: builds the real model (cached DINOv3 backbone) + the real taxonomical/dual loss +
# hierarchy eval over synthetic batches, and runs a few train steps. No S3, no creds, no network —
# exercises exactly the wiring unit tests miss (model-output -> loss shapes, buffer/device
# placement, the new loss components + hierarchy metrics). HF_HUB_OFFLINE avoids any hub lookup.
LOCAL_MODEL_CONFIG    ?= configs/model_config_dinov3_lora_qv_r8.yaml
LOCAL_TRAINING_CONFIG ?= configs/training_config_dinov3_lora_taxonomical.yaml

# Generic: override LOCAL_MODEL_CONFIG / LOCAL_TRAINING_CONFIG to smoke any model + loss combo.
train-local:
	HF_HUB_OFFLINE=1 uv run python scripts/diagnostics/local_loss_smoke.py \
		--model-config $(LOCAL_MODEL_CONFIG) \
		--training-config $(LOCAL_TRAINING_CONFIG)

# TaxonomicalLoss (CE + tree-distance + level CE) on the LoRA q/v model.
train-local-taxonomical: LOCAL_MODEL_CONFIG    = configs/model_config_dinov3_lora_qv_r8.yaml
train-local-taxonomical: LOCAL_TRAINING_CONFIG = configs/training_config_dinov3_lora_taxonomical.yaml
train-local-taxonomical: train-local

# DualTaxonomicalLoss (adds masked morphology BCE) on the dual head.
train-local-dual: LOCAL_MODEL_CONFIG    = configs/model_config_dinov3_dual_lora_qv_r8.yaml
train-local-dual: LOCAL_TRAINING_CONFIG = configs/training_config_dinov3_dual_taxonomical.yaml
train-local-dual: train-local

# Controlled offline comparison: CE baseline vs Taxonomical vs Dual on a structured synthetic task
# where the hierarchy is real (siblings look alike). A mechanism demo, NOT a coral-quality verdict.
COMPARE_ARGS ?= --steps 80 --noise 1.2
compare-local:
	HF_HUB_OFFLINE=1 uv run python scripts/diagnostics/local_loss_compare.py $(COMPARE_ARGS)

# Same CE-vs-Taxonomical-vs-Dual comparison, but on the REAL downloaded CoralNet subset
# (data/coralnet_local_subset) instead of synthetic patches: real reef photos, real benthic
# hierarchy, real coral-genus confusion. Loss weights default to the taxonomical training config.
# Needs the subset on disk; fetches + caches the public benthic hierarchy on first run (no creds).
COMPARE_CORALNET_ARGS ?= --n-train 20 --n-val 10 --steps 60
compare-local-coralnet:
	HF_HUB_OFFLINE=1 uv run python scripts/diagnostics/local_loss_compare_coralnet.py $(COMPARE_CORALNET_ARGS)

# --- Local CoralNet training on the downloaded subset (no AWS) ---
# Runs the real dataset -> registry -> fit() path (scripts/diagnostics/local_train_coralnet.py;
# LOCAL_ENGINE=legacy trains through train_model instead)
# on data/coralnet_local_subset, on MPS/CUDA/CPU. Val holds out ~15% of every source's images
# (--val-mode images); use --val-mode source for the whole-source 5086 holdout. Logs + a results
# JSON (with per-class IoU and class names) land in LOCAL_RUNS_DIR (gitignored under data/).
# CORALNET_LOCAL_ROOT may list several dirs, read as one dataset; CORALNET_LOCAL_ALL adds the
# top-up download (581 more sources). In a worktree, point it at the main checkout's data/.
CORALNET_LOCAL_ROOT ?= data/coralnet_local_subset
CORALNET_LOCAL_ALL  ?= data/coralnet_local_subset data/coralnet_local_topup
LOCAL_RUNS_DIR      ?= data/local_runs
LOCAL_CORALNET_ARGS ?= --val-mode images --per-class --epochs 5 --iters-per-epoch 100 --val-iters 50
LOCAL_CORALNET_TAG  ?= custom
# bf16 autocast on MPS: ~1.6x (frozen) / 1.27x (LoRA) faster with the same val mIoU (#208).
# LOCAL_AMP=--no-mixed-precision for an fp32 run; LOCAL_AMP= to keep the training config's setting.
LOCAL_AMP           ?= --mixed-precision
# Training loop: lightning (fit) or legacy (train_model). Each run is tagged engine=<engine>.
LOCAL_ENGINE        ?= lightning
# Runs log to a LOCAL MLflow server (start it with `make mlflow-local`), experiment
# local-coralnet, never the SageMaker one. LOCAL_MLFLOW_URI= runs without tracking.
# Each run is tagged recipe=<smoke|short|long|custom>; add your own with
# LOCAL_TAGS="purpose=baseline loss=focal" (key=value, no spaces in values) and
# LOCAL_NOTE="free text" for the run description.
LOCAL_MLFLOW_DIR    ?= $(MAIN_DATA_DIR)/mlflow
LOCAL_MLFLOW_PORT   ?= 5050
LOCAL_MLFLOW_URI    ?= http://127.0.0.1:$(LOCAL_MLFLOW_PORT)
LOCAL_TAGS          ?=
LOCAL_NOTE          ?=

local-coralnet:
	mkdir -p $(LOCAL_RUNS_DIR)
	HF_HUB_OFFLINE=1 uv run python scripts/diagnostics/local_train_coralnet.py \
		--root $(CORALNET_LOCAL_ROOT) --out $(LOCAL_RUNS_DIR) $(LOCAL_CORALNET_ARGS) $(LOCAL_AMP) \
		--engine $(LOCAL_ENGINE) \
		$(if $(LOCAL_MLFLOW_URI),--mlflow-uri $(LOCAL_MLFLOW_URI),--no-mlflow) \
		--tag recipe=$(LOCAL_CORALNET_TAG) $(foreach t,$(LOCAL_TAGS),--tag $(t)) \
		$(if $(LOCAL_NOTE),--note "$(LOCAL_NOTE)",) \
		2>&1 | tee $(LOCAL_RUNS_DIR)/$(LOCAL_CORALNET_TAG)-$$(date +%Y%m%d_%H%M%S).log

# Local MLflow tracking server for the local-coralnet runs (UI at LOCAL_MLFLOW_URI).
# SQLite + artifacts under the MAIN checkout's data/mlflow, so runs survive worktree cleanup.
# Port 5050: macOS AirPlay Receiver holds 5000.
mlflow-local:
	mkdir -p $(LOCAL_MLFLOW_DIR)/artifacts
	uv run mlflow server --host 127.0.0.1 --port $(LOCAL_MLFLOW_PORT) \
		--backend-store-uri sqlite:///$(LOCAL_MLFLOW_DIR)/mlflow.db \
		--artifacts-destination $(LOCAL_MLFLOW_DIR)/artifacts

# ~1 min: a few steps on a small image sample, to check the pipeline end to end.
local-coralnet-smoke: LOCAL_CORALNET_TAG  = smoke
local-coralnet-smoke: LOCAL_CORALNET_ARGS = --val-mode images --per-class --max-train-images 40 \
	--max-val-images 16 --epochs 2 --iters-per-epoch 3 --val-iters 2 --batch-size 4
local-coralnet-smoke: local-coralnet

# ~10 min on an M-series laptop: 5 epochs x 100 steps, batch 8, 400 fixed val images per epoch.
local-coralnet-short: LOCAL_CORALNET_TAG  = short
local-coralnet-short: LOCAL_CORALNET_ARGS = --val-mode images --per-class --epochs 5 \
	--iters-per-epoch 100 --val-iters 50 --batch-size 8
local-coralnet-short: local-coralnet

# ~1.5 h on an M-series laptop: 20 epochs x 200 steps, batch 8, 400 fixed val images per epoch.
local-coralnet-long: LOCAL_CORALNET_TAG  = long
local-coralnet-long: LOCAL_CORALNET_ARGS = --val-mode images --per-class --epochs 20 \
	--iters-per-epoch 200 --val-iters 50 --batch-size 8
local-coralnet-long: local-coralnet

# --- Browse predictions in Label Studio (local only; see scripts/diagnostics/render_predictions.py) ---
# Paths anchor to the MAIN checkout's data/ so this also works from a worktree.
MAIN_DATA_DIR         := $(abspath $(shell git rev-parse --path-format=absolute --git-common-dir)/../data)
LABEL_STUDIO_VERSION  ?= 1.23.2
LABEL_STUDIO_PORT     ?= 8080
RENDER_SET            ?= lora-vs-focal
RENDER_RUNS           ?= lora=20261017_221726 focal=20261017_224513
RENDER_ARGS           ?=

# Render one comparable set of runs (predicts every val photo, checks each rebuilt model
# reproduces its stored results, writes panels + Label Studio files under data/label_studio_viewer/).
render-predictions:
	HF_HUB_OFFLINE=1 uv run python scripts/diagnostics/render_predictions.py --set $(RENDER_SET) \
		$(foreach r,$(RENDER_RUNS),--run $(r)) $(RENDER_ARGS)

# Local Label Studio (pinned, isolated via uvx, bound to 127.0.0.1; serves files under data/).
label-studio:
	LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
	LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=$(MAIN_DATA_DIR) \
	uvx --from label-studio==$(LABEL_STUDIO_VERSION) label-studio start \
		--data-dir $(MAIN_DATA_DIR)/labelstudio_viewer_db --port $(LABEL_STUDIO_PORT) --internal-host 127.0.0.1

# Create a project for a rendered set (needs LABEL_STUDIO_API_KEY; Label Studio must be running).
label-studio-setup:
	uv run python scripts/diagnostics/label_studio_setup.py $(MAIN_DATA_DIR)/label_studio_viewer/$(RENDER_SET)

# --- SageMaker TrainingJob (see wiki/SageMaker-Jobs.md) ---
# Account ARNs in .env (gitignored), loaded by direnv. Login: aws sso login --profile wcs-sso
SM_RUN_CONFIG ?= sagemaker/runs/example-training.yaml

# Read from environment (.env + direnv). Profile name is not a secret.
SM_AWS_ENV = AWS_DEFAULT_REGION=$(AWS_DEFAULT_REGION) AWS_PROFILE=$(SM_AWS_PROFILE)

sm-require-env:
	@test -n "$$SM_ROLE_ARN" || (echo "SM_ROLE_ARN not set — add to .env (see .env.example)" && exit 1)
	@test -n "$$MLFLOW_TRACKING_URI" || (echo "MLFLOW_TRACKING_URI not set — add to .env (see .env.example)" && exit 1)
	@test -n "$$SM_AWS_PROFILE" || (echo "SM_AWS_PROFILE not set — add to .env (e.g. wcs-launcher)" && exit 1)

sm-sync:
	uv sync --extra sagemaker

sm-check: sm-require-env
	$(SM_AWS_ENV) uv run --extra sagemaker python scripts/check_sagemaker_env.py \
		--role-arn $(SM_ROLE_ARN) \
		--check-hf-token

# Offline schema + value validation of a run YAML (and its referenced split configs).
# No AWS creds needed — pure local check. Pass SM_RUN_CONFIG=<path> to target another run.
sm-validate:
	uv run --extra training python -m mermaidseg.experiment validate $(SM_RUN_CONFIG)

sm-dry-run: sm-require-env
	$(SM_AWS_ENV) uv run --extra sagemaker python scripts/launch_training.py \
		--run-config $(SM_RUN_CONFIG) \
		--mlflow-tracking-uri $(MLFLOW_TRACKING_URI) \
		--role-arn $(SM_ROLE_ARN) \
		--dry-run

sm-launch: sm-require-env
	$(SM_AWS_ENV) uv run --extra sagemaker python scripts/launch_training.py \
		--run-config $(SM_RUN_CONFIG) \
		--mlflow-tracking-uri $(MLFLOW_TRACKING_URI) \
		--role-arn $(SM_ROLE_ARN) \
		$(if $(HF_TOKEN),--hf-token $(HF_TOKEN),)

sm-smoke:
	bash docker/jobs/local_smoke.sh training

# Authoritative DataLoader host-RAM proof: runs the RSS/USS repro INSIDE the Linux training image
# (real fork + /proc USS accounting — the macOS default `spawn` does not reproduce the CoW leak).
# Mounts the working tree so it exercises the CURRENT code. --shm-size mirrors SageMaker (the tiny
# 64MB default kills DataLoader workers). Override args via RSS_ARGS=... See
# scripts/diagnostics/dataloader_rss_findings.md.
RSS_IMAGE ?= 554812291621.dkr.ecr.us-east-1.amazonaws.com/mermaid-segmentation-jobs:training-focal-2026-07-23
RSS_ARGS ?= --rows 6000000 --images 100000 --epochs 5 --batches-per-epoch 150 --num-workers 4 --batch-size 16 --out /work/_rss.csv
rss-repro-docker:
	docker run --rm --platform linux/amd64 --shm-size=8g \
		-v "$$(pwd):/work" -w /work -e PYTHONPATH=/work \
		--entrypoint python $(RSS_IMAGE) \
		scripts/diagnostics/dataloader_rss_repro.py $(RSS_ARGS)

# --- SageMaker job debugging / monitoring (see wiki/SageMaker-Jobs.md) ---
# Read-only. Pass JOB=<training-job-name> (the run-id printed at launch, or `make sm-jobs`).
# Uses SM_AWS_PROFILE when set (as the launch targets do); otherwise inherits ambient AWS creds.
SM_REGION ?= us-east-1
SM_LOG_GROUP ?= /aws/sagemaker/TrainingJobs
SM_DEBUG_ENV = AWS_DEFAULT_REGION=$(SM_REGION) $(if $(SM_AWS_PROFILE),AWS_PROFILE=$(SM_AWS_PROFILE),)

sm-require-job:
	@test -n "$(JOB)" || (echo "JOB not set — pass JOB=<training-job-name> (see: make sm-jobs)" && exit 1)

# List the 10 most recent training jobs and their status.
sm-jobs:
	$(SM_DEBUG_ENV) aws sagemaker list-training-jobs \
		--sort-by CreationTime --sort-order Descending --max-results 10 \
		--query 'TrainingJobSummaries[].{Name:TrainingJobName,Status:TrainingJobStatus,Created:CreationTime}' \
		--output table

# Status + failure reason for one job. FailureReason is where SageMaker records the
# container exit ("AlgorithmError: exit code 1"), which the CloudWatch logs may not show.
sm-status: sm-require-job
	$(SM_DEBUG_ENV) aws sagemaker describe-training-job \
		--training-job-name $(JOB) \
		--query '{Status:TrainingJobStatus,Secondary:SecondaryStatus,Failure:FailureReason,Created:CreationTime,End:TrainingEndTime}' \
		--output table

# Tail (follow) a job's CloudWatch logs.
sm-logs: sm-require-job
	$(SM_DEBUG_ENV) aws logs tail $(SM_LOG_GROUP) \
		--log-stream-name-prefix $(JOB)/ --follow

# Grep a job's logs for errors / tracebacks / OOM / disk-full / silent-kill signatures.
sm-errors: sm-require-job
	$(SM_DEBUG_ENV) aws logs filter-log-events \
		--log-group-name $(SM_LOG_GROUP) \
		--log-stream-name-prefix $(JOB) \
		--filter-pattern '?Error ?Traceback ?Exception ?"exit code" ?"killed by signal" ?"No space" ?"out of memory" ?MemoryError' \
		--query 'events[].message' --output text

# Resource utilization over a job's lifetime — the fastest way to tell a silent death apart
# (disk-full vs RAM OOM vs GPU OOM). Window is derived from the job's own start/end time.
sm-metrics: sm-require-job
	@START=$$($(SM_DEBUG_ENV) aws sagemaker describe-training-job --training-job-name $(JOB) --query 'CreationTime' --output text); \
	END=$$($(SM_DEBUG_ENV) aws sagemaker describe-training-job --training-job-name $(JOB) --query 'TrainingEndTime' --output text); \
	if [ "$$END" = "None" ] || [ -z "$$END" ]; then END=$$(date -u +%Y-%m-%dT%H:%M:%SZ); fi; \
	for M in DiskUtilization MemoryUtilization GPUMemoryUtilization CPUUtilization; do \
		echo "=== $$M (max, 5-min buckets) ==="; \
		$(SM_DEBUG_ENV) aws cloudwatch get-metric-statistics \
			--namespace /aws/sagemaker/TrainingJobs --metric-name $$M \
			--dimensions Name=Host,Value=$(JOB)/algo-1 \
			--start-time "$$START" --end-time "$$END" \
			--period 300 --statistics Maximum \
			--query 'Datapoints | sort_by(@,&Timestamp)[].[Timestamp,Maximum]' --output text; \
	done
