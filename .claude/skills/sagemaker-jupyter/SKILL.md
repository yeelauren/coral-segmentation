---
name: sagemaker-jupyter
description: >-
  SageMaker Studio + JupyterLab practices for mermaid-segmentation: LCC and uv
  on EFS, kernel vs space idle settings, file logging when the browser
  disconnects, MLflow resume, background training and auto-shutdown, CloudWatch
  errors. Also points to AWS guidance on notebook instances vs Studio,
  SageMaker Notebook Jobs (scheduled/non-interactive runs), and official example
  repos. Use for SageMaker Studio, Jupyter on SageMaker, notebook jobs,
  operationalizing notebooks, LCC, idle timeout, MLflow after restart, or
  training disconnects.
---

# SageMaker + Jupyter Best Practices

## The Critical Insight

**Cell outputs freeze when the browser disconnects.** The kernel keeps running
but output only streams while connected. Closing the window freezes what's
displayed — the cell completes silently. Print statements and tqdm bars are
lost. **File-based logging is the only reliable output mechanism.**

## Environment Setup (two layers, independent)

| Layer | Setting | Scope |
|---|---|---|
| SageMaker | Space idle timeout (`IdleSettings`, min 60 min) | Stops the instance when idle. **Not set by this repo's LCC**: set it per space or as a domain default (console, or `update-space`/`update-domain`) |
| Jupyter | `cull_idle_timeout = 0` | Prevents kernel kill during training |

These are completely independent. Both must be configured.

## LCC Script — `scripts/lcc_setup.sh`

Read the script itself rather than a copy (an older copy here drifted). Attaching it is covered by
`/sagemaker-lcc-setup`. What it does, in order:

1. Redirects all output to `~/lcc-setup.log` on EFS (survives restarts; follow with
   `tail -f ~/lcc-setup.log` or `make lcc-log`). An `ERR` trap points at that log and CloudWatch.
2. Finds the repo: `$PROJECT_DIR` if set, else the first of `~/mermaid-segmentation`,
   `~/SageMaker/mermaid-segmentation`, `$PWD/mermaid-segmentation` containing `pyproject.toml`.
   Exits if none has `.jupyter/jupyter_lab_config.py`.
3. Installs `uv` to `~/.local/bin` if missing and copies `.jupyter/jupyter_lab_config.py` to
   `~/.jupyter/`.
4. Backgrounds the slow work with `nohup` so the LCC exits inside the **5-minute** limit:
   `uv sync --extra notebooks --extra coralnet --locked`, registers the `mermaid-seg` kernel
   ("Python (mermaid-seg)"), and prints an import check. First run ~70 s; restarts ~5 s.

It does **not** set the space idle timeout (no `update-space` call). `notebooks` and `coralnet` are
optional **extras** in `pyproject.toml`, so the flag is `--extra`, not `--group`.

**Auto-stop-idle note**: the AWS `autostop.py` sample (from
[amazon-sagemaker-notebook-instance-lifecycle-config-samples](https://github.com/aws-samples/amazon-sagemaker-notebook-instance-lifecycle-config-samples))
targets **classic notebook instances**, not Studio JupyterLab spaces. Studio spaces use native
`AppLifecycleManagement.IdleSettings`.

## Jupyter Config — `.jupyter/jupyter_lab_config.py`

Lives on EFS home, persists across restarts.

```python
c.ServerApp.autosave_interval = 30        # seconds (default: 120)
c.MappingKernelManager.cull_idle_timeout = 0  # never kill idle kernels
c.MappingKernelManager.cull_connected = False
```

## Notebook Setup — `nbs/nb_setup.py`

The project sets env vars with `os.environ` directly — no `python-dotenv`, no
`.env` loading. `nb_setup.py` follows the same pattern: inspect `os.getenv()`,
raise early if something is wrong.

Standard header for every pipeline notebook. TF env vars and
`MLFLOW_TRACKING_URI` **must** come before any `mermaidseg` import (matches
existing pattern in `Base_Pipeline.ipynb` and `Combined_Pipeline.ipynb`):

```python
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

if not os.getenv("MLFLOW_TRACKING_URI"):
    os.environ["MLFLOW_TRACKING_URI"] = "arn:aws:sagemaker:us-east-1:ACCOUNT:mlflow-app/APP-ID"

from nbs.nb_setup import check_env, check_aws_session, check_mlflow_version
check_env()          # raises ValueError if MLFLOW_TRACKING_URI unset or has {region} literal
check_aws_session()  # confirms dev-sm-execution-role is active (IAM auto-refreshes)
check_mlflow_version()  # warns if mlflow < 3; fix: make sync (uv sync --extra notebooks ...)
```

Optional helpers for GPU and space metadata:

```python
from nbs.nb_setup import check_gpu, print_space_info
check_gpu()         # GPU 0: NVIDIA A10G  24 GB total  22 GB free
print_space_info()  # Domain: d-xxx  Space: mermaid-ic-pipeline  Region: us-east-1
```

After `Logger` init, always print the run ID:
```python
print(f"MLflow run_id: {mlflow.active_run().info.run_id}")
# Also check MLflow didn't silently fail:
assert mlflow.active_run() is not None, "MLflow failed to start — check WARNING logs"
```

## Quick Reference — `make` Shortcuts

From the project root in any JupyterLab terminal:

| Command | What it does |
|---|---|
| `make sync` | Runs `scripts/sync_env.sh`: `git pull --ff-only` (skip with `--no-pull`), `uv sync --extra notebooks --extra coralnet --locked`, re-register the kernel, import check |
| `make kernel` | Re-register the `mermaid-seg` kernel only (no pull/sync) |
| `make logs` | `tail -f logs/train_*.log` — follow background training output |
| `make lcc-log` | `tail -f ~/lcc-setup.log` — follow LCC background sync progress |
| `make check` | Run `check_env()` + `check_aws_session()` + `check_mlflow_version()` |

`make sync` is the primary recovery command when packages feel stale or the
kernel shows import errors after a `git pull`. Equivalent to re-running the LCC
without restarting the space.

## Reconnect After Window Close

The kernel is still running. Re-run setup cells, then:

```python
from mermaidseg.logger import resume_run
active_run = resume_run("paste-run-id-from-above")  # returns mlflow.ActiveRun context
```

`resume_run()` calls `get_mlflow_tracking_uri()` before attaching, so it works
as long as `MLFLOW_TRACKING_URI` is set in the env. `nbs/nb_setup.py` also has
`reconnect_mlflow(run_id=None)` for the same job from a notebook.

## Background Training — `scripts/train.py`

For runs longer than a browser session. Cell output won't survive disconnect;
the log file will.

```bash
nohup uv run python scripts/train.py \
    --config-data configs/data_config.yaml \
    --config-training configs/training_config_cbm.yaml \
    --config-model configs/model_config_cbm.yaml \
    --config-logger configs/logger_config.yaml \
    --run-name my_sagemaker_run \
    --auto-shutdown \
    > logs/train_$(date +%Y%m%d_%H%M%S).log 2>&1 &   # --auto-shutdown stops the space after a clean finish
echo $! > logs/train.pid
tail -f logs/train_*.log       # follow from any terminal tab
```

The script uses `logging` (not `print`), catches all exceptions with
`logging.exception()`, handles `SIGTERM` for graceful shutdown, and writes/cleans
up `logs/train.pid`.

`--auto-shutdown` calls `_stop_current_space()` only after a **clean finish** — not
on crash or SIGTERM. It waits 5 s for MLflow to flush, then calls
`sagemaker.delete_app(AppType="JupyterLab", ...)` (there is no "stop space" API), which needs
`sagemaker:DeleteApp` on the execution role. EFS is kept. A crash leaves the space up for
debugging.

## Auto-Shutdown Logic

```
Training finishes + --auto-shutdown   → _stop_current_space() → app deleted ~5 s later
Training crashes                      → space stays up (intentional — debug window)
No --auto-shutdown / browser closed   → space stops only if an idle timeout is configured
```

Unverified: whether a detached `nohup` training process counts as "activity" for the space's
idle timeout. Until someone confirms it, don't rely on the idle timeout to keep a long run alive or
to stop the space afterwards; use `--auto-shutdown`.

## Where to Find Errors

| Failure | Location |
|---|---|
| LCC startup error | CloudWatch → `/aws/sagemaker/studio` → filter by space |
| Background training crash | `logs/train_*.log` (full traceback via `logging.exception`) |
| MLflow silently drops mid-run | `logs/train_*.log` at WARNING level |
| Kernel died | JupyterLab → "Running Terminals and Kernels" sidebar |
| AWS credential error | `check_aws_session()` output; re-run `boto3.client('sts')` |
| MLflow cold start timeout | `RuntimeError` from `mlflow_connect()`: "Could not connect to the MLflow tracking server..." (the URI isn't printed; check `MLFLOW_TRACKING_URI`) |
| SageMaker space logs | CloudWatch → `/aws/sagemaker/studio` |

## pyproject.toml reference

```bash
uv sync --extra notebooks --extra coralnet   # notebook work (what the LCC and make sync install)
uv sync --group dev                          # tests + lint + docformatter
```

`notebooks`, `coralnet`, `training`, `sagemaker` and others are optional **extras**
(`[project.optional-dependencies]`); only `tests`, `lint` and `dev` are dependency **groups**.
There is no `smp` extra. `mlflow` is an unpinned dependency of the `training` extra; `uv.lock`
pins the exact version (3.11.1 as of 2026-12-02).

## Spaces without the LCC

If a space's LCC is set to "none" in the console, a `mermaid-seg` kernel registered by an earlier
LCC run persists on EFS (`ipykernel install --user`) and stays selectable. Run `make sync` after
pulling to bring packages up to date.

## Notebook instances vs SageMaker Studio

This repo’s playbooks target **SageMaker Studio** (domain, spaces, EFS home).
**Classic notebook instances** are a separate product: EC2-backed Jupyter with
different persistence and lifecycle rules.

From AWS docs on [notebook instances](https://docs.aws.amazon.com/sagemaker/latest/dg/nbi.html):

- SageMaker updates notebook instance software on a rolling basis (about every
  90 days). **Restart instances about every 30 days** so patches apply cleanly.
- During some maintenance, **data outside `/home/ec2-user/SageMaker` may not
  persist** — keep artifacts you care about under the SageMaker folder or S3.
- Use the **SageMaker Python SDK** to orchestrate training, endpoints, and
  other APIs instead of hand-rolling Boto3 for common flows; see
  [sagemaker.readthedocs.io](https://sagemaker.readthedocs.io/en/stable).

Studio users: LCC logs go to CloudWatch log group `/aws/sagemaker/studio`, stream
`{domain-id}/{space-name}/JupyterLab/default/LifecycleConfigOnStart`; see
[Debug lifecycle configurations](https://docs.aws.amazon.com/sagemaker/latest/dg/jl-lcc-debug.html).
(The "Jupyter logs in CloudWatch" page is for notebook instances only.)

## Operationalizing notebooks (Notebook Jobs and production habits)

[Notebook Jobs](https://docs.aws.amazon.com/sagemaker/latest/dg/notebook-auto-run.html)
run a notebook **non-interactively** (on demand or on a schedule) as an
underlying training job, with UI support in JupyterLab and pipeline/SDK options
for multiple notebooks, parameters, and parallelism. Typical uses: scheduled
reports, scaling feature engineering after a small-data prototype, drift
monitoring cadences, parameter sweeps.

**Practices that match AWS guidance:**

- Keep the notebook plus any startup/init path **self-contained** (code and
  declared dependencies reproduce in the job environment).
- Read [constraints and considerations](https://docs.aws.amazon.com/sagemaker/latest/dg/notebook-auto-run-constraints.html)
  before relying on jobs (network, images, permissions).
- Confirm **access to external dependencies** (S3, MLflow, EMR, secrets) from
  the execution role and VPC design.
- For local JupyterLab scheduling, follow the
  [installation guide](https://docs.aws.amazon.com/sagemaker/latest/dg/scheduled-notebook-installation.html).
- Optional: admins can preload startup behavior via
  [lifecycle configuration on notebook instances](https://docs.aws.amazon.com/sagemaker/latest/dg/notebook-lifecycle-config.html)
  (Studio uses domain/space LCC patterns — see this skill’s LCC section).

**Alignment with this project:** long runs that must survive disconnect already
use **file logging** and `scripts/train.py` with `nohup`. Notebook Jobs are the
AWS-native path when you want **scheduled** or **pipeline-integrated** notebook
runs without keeping a browser attached; see also
[create notebook job with the SDK](https://docs.aws.amazon.com/sagemaker/latest/dg/create-notebook-auto-run-sdk.html).

### AWS Builder Center — operationalizing notebooks (summary)

Primary source: [Operationalizing Jupyter Notebooks in Amazon SageMaker AI](https://builder.aws.com/content/37YsXZm7LF08LQk3U4Xmvtr12Hu/operationalizing-jupyter-notebooks-in-amazon-sagemaker-ai)
(AWS Builder Center, Dec 2025). Themes useful for MLOps design:

**Why operationalize:** automation/scheduling, modular reusable code,
reproducibility and governance (e.g. MLflow or SageMaker Model Registry),
multi-account or multi-environment isolation.

**Approach A — keep notebooks, minimal refactor**

- **Notebook Jobs:** run on demand or on a schedule; parallel notebooks;
  **parameterize** by tagging a cell with `# parameters` / `parameters` and
  defaults, then override via `NotebookJobStep(..., parameters={...})` in the
  SDK. **Headless jobs run outside Studio** — avoid reliance on **local-only**
  paths, ad hoc shell env, or state that exists only in an interactive session;
  use S3, job parameters, and reproducible env (LCC/container/deps).
- **`@step` (SageMaker Workflows):** wrap Python functions as pipeline steps for
  **incremental** move from notebooks to pipelines; verify **supported data
  types** and limits in current SDK docs.

**Approach B — refactor for SageMaker Pipelines**

- Split into **preprocess / train / evaluate** (or similar) modules; training
  entrypoints read **`SM_CHANNEL_<name>`** (channel names match `fit` / pipeline
  inputs), **`SM_MODEL_DIR`**, **`SM_OUTPUT_DATA_DIR`**, and related job metadata
  env vars per [how SageMaker provides training information to the container](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-running-container.html)
  (channels and `/opt/ml`).
- **Local mode** (Docker) to debug training scripts cheaply; **remote** for
  production scale.

**Multi-environment configuration (hybrid)**

- **Pipeline parameters** — runtime overrides (instance type, bucket URIs,
  flags) with traceable executions.
- **YAML/JSON config files** — structured hyperparameters and paths; often
  supplied via a dedicated **input channel** (e.g. `config`) plus training
  data channels.
- **Custom environment variables** on estimators/steps — flags and non-secret
  runtime context; **secrets** via **Secrets Manager** (not hardcoded).
- **CI/CD** — promote by swapping parameter sets and/or config artifacts between
  dev, staging, and prod.

**Map to this repo:** YAML under `configs/` and CLI-driven **`scripts/train.py`**
already match the “modular script + config” direction; use Notebook Jobs when
the deliverable is still primarily a **notebook** but must run **headless** on a
cadence.

## Official examples and workshops

| Resource | Use for |
|----------|---------|
| [amazon-sagemaker-examples](https://github.com/aws/amazon-sagemaker-examples) | Curated, maintained notebooks (training, inference, features) |
| [amazon-sagemaker-examples-community](https://github.com/aws/amazon-sagemaker-examples-community) | Community examples and variations |
| [amazon-sagemaker-immersion-day-beginners-guide](https://github.com/aws-samples/amazon-sagemaker-immersion-day-beginners-guide) | Workshop-style beginner paths |

**Blog (Notebook Jobs in Studio):** [Operationalize your Amazon SageMaker Studio notebooks as scheduled notebook jobs](https://aws.amazon.com/blogs/machine-learning/operationalize-your-amazon-sagemaker-studio-notebooks-as-scheduled-notebook-jobs)

More URLs (constraints, SDK job creation, CloudWatch): [reference.md](reference.md)
