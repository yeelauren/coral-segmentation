---
name: sagemaker-lcc-setup
description: >-
  Step-by-step runbook for creating, attaching, and verifying a SageMaker Studio
  JupyterLab Lifecycle Configuration (LCC). Use when setting up a new SageMaker
  space, attaching the LCC to a domain or space, troubleshooting LCC failures,
  or when the user asks "where do I add the LCC". Covers console and CLI paths.
  For LCC script content and environment details, see sagemaker-jupyter.
---

# SageMaker LCC Setup Runbook

## Prerequisites

- The repo is cloned on the space's EFS volume at `~/mermaid-segmentation`,
  `~/SageMaker/mermaid-segmentation`, or a path you export as `PROJECT_DIR` (the script checks
  these in order).
- `scripts/lcc_setup.sh` exists in the repo (the script the LCC will run).
- IAM permissions to create and attach the LCC: `sagemaker:CreateStudioLifecycleConfig`, and
  `sagemaker:UpdateDomain` or `sagemaker:UpdateSpace`. The script itself makes no AWS API calls.
  (Training's `--auto-shutdown` needs `sagemaker:DeleteApp` on the execution role.)

## Step 1 — Create the LCC

### Console

1. Open **SageMaker** → **Admin configurations** → **Lifecycle configurations**.
2. Click **Create configuration**.
3. Settings:
   - **Name**: `mermaid-uv-setup` (or similar — no spaces, lowercase + hyphens).
   - **App type**: **JupyterLab**.
   - **Script**: paste the full contents of `scripts/lcc_setup.sh`.
4. Click **Create**.

### CLI

```bash
aws sagemaker create-studio-lifecycle-config \
    --studio-lifecycle-config-name mermaid-uv-setup \
    --studio-lifecycle-config-app-type JupyterLab \
    --studio-lifecycle-config-content \
        "$(openssl base64 -A -in scripts/lcc_setup.sh)" \
    --region us-east-1
```

Save the returned ARN — you'll need it for attachment.

Use `openssl base64 -A` (as AWS's docs do): it never wraps lines. GNU `base64`, which is what a
Studio terminal has, wraps at 76 columns, and the newlines break the content.

```bash
# Retrieve ARN later if needed
aws sagemaker describe-studio-lifecycle-config \
    --studio-lifecycle-config-name mermaid-uv-setup \
    --region us-east-1 \
    --query 'StudioLifecycleConfigArn' --output text
```

## Step 2 — Attach the LCC

Choose **one** of the three methods below.

### Option A: Domain default (console — recommended)

Sets the LCC as default for **all new spaces** in the domain.

1. **SageMaker** → **Domains** → select **dev-SG-Project**.
2. **Environment** tab → **Lifecycle configurations** section.
3. Click **Attach** → select `mermaid-uv-setup` → **Set as default**.

Existing spaces pick up the new default on their next restart.

### Option B: Domain default (CLI)

```bash
LCC_ARN="arn:aws:sagemaker:us-east-1:ACCOUNT_ID:studio-lifecycle-config/mermaid-uv-setup"

aws sagemaker update-domain \
    --domain-id d-xxxxxxxxxxxx \
    --default-space-settings "{
      \"JupyterLabAppSettings\": {
        \"DefaultResourceSpec\": {
          \"LifecycleConfigArn\": \"$LCC_ARN\"
        },
        \"LifecycleConfigArns\": [\"$LCC_ARN\"]
      }
    }" \
    --region us-east-1
```

### Option C: Single space (CLI)

Attach to one specific space without changing the domain default.

```bash
aws sagemaker update-space \
    --domain-id d-xxxxxxxxxxxx \
    --space-name mermaid-ic-pipeline \
    --space-settings "{
      \"JupyterLabAppSettings\": {
        \"DefaultResourceSpec\": {
          \"LifecycleConfigArn\": \"$LCC_ARN\"
        },
        \"LifecycleConfigArns\": [\"$LCC_ARN\"]
      }
    }" \
    --region us-east-1
```

## Step 3 — Verify

1. **Stop** and **Start** the space (or create a new one) to trigger the LCC.
2. Open a JupyterLab terminal and run:

```bash
# Check the LCC log (all output goes to EFS)
tail -50 ~/lcc-setup.log

# Expected: "[LCC bg] ===== Sync complete ..." at the end
# If the background job is still running, follow live:
make lcc-log
```

3. Confirm the kernel is registered:

```bash
jupyter kernelspec list | grep mermaid-seg
```

4. Validate the full environment:

```bash
make check
```

## Step 4 — First notebook run

Open a notebook, select the **Python (mermaid-seg)** kernel, then run
the standard setup cell (see `sagemaker-jupyter` skill for the full pattern):

```python
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from nbs.nb_setup import check_env, check_aws_session, check_mlflow_version
check_env()
check_aws_session()
check_mlflow_version()
```

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Space fails to start (stuck in "Starting") | LCC exceeded 5-minute timeout | Check CloudWatch `/aws/sagemaker/studio`. Ensure slow work is backgrounded with `nohup ... &`. |
| `~/lcc-setup.log` missing or empty | LCC never ran | Confirm the LCC is attached: Domains → Space settings → Lifecycle config. |
| `[LCC bg]` lines never appear | Background job failed | Check `~/lcc-setup.log` for errors after `[LCC] Background job PID:`. Common: repo not cloned yet, `uv.lock` missing. |
| `mermaid-seg` kernel not in list | Background sync still running | Wait and re-check: `tail -f ~/lcc-setup.log`. Takes ~70s on first run, ~5s on restarts. |
| Space never stops when idle | No idle timeout configured (the LCC doesn't set one) | Set `AppLifecycleManagement.IdleSettings.IdleTimeoutInMinutes` (min 60) per space or as a domain default, in the console or with `update-space` / `update-domain`. |
| `[LCC] Could not determine PROJECT_DIR` | Repo not at a path the script checks | Clone to `~/mermaid-segmentation`, or export `PROJECT_DIR` before the script runs. |
| Script exceeds 16 KB limit | LCC content too large | Trim comments or move logic into a script the LCC calls from the repo. |

## Updating the LCC

When `scripts/lcc_setup.sh` changes:

1. **Console**: Lifecycle configurations → `mermaid-uv-setup` → edit → paste new script → save.
2. **CLI**: Delete and recreate (LCCs are immutable):

```bash
aws sagemaker delete-studio-lifecycle-config \
    --studio-lifecycle-config-name mermaid-uv-setup \
    --region us-east-1

aws sagemaker create-studio-lifecycle-config \
    --studio-lifecycle-config-name mermaid-uv-setup \
    --studio-lifecycle-config-app-type JupyterLab \
    --studio-lifecycle-config-content \
        "$(openssl base64 -A -in scripts/lcc_setup.sh)" \
    --region us-east-1
```

Re-attach is **not** needed if the name stays the same.

3. **Restart** the space to pick up the change.

## Quick reference

| Task | Command |
|------|---------|
| Follow LCC progress | `make lcc-log` |
| Re-sync without restart | `make sync` (runs `scripts/sync_env.sh`) |
| Re-register kernel only | `make kernel` |
| Validate environment | `make check` |
| Follow training logs | `make logs` |
