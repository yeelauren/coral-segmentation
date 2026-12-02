"""In-container entrypoint for a mermaid-segmentation TrainingJob.

Reads the run YAML from /opt/ml/input/data/config/, applies any `job.env` keys, then
invokes the training pipeline as `scripts/train.py --run-yaml <path>`. The seg-specific
`config:` block is not translated into CLI flags: train.py reads and validates it itself
through the `ExperimentSpec` model.

This is the **launcher-facing entrypoint** — the surface the launcher script names via
CONTAINER_ENTRYPOINT_SCRIPT. The training pipeline itself stays in mermaidseg/ and
scripts/train.py; this file is a thin adapter that finds the run YAML and hands it over.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import yaml

log = logging.getLogger("seg_train_entrypoint")
CONFIG_DIR = Path("/opt/ml/input/data/config")


def _configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )


def _find_run_yaml() -> Path:
    yamls = sorted(CONFIG_DIR.rglob("*.yaml")) + sorted(CONFIG_DIR.rglob("*.yml"))
    candidates = []
    for p in yamls:
        try:
            parsed = yaml.safe_load(p.read_text())
        except yaml.YAMLError:
            continue
        if isinstance(parsed, dict) and "job" in parsed:
            candidates.append(p)
    if not candidates:
        raise SystemExit(f"No run YAML with a job: block under {CONFIG_DIR}")
    if len(candidates) > 1:
        raise SystemExit(f"Multiple candidate run YAMLs under {CONFIG_DIR}: {candidates}")
    return candidates[0]


def main():
    _configure_logging()
    run_yaml = _find_run_yaml()
    log.info("Loaded run YAML: %s", run_yaml)
    data = yaml.safe_load(run_yaml.read_text())

    # Apply env: from job block (launcher already injected these into
    # the container env, but if a user lands here via `docker run`
    # directly the YAML is the source of truth.)
    for k, v in (data.get("job", {}).get("env") or {}).items():
        os.environ.setdefault(k, str(v))

    # NOTE: we intentionally do NOT auto-enable the disk image cache here. The full image corpus
    # (~741K CoralNet images, often multi-MB, plus MERMAID) exceeds the training volume, and the
    # cache has no eviction bound — so it filled /opt/ml/tmp within ~3 epochs and crashed the job
    # when torch.save (checkpoint) hit `[Errno 28] No space left on device`. The cache remains
    # opt-in via MERMAIDSEG_IMAGE_CACHE_DIR (e.g. local dev with ample disk); it is just not
    # switched on by default for SageMaker runs. See mermaidseg/datasets/utils.py get_image_s3.

    # Only the presence of the seg-specific `config:` block is checked here. scripts/train.py
    # reads the block itself (--run-yaml) and validates it through ExperimentSpec before it sets
    # up logging or training. Doing that validation here would import torch into this process,
    # which stays alive as the parent of the whole job.
    if data.get("config") is None:
        raise SystemExit("Run YAML missing top-level `config:` block.")

    if os.getenv("SMOKE_TEST"):
        log.info("Smoke test OK — skipping train.py invocation")
        return

    cmd = [sys.executable, "-u", "scripts/train.py", "--run-yaml", str(run_yaml)]

    log.info("Invoking: %s", " ".join(cmd))
    rc = subprocess.call(cmd)
    sys.exit(rc)


if __name__ == "__main__":
    main()
