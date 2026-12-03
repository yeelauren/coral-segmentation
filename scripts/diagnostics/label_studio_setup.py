#!/usr/bin/env python
"""Create a Label Studio project for a rendered prediction set (see
render_predictions.py).

Creates the project with the set's ``label_config.xml``, attaches a Local Storage at the
set folder BEFORE importing (images are served only from attached storage; never sync
it, which would duplicate tasks), imports ``tasks.json``, then adds saved Data Manager
tabs.

Needs a running local Label Studio (``make label-studio``) and an API token:
``LABEL_STUDIO_API_KEY`` (Account & Settings -> Access token; personal access tokens and
legacy tokens both work). ``LABEL_STUDIO_URL`` defaults to
http://127.0.0.1:8080.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import requests

TIMEOUT = 120


def auth_header(base_url: str, api_key: str) -> dict[str, str]:
    """Personal access tokens (JWT refresh tokens) are exchanged for an access token."""
    if api_key.count(".") == 2:
        resp = requests.post(
            f"{base_url}/api/token/refresh", json={"refresh": api_key}, timeout=TIMEOUT
        )
        resp.raise_for_status()
        return {"Authorization": f"Bearer {resp.json()['access']}"}
    return {"Authorization": f"Token {api_key}"}


def saved_tabs(run_labels: list[str]) -> list[dict[str, Any]]:
    """Data Manager tabs: rare corals, worst photos per run, model disagreement."""

    def string_filter(field: str, operator: str, value: str) -> dict[str, Any]:
        return {
            "filter": f"filter:tasks:data.{field}",
            "operator": operator,
            "type": "String",
            "value": value,
        }

    tabs = [
        {
            "title": "Rare classes",
            "filters": {
                "conjunction": "and",
                "items": [string_filter("rare_classes", "not_equal", "|")],
            },
            "ordering": ["-tasks:data.rare_points"],
        },
        {
            "title": "Models disagree",
            "filters": {"conjunction": "and", "items": []},
            "ordering": ["-tasks:data.n_models_disagree"],
        },
    ]
    for run in run_labels:
        tabs.append(
            {
                "title": f"Worst: {run}",
                "filters": {"conjunction": "and", "items": []},
                "ordering": [f"tasks:data.acc_lb_{run}"],
            }
        )
        tabs.append(
            {
                "title": f"Worst hard coral: {run}",
                "filters": {"conjunction": "and", "items": []},
                "ordering": [f"tasks:data.acc_hc_{run}"],
            }
        )
    return tabs


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "set_dir", type=Path, help="rendered set folder (data/label_studio_viewer/<set>)"
    )
    ap.add_argument("--url", default=os.environ.get("LABEL_STUDIO_URL", "http://127.0.0.1:8080"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    api_key = os.environ.get("LABEL_STUDIO_API_KEY")
    if not api_key:
        raise SystemExit(
            "Set LABEL_STUDIO_API_KEY (Label Studio: Account & Settings -> Access token)"
        )
    set_dir = args.set_dir.resolve()
    manifest = json.loads((set_dir / "manifest.json").read_text())
    base = args.url.rstrip("/")
    session = requests.Session()
    session.headers.update(auth_header(base, api_key))

    project = session.post(
        f"{base}/api/projects",
        json={
            "title": f"viewer: {manifest['set']}",
            "label_config": (set_dir / "label_config.xml").read_text(),
        },
        timeout=TIMEOUT,
    )
    project.raise_for_status()
    project_id = project.json()["id"]
    logging.info("Created project %s (id %d)", manifest["set"], project_id)

    storage = session.post(
        f"{base}/api/storages/localfiles",
        json={
            "project": project_id,
            "title": manifest["set"],
            "path": str(set_dir),
            "use_blob_urls": False,
        },
        timeout=TIMEOUT,
    )
    storage.raise_for_status()
    logging.info("Attached local storage at %s (not synced; tasks are imported instead)", set_dir)

    tasks = json.loads((set_dir / "tasks.json").read_text())
    imported = session.post(f"{base}/api/projects/{project_id}/import", json=tasks, timeout=600)
    imported.raise_for_status()
    logging.info("Imported %s tasks", imported.json().get("task_count", len(tasks)))

    for tab in saved_tabs(list(manifest["runs"])):
        resp = session.post(
            f"{base}/api/dm/views", json={"project": project_id, "data": tab}, timeout=TIMEOUT
        )
        if resp.ok:
            logging.info("Added Data Manager tab %r", tab["title"])
        else:  # tab format varies across versions; the tasks are usable without them
            logging.warning(
                "Couldn't add tab %r (%s): %s", tab["title"], resp.status_code, resp.text[:200]
            )
    logging.info("Open %s/projects/%d", base, project_id)


if __name__ == "__main__":
    main()
