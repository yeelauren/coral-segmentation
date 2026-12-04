"""Download the images in a target list from CoralNet to a local folder at training size.

Takes the ``targets.parquet`` written by ``select_local_topup.py`` and saves each image as
``<root>/images/s<source_id>/<image_id>.jpg``, resized to the dimensions the training manifest
expects. No CoralNet login and no AWS credentials are needed for public sources. Files already
on disk are skipped, so rerun the same command to resume.

Usage:
    uv run --extra coralnet python scripts/coralnet/download_local_topup.py \
        --targets <data>/coralnet_local_topup/targets.parquet \
        --root <data>/coralnet_local_topup --limit 20
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from mermaidseg.datasets.coralnet.etl.config import DEFAULT_RESIZE_THRESHOLD
from mermaidseg.datasets.coralnet.scraper.downloader import CoralNetDownloader
from mermaidseg.datasets.coralnet.scraper.local_download import (
    DownloadAborted,
    download_targets,
    merge_logs,
)

logger = logging.getLogger("download_local_topup")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Folder that holds images/")
    parser.add_argument(
        "--log", type=Path, default=None, help="Default: <root>/download_log.parquet"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Threads (default: the scraper's own setting, MERMAID_CORALNET_SCRAPER_WORKERS)",
    )
    parser.add_argument("--budget-gb", type=float, default=40.0)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N targets")
    parser.add_argument("--threshold", type=int, default=DEFAULT_RESIZE_THRESHOLD)
    args = parser.parse_args(argv)
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    log_path = args.log or args.root / "download_log.parquet"

    targets = pd.read_parquet(args.targets).sort_values("priority")
    if args.limit is not None:
        targets = targets.head(args.limit)

    # Anonymous: public sources serve their image pages without a login.
    downloader = CoralNetDownloader("", "", max_workers=args.workers)
    if not downloader.is_coralnet_reachable():
        logger.error("CoralNet is not responding; nothing was downloaded. Try again later.")
        return 2
    logger.info(
        "Downloading %s images with %d workers", f"{len(targets):,}", downloader.max_workers
    )

    previous = pd.read_parquet(log_path) if log_path.exists() else None

    def save(log: pd.DataFrame) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        merge_logs(previous, log).to_parquet(log_path, index=False)

    try:
        # download_targets hands the log to ``save`` as it goes and once more on the way out,
        # so it is on disk even after an abort or Ctrl-C.
        log = download_targets(
            downloader,
            targets,
            args.root,
            workers=downloader.max_workers,
            budget_bytes=int(args.budget_gb * 1e9),
            threshold=args.threshold,
            on_progress=save,
        )
    except DownloadAborted as exc:
        logger.error("Stopped early: %s Log: %s", exc, log_path)
        return 3

    on_disk = log.loc[log["status"].isin(["ok", "exists"]), "bytes_out"].sum() / 1e9
    print(log["status"].value_counts().to_string())
    print(f"\n{len(log):,} images processed, {on_disk:.2f} GB on disk. Log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
