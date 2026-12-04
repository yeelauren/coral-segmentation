"""Download a chosen list of CoralNet images to a local folder at training size.

This joins steps the S3 pipeline already has, for one image at a time and with a local write
at the end instead of an upload:

1. resolve the original's URL from the image page (``CoralNetDownloader._resolve_one_image_url``);
2. fetch it into memory (the same call ``scripts/coralnet/redownload_truncated_images.py`` makes);
3. validate it (``inspect_image``);
4. resize it (``resize_image_to_threshold``), which reproduces the dimensions the training
   manifest's ``row``/``col`` were scaled to;
5. write ``<root>/images/s<source_id>/<image_id>.jpg``.

Steps 1 and 2 are wrapped in the scraper's ``_with_retry``. The original is never written to
disk. Files that already exist are skipped, so an interrupted run resumes where it stopped, and
the run stops by itself if most recent images are failing.
"""

from __future__ import annotations

import io
import logging
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from PIL import Image

from mermaidseg.datasets.coralnet.etl.config import DEFAULT_RESIZE_THRESHOLD
from mermaidseg.datasets.coralnet.preprocessing.inspect import inspect_image
from mermaidseg.datasets.coralnet.preprocessing.resize import resize_image_to_threshold
from mermaidseg.datasets.coralnet.scraper.downloader import _with_retry

logger = logging.getLogger(__name__)

IMAGE_KEYS = ["source_id", "image_id"]
LOG_COLUMNS = [*IMAGE_KEYS, "status", "bytes_in", "bytes_out", "width", "height", "error"]
_FETCH_TIMEOUT_SECONDS = 60  # same as redownload_truncated_images.py
_WRITTEN_STATUSES = frozenset({"ok", "exists"})


class DownloadAborted(RuntimeError):
    """Raised when so many recent images failed that carrying on would only hammer the site."""


def local_image_path(root: Path, source_id: int, image_id: str) -> Path:
    """Where an image lives locally; matches the existing subset's ``local_path`` layout."""
    return Path(root) / "images" / f"s{source_id}" / f"{image_id}.jpg"


def fetch_bytes(url: str) -> bytes:
    """Fetch one original into memory."""
    response = requests.get(url, timeout=_FETCH_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.content


def _result(target: dict[str, Any], status: str, **fields: Any) -> dict[str, Any]:
    row = dict.fromkeys(LOG_COLUMNS)
    row.update(source_id=int(target["source_id"]), image_id=str(target["image_id"]), status=status)
    row.update(fields)
    return row


def _describe(exc: requests.RequestException) -> str:
    response = getattr(exc, "response", None)
    if isinstance(exc, requests.HTTPError) and response is not None:
        return f"HTTP {response.status_code}"
    return f"{type(exc).__name__}: {exc}"


def _fetch_original(
    downloader: Any, source_id: int, image_id: str
) -> tuple[bytes | None, str, str | None]:
    """Resolve the original's URL and fetch it; returns ``(bytes, status, error)``.

    Each step is retried on transient failures and reported separately, so the log says
    whether the image page or the file download failed. The URL is signed, so it is resolved
    immediately before the fetch rather than in a batch.
    """
    try:
        url = _with_retry(
            lambda: downloader._resolve_one_image_url(f"/image/{image_id}/view/"),
            source_id=source_id,
            page_num=0,
            kind=f"image {image_id} page",
        )
    # RequestException first: some of its subclasses (e.g. MissingSchema) are also ValueErrors.
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        missing = response is not None and response.status_code == 404
        return None, "not_found" if missing else "error", f"page: {_describe(exc)}"
    except ValueError as exc:
        # _resolve_one_image_url raises ValueError when the page has no original image.
        return None, "private", str(exc)
    if not url:
        return None, "error", "page: no original URL"

    try:
        original = _with_retry(
            lambda: fetch_bytes(url),
            source_id=source_id,
            page_num=0,
            kind=f"image {image_id} download",
        )
    except requests.RequestException as exc:
        return None, "error", f"download: {_describe(exc)}"
    return original, "ok", None


def download_one(
    downloader: Any,
    target: dict[str, Any],
    root: Path,
    threshold: int = DEFAULT_RESIZE_THRESHOLD,
) -> dict[str, Any]:
    """Download, validate, resize and save one image; never raises.

    ``target`` needs ``source_id``, ``image_id``, ``load_width`` and ``load_height``. The
    returned row's ``status`` is one of:

    - ``ok``: saved.
    - ``exists``: a non-empty file was already there; nothing was fetched.
    - ``private``: the image page has no original (the source is not public).
    - ``not_found``: the image page returned 404.
    - ``invalid``: the downloaded bytes could not be decoded.
    - ``dim_mismatch``: the resized image is not ``load_width`` x ``load_height``, so the
      manifest's points would not line up. Nothing is saved.
    - ``error``: anything else, including failures that outlasted the retries. ``error`` says
      which step failed.
    """
    try:
        source_id, image_id = int(target["source_id"]), str(target["image_id"])
        destination = local_image_path(root, source_id, image_id)
        if destination.exists() and destination.stat().st_size > 0:
            return _result(target, "exists", bytes_out=destination.stat().st_size)

        original, status, error = _fetch_original(downloader, source_id, image_id)
        if original is None:
            return _result(target, status, error=error)

        inspection = inspect_image(io.BytesIO(original))
        if not inspection.is_valid:
            return _result(
                target,
                "invalid",
                bytes_in=len(original),
                error=f"{inspection.issue_type.value}: {inspection.error_message}",
            )
        resized = resize_image_to_threshold(io.BytesIO(original), threshold=threshold).getvalue()
        width, height = Image.open(io.BytesIO(resized)).size
        sizes = {"bytes_in": len(original), "width": width, "height": height}
        if (width, height) != (int(target["load_width"]), int(target["load_height"])):
            return _result(target, "dim_mismatch", **sizes)

        destination.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary name first so an interrupted run cannot leave a partial file
        # that the "already exists" check would later accept.
        partial = destination.with_name(destination.name + ".part")
        partial.write_bytes(resized)
        os.replace(partial, destination)
        return _result(target, "ok", bytes_out=len(resized), **sizes)
    except Exception as exc:  # noqa: BLE001 — one bad image must not stop the run
        return _result(target, "error", error=f"{type(exc).__name__}: {exc}")


def download_targets(
    downloader: Any,
    targets: pd.DataFrame,
    root: Path,
    *,
    workers: int,
    budget_bytes: int,
    threshold: int = DEFAULT_RESIZE_THRESHOLD,
    on_progress: Callable[[pd.DataFrame], None] | None = None,
    progress_every: int = 500,
    failure_window: int = 200,
    max_failure_share: float = 0.5,
) -> pd.DataFrame:
    """Download ``targets`` in order with ``workers`` threads, stopping at ``budget_bytes``.

    Work is submitted in a sliding window of ``2 * workers`` images so the budget is checked
    as files land: once the bytes on disk for these targets reach the budget, nothing more is
    started, and the images already in flight (at most one window) are allowed to finish.

    If ``max_failure_share`` of the last ``failure_window`` results are ``error``, the site is
    assumed to be down or throttling and :class:`DownloadAborted` is raised instead of working
    through the rest of the list. Per-image outcomes such as ``private`` do not count.

    ``on_progress`` is called with the log so far every ``progress_every`` results and once
    more on the way out, including after an abort or Ctrl-C, which is where the caller saves it.

    Returns one row per image that finished, in completion order.
    """
    rows: list[dict[str, Any]] = []
    recent_errors: deque[bool] = deque(maxlen=failure_window)
    written = 0
    started = time.monotonic()

    def log_so_far() -> pd.DataFrame:
        return pd.DataFrame(rows, columns=LOG_COLUMNS)

    def record(future: Future) -> None:
        nonlocal written
        row = future.result()
        rows.append(row)
        recent_errors.append(row["status"] == "error")
        if row["status"] in _WRITTEN_STATUSES:
            written += int(row["bytes_out"] or 0)
        if len(rows) % progress_every == 0:
            counts = pd.Series([r["status"] for r in rows]).value_counts().to_dict()
            logger.info(
                "%d/%d images, %.2f GB on disk, %.1f images/s, statuses=%s",
                len(rows),
                len(targets),
                written / 1e9,
                len(rows) / max(time.monotonic() - started, 1e-9),
                counts,
            )
            if on_progress is not None:
                on_progress(log_so_far())

    def failing() -> bool:
        full = len(recent_errors) == recent_errors.maxlen
        return full and sum(recent_errors) >= max_failure_share * len(recent_errors)

    pending: set[Future] = set()
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        for target in targets.to_dict("records"):
            if written >= budget_bytes:
                logger.warning("Budget of %.1f GB reached; not starting more", budget_bytes / 1e9)
                break
            if failing():
                raise DownloadAborted(
                    f"{sum(recent_errors)} of the last {len(recent_errors)} images failed; "
                    "CoralNet is probably down or throttling. Rerun later to resume."
                )
            pending.add(executor.submit(download_one, downloader, target, root, threshold))
            if len(pending) >= 2 * workers:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    record(future)
        for future in wait(pending).done:
            record(future)
    finally:
        # After an abort or Ctrl-C, drop the queued images. Ones already being fetched finish
        # in the background; a rerun records their files as ``exists``.
        executor.shutdown(wait=False, cancel_futures=True)
        if on_progress is not None:
            on_progress(log_so_far())
    return log_so_far()


def merge_logs(previous: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Combine a saved log with a new run's log; the newer row wins for each image.

    The exception is a new ``exists`` row for an image the saved log already describes: the
    saved row is kept, because it records the download (bytes in, dimensions) and ``exists``
    only says the file was still there.
    """
    if previous is None or previous.empty:
        return new
    known = pd.MultiIndex.from_frame(previous[IMAGE_KEYS])
    skipped_again = (new["status"] == "exists") & pd.MultiIndex.from_frame(new[IMAGE_KEYS]).isin(
        known
    )
    combined = pd.concat([previous, new[~skipped_again]], ignore_index=True)
    return combined.drop_duplicates(IMAGE_KEYS, keep="last").reset_index(drop=True)
