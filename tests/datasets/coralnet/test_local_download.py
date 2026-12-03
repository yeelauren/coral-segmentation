"""Unit tests for the local CoralNet image download (no network)."""

from __future__ import annotations

import io
from unittest.mock import patch

import pandas as pd
import pytest
import requests
from PIL import Image

from mermaidseg.datasets.coralnet.scraper import local_download
from mermaidseg.datasets.coralnet.scraper.local_download import (
    LOG_COLUMNS,
    DownloadAborted,
    download_one,
    download_targets,
    local_image_path,
    merge_logs,
)

SLEEP = "mermaidseg.datasets.coralnet.scraper.downloader.time.sleep"


def _jpeg(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 120, 200)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _target(image_id: str = "101", width: int = 2048, height: int = 1024) -> dict:
    return {"source_id": 7, "image_id": image_id, "load_width": width, "load_height": height}


class FakeDownloader:
    """Stands in for CoralNetDownloader: resolves every image page to a fixed URL."""

    max_workers = 4

    def __init__(self, error: Exception | None = None, url: str | None = "https://img/original"):
        self.error = error
        self.url = url
        self.resolved: list[str] = []

    def _resolve_one_image_url(self, rel: str) -> str | None:
        self.resolved.append(rel)
        if self.error is not None:
            raise self.error
        return self.url


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(response=response)


def test_download_one_resizes_to_the_manifest_dimensions(tmp_path):
    downloader = FakeDownloader()
    with patch.object(local_download, "fetch_bytes", return_value=_jpeg(4096, 2048)) as fetch:
        result = download_one(downloader, _target(), tmp_path)

    assert result["status"] == "ok"
    assert downloader.resolved == ["/image/101/view/"]
    fetch.assert_called_once_with("https://img/original")
    saved = local_image_path(tmp_path, 7, "101")
    assert saved == tmp_path / "images" / "s7" / "101.jpg"
    assert Image.open(saved).size == (2048, 1024)
    assert result["bytes_out"] == saved.stat().st_size
    assert (result["width"], result["height"]) == (2048, 1024)
    assert not list(tmp_path.rglob("*.part"))


def test_download_one_keeps_small_jpegs_byte_for_byte(tmp_path):
    original = _jpeg(800, 600)
    with patch.object(local_download, "fetch_bytes", return_value=original):
        result = download_one(FakeDownloader(), _target(width=800, height=600), tmp_path)

    assert result["status"] == "ok"
    assert local_image_path(tmp_path, 7, "101").read_bytes() == original


def test_download_one_skips_files_already_on_disk(tmp_path):
    saved = local_image_path(tmp_path, 7, "101")
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"already here")
    downloader = FakeDownloader()

    with patch.object(local_download, "fetch_bytes") as fetch:
        result = download_one(downloader, _target(), tmp_path)

    assert result["status"] == "exists"
    assert result["bytes_out"] == len(b"already here")
    assert downloader.resolved == []
    fetch.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ValueError("couldn't find original image container (private source?)."), "private"),
        (_http_error(404), "not_found"),
        (_http_error(403), "error"),
    ],
)
def test_download_one_reports_unreachable_images(tmp_path, error, status):
    with patch.object(local_download, "fetch_bytes") as fetch:
        result = download_one(FakeDownloader(error=error), _target(), tmp_path)

    assert result["status"] == status
    fetch.assert_not_called()
    assert not local_image_path(tmp_path, 7, "101").exists()


def test_download_one_reports_a_missing_url(tmp_path):
    result = download_one(FakeDownloader(url=None), _target(), tmp_path)
    assert result["status"] == "error"


def test_download_one_retries_transient_failures(tmp_path):
    attempts = [requests.ConnectionError("reset"), _jpeg(4096, 2048)]

    def flaky(_url: str) -> bytes:
        outcome = attempts.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with patch.object(local_download, "fetch_bytes", side_effect=flaky), patch(SLEEP) as sleep:
        result = download_one(FakeDownloader(), _target(), tmp_path)

    assert result["status"] == "ok"
    assert attempts == []
    sleep.assert_called_once()


def test_download_one_gives_up_after_repeated_transient_failures(tmp_path):
    with (
        patch.object(local_download, "fetch_bytes", side_effect=requests.Timeout("slow")) as fetch,
        patch(SLEEP),
    ):
        result = download_one(FakeDownloader(), _target(), tmp_path)

    assert result["status"] == "error"
    assert "Timeout" in result["error"]
    assert fetch.call_count == 3
    assert not local_image_path(tmp_path, 7, "101").exists()


def test_download_one_rejects_images_whose_size_no_longer_matches(tmp_path):
    # The manifest expects 2048x1024, but the image on CoralNet is now a different shape.
    with patch.object(local_download, "fetch_bytes", return_value=_jpeg(3000, 3000)):
        result = download_one(FakeDownloader(), _target(), tmp_path)

    assert result["status"] == "dim_mismatch"
    assert (result["width"], result["height"]) == (2048, 2048)
    assert not local_image_path(tmp_path, 7, "101").exists()


def test_download_one_rejects_undecodable_bytes(tmp_path):
    with patch.object(local_download, "fetch_bytes", return_value=b"not an image"):
        result = download_one(FakeDownloader(), _target(), tmp_path)

    assert result["status"] == "invalid"
    assert not local_image_path(tmp_path, 7, "101").exists()


def test_download_targets_processes_everything_under_budget(tmp_path):
    targets = pd.DataFrame([_target(str(i)) for i in range(12)])
    with patch.object(local_download, "fetch_bytes", return_value=_jpeg(4096, 2048)):
        log = download_targets(FakeDownloader(), targets, tmp_path, workers=4, budget_bytes=10**12)

    assert len(log) == 12
    assert set(log["status"]) == {"ok"}
    assert len(list((tmp_path / "images" / "s7").glob("*.jpg"))) == 12


def test_download_targets_stops_at_the_budget(tmp_path):
    targets = pd.DataFrame([_target(str(i)) for i in range(40)])
    one_image = len(_resized_bytes())
    with patch.object(local_download, "fetch_bytes", return_value=_jpeg(4096, 2048)):
        log = download_targets(
            FakeDownloader(), targets, tmp_path, workers=2, budget_bytes=one_image * 5
        )

    written = int(log.loc[log["status"] == "ok", "bytes_out"].sum())
    assert written >= one_image * 5  # the stop is checked after writes, so it is reached
    assert len(log) < 40  # ...and the rest of the list is never started
    # In-flight work may finish after the stop: at most one window of extra images.
    assert len(log) <= 5 + 2 * 2 + 1


def _resized_bytes() -> bytes:
    from mermaidseg.datasets.coralnet.preprocessing.resize import resize_image_to_threshold

    return resize_image_to_threshold(io.BytesIO(_jpeg(4096, 2048))).getvalue()


def test_download_targets_reports_progress_through_the_callback(tmp_path):
    targets = pd.DataFrame([_target(str(i)) for i in range(5)])
    seen: list[int] = []
    with patch.object(local_download, "fetch_bytes", return_value=_jpeg(4096, 2048)):
        download_targets(
            FakeDownloader(),
            targets,
            tmp_path,
            workers=2,
            budget_bytes=10**12,
            on_progress=lambda log: seen.append(len(log)),
            progress_every=2,
        )
    assert seen == [2, 4, 5]  # every 2 results, then once more on the way out


def test_merge_logs_keeps_the_latest_status_per_image():
    previous = pd.DataFrame(
        {"source_id": [7, 7], "image_id": ["1", "2"], "status": ["error", "ok"]}
    )
    new = pd.DataFrame({"source_id": [7, 7], "image_id": ["1", "3"], "status": ["ok", "private"]})
    merged = merge_logs(previous, new).set_index("image_id")["status"].to_dict()
    assert merged == {"1": "ok", "2": "ok", "3": "private"}
    assert merge_logs(None, new)["status"].tolist() == ["ok", "private"]


def test_merge_logs_keeps_the_download_record_when_a_rerun_only_finds_the_file():
    previous = pd.DataFrame(
        {"source_id": [7], "image_id": ["1"], "status": ["ok"], "bytes_in": [5_000_000]}
    )
    rerun = pd.DataFrame(
        {"source_id": [7, 7], "image_id": ["1", "2"], "status": ["exists", "exists"]}
    )
    merged = merge_logs(previous, rerun).set_index("image_id")
    assert merged.loc["1", "status"] == "ok"
    assert merged.loc["1", "bytes_in"] == 5_000_000
    assert merged.loc["2", "status"] == "exists"


def test_download_one_does_not_mistake_a_bad_url_for_a_private_source(tmp_path):
    # requests raises MissingSchema (a RequestException *and* a ValueError) for a relative URL.
    downloader = FakeDownloader(url="/media/original.jpg")
    with patch(SLEEP):
        result = download_one(downloader, _target(), tmp_path)
    assert result["status"] == "error"
    assert result["error"].startswith("download: MissingSchema")


def test_download_one_says_which_step_failed(tmp_path):
    with patch.object(local_download, "fetch_bytes", side_effect=_http_error(404)):
        from_download = download_one(FakeDownloader(), _target(), tmp_path)
    from_page = download_one(FakeDownloader(error=_http_error(404)), _target(), tmp_path)

    assert (from_download["status"], from_download["error"]) == ("error", "download: HTTP 404")
    assert (from_page["status"], from_page["error"]) == ("not_found", "page: HTTP 404")


def test_download_one_reports_filesystem_errors_instead_of_raising(tmp_path):
    with patch.object(local_download, "local_image_path", side_effect=OSError("volume gone")):
        result = download_one(FakeDownloader(), _target(), tmp_path)
    assert result["status"] == "error"
    assert "volume gone" in result["error"]


def test_download_targets_with_nothing_to_do_returns_an_empty_log_with_columns(tmp_path):
    log = download_targets(
        FakeDownloader(), pd.DataFrame([_target()]).head(0), tmp_path, workers=2, budget_bytes=1
    )
    assert log.empty
    assert list(log.columns) == LOG_COLUMNS
    previous = pd.DataFrame([{**dict.fromkeys(LOG_COLUMNS), "source_id": 7, "image_id": "1"}])
    assert len(merge_logs(previous, log)) == 1


def test_download_targets_counts_existing_files_toward_the_budget(tmp_path):
    saved = local_image_path(tmp_path, 7, "0")
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"x" * 1000)
    targets = pd.DataFrame([_target(str(i)) for i in range(30)])
    with patch.object(local_download, "fetch_bytes", return_value=_jpeg(4096, 2048)) as fetch:
        log = download_targets(FakeDownloader(), targets, tmp_path, workers=1, budget_bytes=1000)
    assert log["status"].iloc[0] == "exists"
    assert fetch.call_count <= 2  # one window of in-flight work at most


def test_download_targets_aborts_when_most_recent_images_fail_and_still_saves_the_log(tmp_path):
    targets = pd.DataFrame([_target(str(i)) for i in range(200)])
    saved: list[pd.DataFrame] = []
    with pytest.raises(DownloadAborted, match="failed"):
        download_targets(
            FakeDownloader(error=_http_error(403)),
            targets,
            tmp_path,
            workers=2,
            budget_bytes=10**12,
            on_progress=saved.append,
            progress_every=1000,
            failure_window=10,
            max_failure_share=0.5,
        )
    assert len(saved) == 1  # the save on the way out
    assert 10 <= len(saved[0]) < 200
    assert set(saved[0]["status"]) == {"error"}


def test_download_targets_does_not_abort_on_private_or_missing_images(tmp_path):
    targets = pd.DataFrame([_target(str(i)) for i in range(40)])
    log = download_targets(
        FakeDownloader(error=ValueError("no original image container")),
        targets,
        tmp_path,
        workers=2,
        budget_bytes=10**12,
        failure_window=10,
    )
    assert len(log) == 40
    assert set(log["status"]) == {"private"}
