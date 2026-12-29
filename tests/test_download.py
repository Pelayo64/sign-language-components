"""Tests of the dataset download, without using the network."""

import hashlib
import io
import urllib.request
import zipfile
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from src.data import download


class FakeResponse(io.BytesIO):
    """Answer of a server that can resume downloads."""

    def __init__(self, content: bytes, content_type: str) -> None:
        super().__init__(content)
        self.status = 206
        self.headers = Message()
        self.headers["Content-Type"] = content_type


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> bytes:
    """Serves a small zip with two videos instead of LSA64."""

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as content:
        content.writestr("all_cut/001_001_001.mp4", b"first")
        content.writestr("all_cut/001_001_002.mp4", b"second")
    data = buffer.getvalue()

    def fake_urlopen(request: urllib.request.Request, **_: Any) -> FakeResponse:
        start = int(str(request.get_header("Range"))[len("bytes=") : -1])
        return FakeResponse(data[start:], "application/octet-stream")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(download, "DATASET_SIZE", len(data))
    monkeypatch.setattr(download, "DATASET_SHA256", hashlib.sha256(data).hexdigest())
    return data


def test_download_resumes_and_unzips(archive: bytes, tmp_path: Path) -> None:
    """An interrupted download continues and the videos are unzipped."""

    videos_dir = tmp_path / "lsa64_cut"
    videos_dir.with_suffix(".zip").write_bytes(archive[:50])
    download.download_dataset(videos_dir, 2)
    assert len(list(videos_dir.rglob("*.mp4"))) == 2
    assert not videos_dir.with_suffix(".zip").exists()


def test_download_is_skipped_when_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is downloaded when the videos are already there."""

    (tmp_path / "001_001_001.mp4").touch()
    monkeypatch.setattr(urllib.request, "urlopen", None)
    download.download_dataset(tmp_path, 1)


def test_corrupt_file_is_deleted(tmp_path: Path) -> None:
    """A wrong file is removed so that the next attempt starts again."""

    path = tmp_path / "file.zip"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="corrupt"):
        download.verify_file(path, "0" * 64)
    assert not path.exists()


def test_web_page_is_not_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The error page of Google Drive is not mistaken for the dataset."""

    page = FakeResponse(b"<html>", "text/html")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: page)
    with pytest.raises(ConnectionError, match="Google Drive"):
        download.download_file("https://example.com", tmp_path / "file.zip", 10)
    assert not (tmp_path / "file.zip").exists()
