"""Testy pobierania na lokalnym serwerze HTTP, bez internetu."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path

import pytest

from partb.data import download
from partb.data.registry import Asset
from tests.data.conftest import LocalServer

PAYLOAD = bytes(range(256)) * 4096


def _asset(url: str, payload: bytes = PAYLOAD, name: str = "test_file", *, insecure: bool = True) -> Asset:
    """Pozycja rejestru dla lokalnego serwera testowego. Serwer działa po http, więc domyślnie insecure."""
    return Asset(
        name=name,
        url=url,
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        license="test",
        license_url="http://127.0.0.1/license",
        dest=f"test/{name}.bin",
        needed_for="test",
        allow_insecure_http=insecure,
    )


def _is_read_only(path: Path) -> bool:
    return not os.stat(path).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_fresh_download_is_verified_and_read_only(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    path = download.download(_asset(http_file.url), tmp_path, chunk_bytes=65536)
    assert path == tmp_path / "test" / "test_file.bin"
    assert path.read_bytes() == PAYLOAD
    assert _is_read_only(path)
    assert not path.with_name(path.name + ".part").exists()


def test_existing_correct_file_is_left_alone(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    asset = _asset(http_file.url)
    path = download.download(asset, tmp_path)
    before = os.stat(path).st_mtime_ns
    assert download.download(asset, tmp_path) == path
    assert len(http_file.served.range_headers) == 1
    assert os.stat(path).st_mtime_ns == before


def test_resume_sends_range_and_appends(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    asset = _asset(http_file.url)
    part = tmp_path / "test" / "test_file.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD[:1000])
    path = download.download(asset, tmp_path)
    assert http_file.served.range_headers == ["bytes=1000-"]
    assert path.read_bytes() == PAYLOAD


def test_server_ignoring_range_restarts_from_zero(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    http_file.served.honor_range = False
    part = tmp_path / "test" / "test_file.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"x" * 1000)
    path = download.download(_asset(http_file.url), tmp_path)
    assert path.read_bytes() == PAYLOAD


def test_dropped_connection_resumes_on_next_attempt(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    http_file.served.truncate_first = 5000
    path = download.download(_asset(http_file.url), tmp_path, chunk_bytes=1000, retry_wait_s=0.0)
    assert path.read_bytes() == PAYLOAD
    assert http_file.served.range_headers[0] is None
    assert http_file.served.range_headers[1] == "bytes=5000-"


def test_checksum_mismatch_leaves_no_file(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = bytes(len(PAYLOAD))
    with pytest.raises(download.DownloadError, match="sha256"):
        download.download(_asset(http_file.url), tmp_path)
    assert not (tmp_path / "test" / "test_file.bin").exists()
    assert not (tmp_path / "test" / "test_file.bin.part").exists()


def test_size_mismatch_leaves_no_file(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD[:-10]
    with pytest.raises(download.DownloadError, match="rozmiar"):
        download.download(_asset(http_file.url), tmp_path)
    assert list((tmp_path / "test").iterdir()) == []


def test_oversized_part_is_discarded(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    part = tmp_path / "test" / "test_file.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"y" * (len(PAYLOAD) + 1))
    path = download.download(_asset(http_file.url), tmp_path)
    assert http_file.served.range_headers == [None]
    assert path.read_bytes() == PAYLOAD


def test_complete_part_is_verified_without_request(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    part = tmp_path / "test" / "test_file.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD)
    path = download.download(_asset(http_file.url), tmp_path)
    assert http_file.served.range_headers == []
    assert path.read_bytes() == PAYLOAD


def test_wrong_existing_file_is_not_overwritten(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    dest = tmp_path / "test" / "test_file.bin"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"stary plik")
    with pytest.raises(download.DownloadError, match="usuń"):
        download.download(_asset(http_file.url), tmp_path)
    assert dest.read_bytes() == b"stary plik"
    assert http_file.served.range_headers == []


def test_http_error_raises(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    http_file.served.status = 404
    with pytest.raises(download.DownloadError, match="404"):
        download.download(_asset(http_file.url), tmp_path, retry_wait_s=0.0)


def test_symlinked_correct_file_is_accepted(tmp_path: Path, http_file: LocalServer) -> None:
    source = tmp_path / "elsewhere.bin"
    source.write_bytes(PAYLOAD)
    dest = tmp_path / "raw" / "test" / "test_file.bin"
    dest.parent.mkdir(parents=True)
    dest.symlink_to(source)
    assert download.download(_asset(http_file.url), tmp_path / "raw") == dest
    assert http_file.served.range_headers == []


def test_download_all_selects_by_name(tmp_path: Path, http_file: LocalServer) -> None:
    http_file.served.payload = PAYLOAD
    assets = (_asset(http_file.url, name="a"), _asset(http_file.url, name="b"))
    paths = download.download_all(["b"], raw_dir=tmp_path, assets=assets)
    assert paths == (tmp_path / "test" / "b.bin",)
    assert not (tmp_path / "test" / "a.bin").exists()
    everything = download.download_all(None, raw_dir=tmp_path, assets=assets)
    assert everything == (tmp_path / "test" / "a.bin", tmp_path / "test" / "b.bin")


def test_download_all_rejects_unknown_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nieznany"):
        download.download_all(["missing"], raw_dir=tmp_path, assets=())


def test_verify_file_reports_problem(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(PAYLOAD)
    asset = _asset("http://127.0.0.1/unused")
    assert download.verify_file(path, asset) is None
    path.write_bytes(PAYLOAD[:-1])
    assert "rozmiar" in (download.verify_file(path, asset) or "")


class _FakeResponse:
    def __init__(self, url: str) -> None:
        self.url = url
        self.status_code = 200
        self.headers: dict[str, str] = {}
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeSession:
    def __init__(self, final_url: str) -> None:
        self.final_url = final_url

    def get(self, url: str, **_kwargs: object) -> _FakeResponse:
        return _FakeResponse(self.final_url)


def test_https_asset_rejects_redirect_to_http(tmp_path: Path) -> None:
    asset = _asset("https://example.invalid/file.bin", insecure=False)
    session = _FakeSession("http://example.invalid/file.bin")
    with pytest.raises(download.DownloadError, match="https"):
        download.download(asset, tmp_path, session=session, attempts=1, retry_wait_s=0.0)  # type: ignore[arg-type]
    assert not (tmp_path / asset.dest).exists()
    assert not (tmp_path / (asset.dest + ".part")).exists()


def test_plain_http_needs_the_registry_exception(tmp_path: Path) -> None:
    asset = _asset("http://example.invalid/file.bin", insecure=False)
    session = _FakeSession(asset.url)
    with pytest.raises(download.DownloadError, match="https"):
        download.download(asset, tmp_path, session=session, attempts=1, retry_wait_s=0.0)  # type: ignore[arg-type]
