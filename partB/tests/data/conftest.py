"""Fixtures testów danych: katalog danych w tmp i lokalny serwer HTTP bez internetu."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from partb.data import registry
from partb.data.fsio import file_sha256
from tests.data.helpers import lakh_corpus, make_tar_gz

RANGE_PATTERN = re.compile(r"bytes=(\d+)-$")


@dataclass(frozen=True)
class DataEnv:
    """Katalogi ustawione przez PARTB_DATA_DIR."""

    data_dir: Path

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


@pytest.fixture
def data_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DataEnv:
    env = DataEnv(tmp_path / "data")
    monkeypatch.setenv("PARTB_DATA_DIR", str(env.data_dir))
    return env


def install_lakh_archive(env: DataEnv, monkeypatch: pytest.MonkeyPatch, files: Mapping[str, bytes]) -> None:
    """Archiwum z podanymi plikami w raw/ i wpis rejestru z jego sha256 i rozmiarem."""
    archive = env.raw_dir / "lakh" / "clean_midi.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    make_tar_gz(archive, files)
    real = registry.get_asset("lakh_clean_midi")
    fake = replace(real, sha256=file_sha256(archive), size_bytes=archive.stat().st_size)
    monkeypatch.setattr(
        registry, "ASSETS", tuple(fake if a.name == real.name else a for a in registry.ASSETS)
    )


@pytest.fixture
def lakh_env(data_env: DataEnv, monkeypatch: pytest.MonkeyPatch) -> DataEnv:
    """Mały korpus z tests.data.helpers.lakh_corpus w raw/."""
    install_lakh_archive(data_env, monkeypatch, lakh_corpus())
    return data_env


@dataclass
class ServedFile:
    """Zachowanie serwera testowego. Pola zmienia test przed żądaniem."""

    payload: bytes
    honor_range: bool = True
    truncate_first: int | None = None
    status: int = 200
    range_headers: list[str | None] = field(default_factory=list)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        served: ServedFile = self.server.served  # type: ignore[attr-defined]
        range_header = self.headers.get("Range")
        served.range_headers.append(range_header)
        if served.status != 200:
            self.send_error(served.status)
            return
        start = 0
        match = RANGE_PATTERN.match(range_header or "")
        if match and served.honor_range:
            start = int(match.group(1))
        body = served.payload[start:]
        self.send_response(206 if start else 200)
        if start:
            self.send_header(
                "Content-Range", f"bytes {start}-{len(served.payload) - 1}/{len(served.payload)}"
            )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if served.truncate_first is not None and len(served.range_headers) == 1:
            self.wfile.write(body[: served.truncate_first])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


@dataclass(frozen=True)
class LocalServer:
    url: str
    served: ServedFile


@pytest.fixture
def http_file() -> Iterator[LocalServer]:
    """Serwer na 127.0.0.1 z jednym plikiem. Treść i zachowanie ustawia test."""
    served = ServedFile(payload=b"")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.served = served  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield LocalServer(f"http://127.0.0.1:{server.server_address[1]}/file.bin", served)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
