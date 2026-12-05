"""Pobieranie plików z rejestru do raw/ ze wznawianiem i sprawdzeniem sha256.

Plik z poprawnym sha256 zostaje nietknięty. Inaczej dane idą do <plik>.part, z nagłówkiem
Range od miejsca przerwania. Po pobraniu rozmiar i sha256 muszą się zgadzać z rejestrem.
Dopiero wtedy plik dostaje prawa tylko do odczytu i atomową zmianę nazwy. Zła suma kończy
się błędem bez pliku docelowego. Istniejący plik ze złą sumą nie jest nadpisywany.
Pozycja bez allow_insecure_http musi dostać odpowiedź z adresu https, także po przekierowaniach.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path

import requests

from partb import paths
from partb.data import registry
from partb.data.fsio import file_sha256, fsync_directory
from partb.data.registry import Asset, get_asset

logger = logging.getLogger(__name__)

CHUNK_BYTES = 1 << 20
TIMEOUT_S = (10.0, 60.0)
ATTEMPTS = 3
RETRY_WAIT_S = 5.0
READ_ONLY = 0o444
CONTENT_RANGE = re.compile(r"bytes (\d+)-")


class DownloadError(RuntimeError):
    """Pobranie albo weryfikacja pliku się nie udała."""


class _RetryableError(Exception):
    """Błąd, po którym warto spróbować jeszcze raz. restart=True oznacza pobieranie od zera."""

    def __init__(self, message: str, *, restart: bool) -> None:
        super().__init__(message)
        self.restart = restart


def verify_file(path: Path, asset: Asset) -> str | None:
    """None, gdy rozmiar i sha256 zgadzają się z rejestrem. Inaczej opis problemu."""
    size = Path(path).stat().st_size
    if size != asset.size_bytes:
        return f"rozmiar {size} B zamiast {asset.size_bytes} B"
    actual = file_sha256(path)
    if actual != asset.sha256:
        return f"sha256 {actual} zamiast {asset.sha256}"
    return None


def _open_response(
    session: requests.Session, asset: Asset, offset: int, timeout: tuple[float, float]
) -> tuple[requests.Response, str]:
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    response = session.get(asset.url, headers=headers, stream=True, timeout=timeout)
    if not asset.allow_insecure_http and not response.url.startswith("https://"):
        response.close()
        raise DownloadError(f"{asset.name}: odpowiedź spoza https, adres końcowy {response.url}")
    status = response.status_code
    if status == 206 and offset:
        match = CONTENT_RANGE.match(response.headers.get("Content-Range", ""))
        if match is None or int(match.group(1)) != offset:
            response.close()
            raise _RetryableError(f"Content-Range nie zaczyna się od {offset}", restart=True)
        return response, "ab"
    if status == 200:
        if offset:
            logger.info("%s: serwer pominął Range, pobieranie od początku", asset.name)
        return response, "wb"
    response.close()
    if status == 416 or status >= 500:
        raise _RetryableError(f"HTTP {status}", restart=status == 416)
    raise DownloadError(f"{asset.name}: HTTP {status} dla {asset.url}")


def _fetch_into(
    part: Path, asset: Asset, session: requests.Session, chunk_bytes: int, timeout: tuple[float, float]
) -> None:
    offset = part.stat().st_size if part.exists() else 0
    if offset > asset.size_bytes:
        logger.warning("%s: plik .part większy niż oczekiwany, pobieranie od początku", asset.name)
        part.unlink()
        offset = 0
    if offset == asset.size_bytes:
        return
    response, mode = _open_response(session, asset, offset, timeout)
    with response, part.open(mode) as handle:
        for chunk in response.iter_content(chunk_size=chunk_bytes):
            handle.write(chunk)
        handle.flush()
        os.fsync(handle.fileno())


def _fetch_with_retries(
    part: Path, asset: Asset, session: requests.Session, *, chunk_bytes: int, attempts: int, wait_s: float
) -> None:
    for attempt in range(1, attempts + 1):
        try:
            _fetch_into(part, asset, session, chunk_bytes, TIMEOUT_S)
            return
        except (requests.RequestException, _RetryableError) as err:
            if attempt == attempts:
                raise DownloadError(
                    f"{asset.name}: pobieranie przerwane po {attempts} próbach: {err}"
                ) from err
            if isinstance(err, _RetryableError) and err.restart:
                part.unlink(missing_ok=True)
            logger.warning("%s: próba %d z %d nieudana: %s", asset.name, attempt, attempts, err)
            time.sleep(wait_s)


def download(
    asset: Asset,
    raw_dir: Path,
    *,
    session: requests.Session | None = None,
    chunk_bytes: int = CHUNK_BYTES,
    attempts: int = ATTEMPTS,
    retry_wait_s: float = RETRY_WAIT_S,
) -> Path:
    """Pobiera jeden plik do raw_dir/asset.dest i zwraca jego ścieżkę."""
    dest = Path(raw_dir) / asset.dest
    if dest.exists():
        problem = verify_file(dest, asset)
        if problem is None:
            logger.info("%s: plik jest i ma poprawne sha256: %s", asset.name, dest)
            return dest
        raise DownloadError(
            f"{dest}: {problem}. Pliku w raw/ nie nadpisuję. "
            "Sprawdź go i usuń ręcznie, potem pobierz ponownie"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    logger.info("%s: pobieranie %s, %d B", asset.name, asset.url, asset.size_bytes)
    own_session = session is None
    active = requests.Session() if own_session else session
    try:
        _fetch_with_retries(
            part, asset, active, chunk_bytes=chunk_bytes, attempts=attempts, wait_s=retry_wait_s
        )
    finally:
        if own_session:
            active.close()
    problem = verify_file(part, asset)
    if problem is not None:
        part.unlink()
        raise DownloadError(f"{asset.name}: {problem}. Plik .part usunięty, pobierz ponownie")
    os.chmod(part, READ_ONLY)
    os.replace(part, dest)
    fsync_directory(dest.parent)
    logger.info("%s: gotowe, sha256 zgodne, plik tylko do odczytu: %s", asset.name, dest)
    return dest


def download_all(
    names: Sequence[str] | None = None,
    *,
    raw_dir: Path | None = None,
    assets: tuple[Asset, ...] | None = None,
    retry_wait_s: float = RETRY_WAIT_S,
) -> tuple[Path, ...]:
    """Pobiera wybrane pozycje rejestru, bez nazw wszystkie, w podanej kolejności."""
    pool = registry.ASSETS if assets is None else assets
    wanted = [asset.name for asset in pool] if names is None else list(names)
    selected = [get_asset(name, pool) for name in wanted]
    target = paths.raw_dir() if raw_dir is None else Path(raw_dir)
    with requests.Session() as session:
        return tuple(
            download(asset, target, session=session, retry_wait_s=retry_wait_s) for asset in selected
        )
