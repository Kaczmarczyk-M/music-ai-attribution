"""Wspólne operacje na plikach: kanoniczny JSON, hashe i zapis atomowy.

Moduł nie importuje torch ani partb.data, więc używają go oba pakiety. Zapis idzie przez plik
tymczasowy w tym samym katalogu, fsync, chmod, os.replace i fsync katalogu. Po awarii zostaje
stary plik albo nowy, nigdy jego część.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

CHUNK_BYTES = 1 << 20
FILE_MODE = 0o644
READ_ONLY = 0o444


def canonical_json(obj: Any) -> str:
    """JSON z posortowanymi kluczami i bez spacji. Ten sam obiekt daje zawsze ten sam tekst."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_json(obj: Any) -> str:
    """sha256 kanonicznego JSON obiektu."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """sha256 bajtów jako tekst hex."""
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    """sha256 pliku liczone porcjami po CHUNK_BYTES."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fsync_directory(directory: Path) -> None:
    """Utrwala wpis katalogu po os.replace. Część systemów plików tego nie obsługuje."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as err:
        logger.debug("fsync katalogu %s nieobsługiwany: %s", directory, err)
    finally:
        os.close(fd)


def write_bytes_atomic(path: Path, payload: bytes, *, mode: int = FILE_MODE) -> None:
    """Zapisuje bajty przez plik tymczasowy i os.replace. Tworzy brakujące katalogi.

    mode to uprawnienia gotowego pliku. READ_ONLY oznacza plik, którego się nie zmienia.
    os.replace podmienia też plik tylko do odczytu, bo decydują prawa do katalogu.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    fsync_directory(target.parent)


def write_text_atomic(path: Path, text: str, *, mode: int = FILE_MODE) -> None:
    """Zapis atomowy tekstu w UTF-8, opis w write_bytes_atomic."""
    write_bytes_atomic(path, text.encode("utf-8"), mode=mode)


def write_json_atomic(path: Path, obj: Any, *, mode: int = FILE_MODE) -> None:
    """JSON z wcięciem i posortowanymi kluczami. Ten sam obiekt daje te same bajty."""
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    write_text_atomic(path, text, mode=mode)


def save_npy_atomic(path: Path, array: np.ndarray, *, mode: int = FILE_MODE) -> None:
    """Zapisuje tablicę .npy bez pickle przez plik tymczasowy i os.replace."""
    if Path(path).suffix != ".npy":
        raise ValueError(f"{path}: plik tablicy musi mieć rozszerzenie .npy")
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    write_bytes_atomic(path, buffer.getvalue(), mode=mode)


def read_json(path: Path) -> Any:
    """Czyta plik JSON. Błąd składni daje ValueError z nazwą pliku."""
    source = Path(path)
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ValueError(f"{source}: niepoprawny JSON: {err}") from err


def read_json_object(path: Path) -> dict[str, Any]:
    """Czyta plik JSON, który musi zawierać obiekt."""
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: oczekiwano obiektu JSON, jest {type(data).__name__}")
    return data
