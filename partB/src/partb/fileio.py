"""Wspólne operacje na plikach: kanoniczny JSON, hashe i zapis atomowy.

Moduł nie importuje torch ani partb.data, więc używają go kod treningu, analizy i pakiet danych.
Każdy zapis idzie przez write_atomic_with: plik tymczasowy w tym samym katalogu, fsync, chmod,
os.replace i fsync katalogu. Po awarii zostaje stary plik albo nowy, nigdy jego część.

Wynik .npy może mieć obok opis .json z sha256 pliku i polami, od których zależy. Opis zapisuje
write_npy_record zawsze po pliku .npy. npy_record_problem sprawdza opis przy odczycie.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO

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


def write_atomic_with(path: Path, write: Callable[[BinaryIO], object], *, mode: int = FILE_MODE) -> None:
    """Wywołuje write na pliku tymczasowym, potem fsync, chmod, os.replace i fsync katalogu.

    Tworzy brakujące katalogi. Błąd w write usuwa plik tymczasowy i zostawia stary plik bez zmian.
    mode to uprawnienia gotowego pliku. READ_ONLY oznacza plik, którego się nie zmienia.
    os.replace podmienia też plik tylko do odczytu, bo decydują prawa do katalogu.
    Strumieniowy write przydaje się przy dużych plikach, na przykład punkcie kontrolnym.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    fsync_directory(target.parent)


def write_bytes_atomic(path: Path, payload: bytes, *, mode: int = FILE_MODE) -> None:
    """Zapis atomowy bajtów, opis w write_atomic_with."""
    write_atomic_with(path, lambda handle: handle.write(payload), mode=mode)


def write_text_atomic(path: Path, text: str, *, mode: int = FILE_MODE) -> None:
    """Zapis atomowy tekstu w UTF-8, opis w write_atomic_with."""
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


def is_json_int(value: Any) -> bool:
    """Liczba całkowita z JSON. bool jest w Pythonie podklasą int, więc tu odpada."""
    return isinstance(value, int) and not isinstance(value, bool)


def npy_record_path(npy: Path) -> Path:
    """Ścieżka opisu .json obok pliku .npy."""
    return Path(npy).with_suffix(".json")


def write_npy_record(npy: Path, fields: Mapping[str, Any], *, hash_key: str) -> dict[str, Any]:
    """Zapisuje opis obok gotowego pliku .npy: fields i sha256 pliku pod hash_key. Zwraca opis."""
    record = {**fields, hash_key: file_sha256(npy)}
    write_json_atomic(npy_record_path(npy), record)
    return record


def npy_record_problem(
    npy: Path, record: Mapping[str, Any], expected: Mapping[str, Any], *, hash_key: str
) -> str | None:
    """Pierwsza niezgodność opisu z expected albo z plikiem .npy. None, gdy wynik jest ważny."""
    for key, value in expected.items():
        if record.get(key) != value:
            return f"{key} {record.get(key)} zamiast {value}"
    if not Path(npy).is_file():
        return f"brak pliku {npy}"
    actual = file_sha256(npy)
    if record.get(hash_key) != actual:
        return f"{hash_key} {record.get(hash_key)}, a plik ma {actual}"
    return None
