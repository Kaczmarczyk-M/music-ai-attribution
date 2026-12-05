"""Hashe plików i obiektów oraz atomowy zapis plików.

Większość implementacji leży w partb._io, tu zostają dotychczasowe nazwy publiczne.
write_atomic_with służy do strumieniowego zapisu dużych plików, na przykład punktu kontrolnego.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from partb._io import (
    CHUNK_BYTES,
    FILE_MODE,
    canonical_json,
    file_sha256,
    fsync_directory,
    read_json,
    read_json_object,
    save_npy_atomic,
    sha256_bytes,
    sha256_json,
    write_bytes_atomic,
    write_json_atomic,
    write_text_atomic,
)

__all__ = [
    "CHUNK_BYTES",
    "canonical_json",
    "file_sha256",
    "fsync_directory",
    "read_json",
    "read_json_object",
    "save_npy_atomic",
    "sha256_bytes",
    "sha256_json",
    "write_atomic_with",
    "write_bytes_atomic",
    "write_json_atomic",
    "write_text_atomic",
]


def write_atomic_with(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Wywołuje write na pliku tymczasowym, potem fsync, os.replace i fsync katalogu.

    Błąd w write usuwa plik tymczasowy i zostawia stary plik bez zmian.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, FILE_MODE)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    fsync_directory(target.parent)
