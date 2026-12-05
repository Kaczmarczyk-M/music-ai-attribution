"""Testy wspólnego modułu partb._io i jego reeksportów."""

from __future__ import annotations

import ast
import hashlib
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from partb import _io, fileio
from partb.data import fsio


def test_reexports_are_the_same_objects() -> None:
    for name in ("canonical_json", "sha256_json", "file_sha256", "write_json_atomic", "save_npy_atomic"):
        assert getattr(fileio, name) is getattr(_io, name)
    for name in ("canonical_json", "sha256_bytes", "write_bytes_atomic", "read_json", "fsync_directory"):
        assert getattr(fsio, name) is getattr(_io, name)
    assert fileio.read_json_object is _io.read_json_object
    assert fsio.FILE_MODE == _io.FILE_MODE == 0o644
    assert fsio.READ_ONLY == 0o444


def test_io_does_not_import_torch_or_data() -> None:
    code = (
        "import sys, partb._io; "
        "bad = [m for m in sys.modules if m == 'torch' or m.startswith('partb.data')]; print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_io_source_has_no_forbidden_imports() -> None:
    tree = ast.parse(Path(_io.__file__).read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not {n for n in names if n.split(".")[0] == "torch" or n.startswith("partb.data")}


def test_write_bytes_atomic_creates_parent_and_sets_mode(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b.bin"
    _io.write_bytes_atomic(target, b"xyz", mode=0o444)
    assert target.read_bytes() == b"xyz"
    assert stat.S_IMODE(target.stat().st_mode) == 0o444
    _io.write_bytes_atomic(target, b"new")
    assert target.read_bytes() == b"new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_fileio_writes_are_world_readable_not_mkstemp_private(tmp_path: Path) -> None:
    target = tmp_path / "m.json"
    fileio.write_json_atomic(target, {"a": 1})
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_save_npy_atomic_creates_parent_and_rejects_extension(tmp_path: Path) -> None:
    values = np.arange(3, dtype=np.uint16)
    _io.save_npy_atomic(tmp_path / "d" / "x.npy", values)
    np.testing.assert_array_equal(np.load(tmp_path / "d" / "x.npy"), values)
    with pytest.raises(ValueError, match=".npy"):
        _io.save_npy_atomic(tmp_path / "x.bin", values)


def test_sha256_bytes_and_text_roundtrip(tmp_path: Path) -> None:
    assert _io.sha256_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest()
    _io.write_text_atomic(tmp_path / "t.txt", "zażółć")
    assert (tmp_path / "t.txt").read_text(encoding="utf-8") == "zażółć"


def test_read_json_and_object(tmp_path: Path) -> None:
    (tmp_path / "l.json").write_text("[1]", encoding="utf-8")
    assert _io.read_json(tmp_path / "l.json") == [1]
    with pytest.raises(ValueError, match="obiektu"):
        _io.read_json_object(tmp_path / "l.json")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.json"):
        _io.read_json(tmp_path / "bad.json")


def test_write_atomic_with_creates_parent_and_sets_mode(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "model.pt"
    fileio.write_atomic_with(target, lambda handle: handle.write(b"w"))
    assert target.read_bytes() == b"w"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
