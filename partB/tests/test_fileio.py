"""Testy hashy, kanonicznego JSON, zapisu atomowego i odczytu JSON z partb.fileio."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from partb import fileio


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_fileio_does_not_import_torch_or_data() -> None:
    code = (
        "import sys, partb.fileio; "
        "bad = [m for m in sys.modules if m == 'torch' or m.startswith('partb.data')]; print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_fileio_source_has_no_forbidden_imports() -> None:
    tree = ast.parse(Path(fileio.__file__).read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not {n for n in names if n.split(".")[0] == "torch" or n.startswith("partb.data")}


def test_modes() -> None:
    assert fileio.FILE_MODE == 0o644
    assert fileio.READ_ONLY == 0o444


def test_canonical_json_is_order_independent() -> None:
    assert fileio.canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'
    assert fileio.sha256_json({"a": 1, "b": 2}) == fileio.sha256_json({"b": 2, "a": 1})


def test_canonical_json_rejects_nan() -> None:
    with pytest.raises(ValueError):
        fileio.canonical_json({"x": float("nan")})


def test_file_sha256_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    data = os.urandom(3 * fileio.CHUNK_BYTES + 17)
    path.write_bytes(data)
    assert fileio.file_sha256(path) == hashlib.sha256(data).hexdigest()


def test_sha256_bytes_matches_file_hash(tmp_path: Path) -> None:
    assert fileio.sha256_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest()
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")
    assert fileio.file_sha256(path) == fileio.sha256_bytes(b"abc")


def test_write_bytes_atomic_creates_parent_and_sets_mode(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b.bin"
    fileio.write_bytes_atomic(target, b"xyz", mode=fileio.READ_ONLY)
    assert target.read_bytes() == b"xyz"
    assert _mode(target) == fileio.READ_ONLY
    fileio.write_bytes_atomic(target, b"new")
    assert target.read_bytes() == b"new"
    assert _mode(target) == fileio.FILE_MODE


def test_write_text_atomic_creates_parents_and_is_world_readable(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b.txt"
    fileio.write_text_atomic(target, "zażółć")
    assert target.read_text(encoding="utf-8") == "zażółć"
    assert _mode(target) == fileio.FILE_MODE


def test_write_json_atomic_writes_and_leaves_no_tmp(tmp_path: Path) -> None:
    target = tmp_path / "manifest.json"
    fileio.write_json_atomic(target, {"b": 2, "a": "zażółć"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": "zażółć", "b": 2}
    assert _mode(target) == fileio.FILE_MODE
    fileio.write_json_atomic(target, {"a": 3})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 3}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json"]


def test_read_only_file_can_be_replaced_atomically(tmp_path: Path) -> None:
    target = tmp_path / "x.json"
    fileio.write_json_atomic(target, {"a": 1}, mode=fileio.READ_ONLY)
    assert _mode(target) == fileio.READ_ONLY
    fileio.write_json_atomic(target, {"a": 2}, mode=fileio.READ_ONLY)
    assert fileio.read_json(target) == {"a": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_write_json_atomic_uses_os_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy(src: str, dst: str) -> None:
        calls.append((str(src), str(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(fileio.os, "replace", spy)
    target = tmp_path / "x.json"
    fileio.write_json_atomic(target, {"k": 1})
    assert len(calls) == 1
    assert Path(calls[0][0]).parent == tmp_path
    assert calls[0][1] == str(target)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_failed_write_keeps_old_file_and_removes_tmp(tmp_path: Path, bad: float) -> None:
    target = tmp_path / "m.json"
    fileio.write_json_atomic(target, {"old": True})
    with pytest.raises(ValueError):
        fileio.write_json_atomic(target, {"bad": bad})
    assert json.loads(target.read_text(encoding="utf-8")) == {"old": True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.json"]


def test_save_npy_atomic_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "logp.npy"
    values = np.array([-1.5, -2.25], dtype=np.float64)
    fileio.save_npy_atomic(target, values)
    loaded = np.load(target)
    assert loaded.dtype == np.float64
    np.testing.assert_array_equal(loaded, values)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["logp.npy"]
    with pytest.raises(ValueError, match=".npy"):
        fileio.save_npy_atomic(tmp_path / "logp.bin", values)


def test_save_npy_atomic_creates_parent_and_keeps_shape(tmp_path: Path) -> None:
    array = np.arange(6, dtype=np.uint16).reshape(2, 3)
    fileio.save_npy_atomic(tmp_path / "d" / "a.npy", array)
    assert np.array_equal(np.load(tmp_path / "d" / "a.npy", allow_pickle=False), array)


def test_read_json_reports_the_file(tmp_path: Path) -> None:
    (tmp_path / "l.json").write_text("[1]", encoding="utf-8")
    assert fileio.read_json(tmp_path / "l.json") == [1]
    bad = tmp_path / "zly.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="zly.json"):
        fileio.read_json(bad)


def test_read_json_object_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.json"):
        fileio.read_json_object(bad)
    lst = tmp_path / "list.json"
    lst.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="obiektu"):
        fileio.read_json_object(lst)
    good = tmp_path / "good.json"
    good.write_text('{"a": 1}', encoding="utf-8")
    assert fileio.read_json_object(good) == {"a": 1}


def test_write_atomic_with_creates_parent_and_sets_mode(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "model.pt"
    fileio.write_atomic_with(target, lambda handle: handle.write(b"w"))
    assert target.read_bytes() == b"w"
    assert _mode(target) == fileio.FILE_MODE


def test_write_atomic_with_streams_and_keeps_old_file_on_error(tmp_path: Path) -> None:
    target = tmp_path / "model.pt"
    fileio.write_atomic_with(target, lambda handle: handle.write(b"old"))
    assert target.read_bytes() == b"old"

    def half_then_fail(handle: object) -> None:
        handle.write(b"half")  # type: ignore[attr-defined]
        raise OSError("dysk pełny")

    with pytest.raises(OSError, match="dysk"):
        fileio.write_atomic_with(target, half_then_fail)
    assert target.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.pt"]


def test_write_npy_record_puts_file_hash_under_hash_key(tmp_path: Path) -> None:
    npy = tmp_path / "wynik.npy"
    fileio.save_npy_atomic(npy, np.arange(4.0))
    record = fileio.write_npy_record(npy, {"model_sha256": "m", "batch_size": 2}, hash_key="logp_sha256")
    assert record == {"model_sha256": "m", "batch_size": 2, "logp_sha256": fileio.file_sha256(npy)}
    assert fileio.npy_record_path(npy) == tmp_path / "wynik.json"
    assert fileio.read_json_object(fileio.npy_record_path(npy)) == record


def test_npy_record_problem_checks_expected_fields_then_file(tmp_path: Path) -> None:
    npy = tmp_path / "wynik.npy"
    fileio.save_npy_atomic(npy, np.arange(4.0))
    record = fileio.write_npy_record(npy, {"model_sha256": "m"}, hash_key="h")
    assert fileio.npy_record_problem(npy, record, {"model_sha256": "m"}, hash_key="h") is None
    problem = fileio.npy_record_problem(npy, record, {"model_sha256": "x"}, hash_key="h")
    assert problem == "model_sha256 m zamiast x"
    fileio.save_npy_atomic(npy, np.zeros(4))
    assert fileio.npy_record_problem(npy, record, {"model_sha256": "m"}, hash_key="h").startswith("h ")
    npy.unlink()
    assert fileio.npy_record_problem(npy, record, {}, hash_key="h") == f"brak pliku {npy}"
