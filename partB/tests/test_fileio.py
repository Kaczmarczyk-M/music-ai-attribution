"""Testy hashy i atomowego zapisu JSON."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from partb import fileio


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


def test_write_json_atomic_writes_and_leaves_no_tmp(tmp_path: Path) -> None:
    target = tmp_path / "manifest.json"
    fileio.write_json_atomic(target, {"b": 2, "a": "zażółć"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": "zażółć", "b": 2}
    fileio.write_json_atomic(target, {"a": 3})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 3}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json"]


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


def test_failed_write_keeps_old_file_and_removes_tmp(tmp_path: Path) -> None:
    target = tmp_path / "m.json"
    fileio.write_json_atomic(target, {"old": True})
    with pytest.raises(ValueError):
        fileio.write_json_atomic(target, {"bad": float("inf")})
    assert json.loads(target.read_text(encoding="utf-8")) == {"old": True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.json"]


def test_save_npy_atomic_roundtrip(tmp_path: Path) -> None:
    import numpy as np

    target = tmp_path / "logp.npy"
    values = np.array([-1.5, -2.25], dtype=np.float64)
    fileio.save_npy_atomic(target, values)
    loaded = np.load(target)
    assert loaded.dtype == np.float64
    np.testing.assert_array_equal(loaded, values)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["logp.npy"]
    with pytest.raises(ValueError, match=".npy"):
        fileio.save_npy_atomic(tmp_path / "logp.bin", values)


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
