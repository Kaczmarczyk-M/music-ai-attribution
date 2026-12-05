"""Testy zapisu atomowego, uprawnień i odczytu JSON."""

from __future__ import annotations

import stat
from pathlib import Path

import numpy as np
import pytest

from partb.data import fsio


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_write_creates_parents_and_sets_mode(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b.txt"
    fsio.write_text_atomic(target, "treść")
    assert target.read_text(encoding="utf-8") == "treść"
    assert _mode(target) == fsio.FILE_MODE


def test_read_only_file_can_be_replaced_atomically(tmp_path: Path) -> None:
    target = tmp_path / "x.json"
    fsio.write_json_atomic(target, {"a": 1}, mode=fsio.READ_ONLY)
    assert _mode(target) == fsio.READ_ONLY
    fsio.write_json_atomic(target, {"a": 2}, mode=fsio.READ_ONLY)
    assert fsio.read_json(target) == {"a": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_failed_write_leaves_old_file_and_no_temp(tmp_path: Path) -> None:
    target = tmp_path / "x.json"
    fsio.write_json_atomic(target, {"a": 1})
    with pytest.raises(ValueError):
        fsio.write_json_atomic(target, {"a": float("nan")})
    assert fsio.read_json(target) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_npy_round_trip_and_extension_check(tmp_path: Path) -> None:
    array = np.arange(6, dtype=np.uint16).reshape(2, 3)
    fsio.save_npy_atomic(tmp_path / "a.npy", array)
    assert np.array_equal(np.load(tmp_path / "a.npy", allow_pickle=False), array)
    with pytest.raises(ValueError, match=".npy"):
        fsio.save_npy_atomic(tmp_path / "a.bin", array)


def test_read_json_reports_the_file(tmp_path: Path) -> None:
    path = tmp_path / "zly.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="zly.json"):
        fsio.read_json(path)


def test_hashes_are_stable(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")
    assert fsio.file_sha256(path) == fsio.sha256_bytes(b"abc")
    assert fsio.sha256_json({"b": 1, "a": [1, 2]}) == fsio.sha256_json({"a": [1, 2], "b": 1})
