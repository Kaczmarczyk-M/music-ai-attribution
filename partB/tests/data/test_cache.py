"""Testy pamięci podręcznej JSONL, z której prepare wznawia pracę."""

from __future__ import annotations

from pathlib import Path

import pytest

from partb.data import cache


def test_missing_file_is_empty(tmp_path: Path) -> None:
    assert cache.read_records(tmp_path / "none.jsonl") == {}


def test_append_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "c" / "cache.jsonl"
    written = cache.append_records(path, iter([{"sha256": "a", "n": 1}, {"sha256": "b", "n": 2}]))
    assert written == 2
    cache.append_records(path, iter([{"sha256": "c", "n": 3}]))
    assert cache.read_records(path) == {
        "a": {"sha256": "a", "n": 1},
        "b": {"sha256": "b", "n": 2},
        "c": {"sha256": "c", "n": 3},
    }


def test_truncated_last_line_is_dropped_and_repaired(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    path.write_text('{"sha256": "a", "n": 1}\n{"sha256": "b", "n', encoding="utf-8")
    assert cache.read_records(path) == {"a": {"sha256": "a", "n": 1}}
    cache.append_records(path, iter([{"sha256": "b", "n": 2}]))
    assert cache.read_records(path) == {"a": {"sha256": "a", "n": 1}, "b": {"sha256": "b", "n": 2}}
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_broken_middle_line_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    path.write_text('{"sha256": "a"}\nzepsute\n{"sha256": "b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="cache.jsonl:2"):
        cache.read_records(path)


def test_record_without_key_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    path.write_text('{"other": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        cache.read_records(path)


def test_records_written_before_a_failure_survive(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"

    def produce() -> object:
        yield {"sha256": "a"}
        raise RuntimeError("przerwane")

    with pytest.raises(RuntimeError):
        cache.append_records(path, produce())
    assert cache.read_records(path) == {"a": {"sha256": "a"}}
