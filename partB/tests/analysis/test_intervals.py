"""Testy dekodowania REMI do melodii i ciągu interwałów."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from partb.analysis import intervals
from partb.data.tokenize import token_ids, tokenizer_json_text
from tests.analysis.conftest import SymbolicData, melody_tokens, score_from_notes


def test_melody_takes_highest_pitch_per_onset_in_time_order() -> None:
    times = np.array([480, 0, 0, 240, 480])
    pitches = np.array([50, 60, 64, 62, 55])
    assert intervals.melody(times, pitches).tolist() == [64, 62, 55]


def test_melody_of_no_notes_is_empty() -> None:
    assert intervals.melody(np.array([], dtype=np.int64), np.array([], dtype=np.int64)).size == 0


def test_melody_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="długoś"):
        intervals.melody(np.array([0, 1]), np.array([60]))


def test_intervals_are_successive_differences() -> None:
    result = intervals.intervals_from_melody(np.array([64, 62, 55, 67]))
    assert result.dtype == np.int16
    assert result.tolist() == [-2, -7, 12]


@pytest.mark.parametrize("melody", [[], [60]])
def test_intervals_of_short_melody_are_empty(melody: list[int]) -> None:
    result = intervals.intervals_from_melody(np.array(melody, dtype=np.int64))
    assert result.dtype == np.int16
    assert result.size == 0


def test_interval_sequence_decodes_chords_to_top_voice(tokenizer: Any) -> None:
    score = score_from_notes([0, 0, 480, 960, 960, 1440], [60, 64, 62, 55, 67, 67])
    ids = token_ids(tokenizer, score).astype(np.uint16)
    assert intervals.interval_sequence(tokenizer, ids).tolist() == [-2, 5, 0]


def test_interval_sequence_of_monophonic_line(tokenizer: Any) -> None:
    ids = melody_tokens(tokenizer, [60, 62, 64, 59, 72])
    assert intervals.interval_sequence(tokenizer, ids).tolist() == [2, 2, -5, 13]


@pytest.mark.parametrize("pitches", [[], [60]])
def test_interval_sequence_with_fewer_than_two_notes(tokenizer: Any, pitches: list[int]) -> None:
    ids = melody_tokens(tokenizer, pitches) if pitches else np.array([3], dtype=np.uint16)
    result = intervals.interval_sequence(tokenizer, ids)
    assert result.size == 0
    assert result.dtype == np.int16


def test_interval_sequence_of_empty_ids(tokenizer: Any) -> None:
    assert intervals.interval_sequence(tokenizer, np.array([], dtype=np.uint16)).size == 0


@pytest.mark.parametrize("bad", [[3, 1, 4], [0, 3], [3, 2], [3, 100000]])
def test_interval_sequence_rejects_special_or_unknown_ids(tokenizer: Any, bad: list[int]) -> None:
    with pytest.raises(ValueError, match="id"):
        intervals.interval_sequence(tokenizer, np.array(bad, dtype=np.int64))


def test_interval_sequence_rejects_two_dimensional_input(tokenizer: Any) -> None:
    with pytest.raises(ValueError, match="1-D"):
        intervals.interval_sequence(tokenizer, np.full((2, 3), 3, dtype=np.uint16))


def test_interval_sequences_handles_each_row(tokenizer: Any) -> None:
    rows = np.stack([melody_tokens(tokenizer, [60, 61, 63]), melody_tokens(tokenizer, [70, 65, 60])])
    result = intervals.interval_sequences(tokenizer, rows)
    assert [seq.tolist() for seq in result] == [[1, 2], [-5, -5]]


def test_interval_sequences_rejects_one_dimensional_input(tokenizer: Any) -> None:
    with pytest.raises(ValueError, match="2-D"):
        intervals.interval_sequences(tokenizer, np.array([3, 4], dtype=np.uint16))


def test_load_tokenizer_reads_saved_json(tmp_path: Path, tokenizer: Any) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_text(tokenizer_json_text(tokenizer), encoding="utf-8")
    loaded = intervals.load_tokenizer(path)
    assert len(loaded) == len(tokenizer)
    ids = melody_tokens(tokenizer, [60, 67, 65])
    assert intervals.interval_sequence(loaded, ids).tolist() == [7, -2]


def test_load_tokenizer_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        intervals.load_tokenizer(tmp_path / "tokenizer.json")


def test_split_unit_ids_follow_row_order(symbolic_data: SymbolicData) -> None:
    processed = symbolic_data.data_dir / "processed"
    assert intervals.split_unit_ids(processed, "train") == symbolic_data.train_unit_ids
    assert intervals.split_unit_ids(processed, "heldout") == tuple(str(9000 + r) for r in range(5))


def test_split_unit_ids_rejects_unknown_split(symbolic_data: SymbolicData) -> None:
    with pytest.raises(ValueError, match="nope"):
        intervals.split_unit_ids(symbolic_data.data_dir / "processed", "nope")


def test_split_unit_ids_rejects_gaps_in_rows(tmp_path: Path) -> None:
    path = tmp_path / "units.csv"
    path.write_text("unit_id,split,row\n1,train,0\n2,train,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row"):
        intervals.split_unit_ids(tmp_path, "train")


def test_load_split_intervals_matches_row_count(symbolic_data: SymbolicData, tokenizer: Any) -> None:
    processed = symbolic_data.data_dir / "processed"
    result = intervals.load_split_intervals(processed, "heldout", tokenizer, n_tokens=96)
    expected = intervals.interval_sequences(tokenizer, symbolic_data.heldout[:, :96])
    assert len(result) == 5
    assert all(np.array_equal(a, b) for a, b in zip(result, expected, strict=True))


def test_load_split_intervals_rejects_too_long_prefix(symbolic_data: SymbolicData, tokenizer: Any) -> None:
    with pytest.raises(ValueError, match="tokenów"):
        intervals.load_split_intervals(
            symbolic_data.data_dir / "processed", "heldout", tokenizer, n_tokens=10_000
        )
