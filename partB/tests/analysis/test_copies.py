"""Testy B3: najdłuższy wspólny ciąg interwałów z utworami treningowymi."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from partb.analysis import automaton, copies, copy_pairs
from partb.analysis.intervals import interval_sequences
from partb.fileio import file_sha256
from tests.analysis.conftest import SymbolicData


def brute_force(train: Sequence[Sequence[int]], query: Sequence[int]) -> copies.Match:
    """Programowanie dynamiczne O(n*m) dla każdego utworu. Remis wygrywa niższy wiersz."""
    best = copies.Match(0, -1)
    for row, text in enumerate(train):
        longest = 0
        previous = [0] * (len(query) + 1)
        for symbol in text:
            current = [0] * (len(query) + 1)
            for j, other in enumerate(query, start=1):
                if symbol == other:
                    current[j] = previous[j - 1] + 1
                    longest = max(longest, current[j])
            previous = current
        if longest > best.length:
            best = copies.Match(longest, row)
    return best


def test_known_example() -> None:
    automaton = copies.build_automaton([(1, 2, 3, 4), (5, 2, 3, 4, 6), (2, 3)])
    assert copies.longest_match(automaton, (9, 2, 3, 4, 6, 1)) == copies.Match(4, 1)


def test_tie_goes_to_lower_row() -> None:
    automaton = copies.build_automaton([(7, 7), (1, 2, 3), (4, 1, 2, 3)])
    assert copies.longest_match(automaton, (1, 2, 3)) == copies.Match(3, 1)
    assert copies.longest_match(automaton, (0, 4, 4, 0, 1, 2, 3, 0, 7, 7, 7)) == copies.Match(3, 1)


def test_no_match_and_empty_inputs() -> None:
    automaton = copies.build_automaton([(1, 2), ()])
    assert copies.longest_match(automaton, (3, 4)) == copies.Match(0, -1)
    assert copies.longest_match(automaton, ()) == copies.Match(0, -1)
    assert copies.longest_match(copies.build_automaton([]), (1,)) == copies.Match(0, -1)


def test_match_does_not_cross_unit_boundaries() -> None:
    automaton = copies.build_automaton([(1, 2), (3, 4)])
    assert copies.longest_match(automaton, (1, 2, 3, 4)) == copies.Match(2, 0)


@pytest.mark.parametrize("seed", range(40))
def test_matches_brute_force_on_random_inputs(seed: int) -> None:
    rng = np.random.default_rng(seed)
    alphabet = int(rng.integers(1, 5))
    train = [
        tuple(rng.integers(-alphabet, alphabet + 1, size=int(rng.integers(0, 25))).tolist())
        for _ in range(int(rng.integers(1, 7)))
    ]
    automaton = copies.build_automaton(train)
    for _ in range(5):
        query = tuple(rng.integers(-alphabet, alphabet + 1, size=int(rng.integers(0, 20))).tolist())
        assert copies.longest_match(automaton, query) == brute_force(train, query)


def test_build_rejects_values_outside_interval_range() -> None:
    with pytest.raises(ValueError, match="interwał"):
        copies.build_automaton([(1, automaton.SEPARATOR_BASE)])


def test_threshold_is_percentile() -> None:
    stats = np.arange(1, 101)
    assert copies.null_threshold(stats, 95.0) == pytest.approx(np.percentile(stats, 95.0))


@pytest.mark.parametrize("stats", [[], [1, 2]])
def test_threshold_needs_data_and_valid_percentile(stats: list[int]) -> None:
    with pytest.raises(ValueError):
        copies.null_threshold(np.array(stats), 95.0 if not stats else 120.0)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_main_writes_copies_and_summary(symbolic_data: SymbolicData, tokenizer: Any, tmp_path: Path) -> None:
    out_dir = tmp_path / "b3"
    assert copies.main(["--out-dir", str(out_dir)]) == 0
    rows = _read_csv(out_dir / "copies.csv")
    assert list(rows[0]) == ["piece", "max_len", "unit_id", "flagged"]
    assert [row["piece"] for row in rows] == ["0", "1", "2"]
    copied = interval_sequences(tokenizer, symbolic_data.generated[1:2])[0]
    assert rows[1]["unit_id"] == symbolic_data.train_unit_ids[4]
    assert int(rows[1]["max_len"]) == copied.size
    assert rows[1]["flagged"] == "true"
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    heldout = _read_csv(out_dir / "heldout.csv")
    null = np.array([int(row["max_len"]) for row in heldout])
    assert len(heldout) == 5
    assert summary["threshold"] == pytest.approx(np.percentile(null, 95.0))
    assert summary["counts"]["pieces"] == 3
    assert summary["counts"]["flagged"] == sum(row["flagged"] == "true" for row in rows)
    assert summary["settings"]["heldout_tokens"] == 96
    assert summary["settings"]["percentile"] == 95.0
    assert summary["settings"]["pieces"] == "data/interim/generated.npy"


def test_main_reports_missing_pieces(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    missing = tmp_path / "none.npy"
    with pytest.raises(FileNotFoundError, match="brak pliku"):
        copies.main(["--pieces", str(missing), "--out-dir", str(tmp_path / "b3")])


def test_display_path_is_relative_inside_data_dir(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    inside = symbolic_data.data_dir / "interim" / "generated.npy"
    assert copies.display_path(inside) == "data/interim/generated.npy"
    assert copies.display_path(tmp_path / "x.npy") == str(tmp_path / "x.npy")


def test_display_path_keeps_symlink_inside_data_dir(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.npy"
    target.write_bytes(b"x")
    link = symbolic_data.data_dir / "interim" / "linked.npy"
    link.symlink_to(target)
    assert copies.display_path(link) == "data/interim/linked.npy"


def _pair_brute(train: Sequence[Sequence[int]], query: Sequence[int]) -> list[int]:
    return [brute_force([text], query).length for text in train]


def test_pair_lengths_match_brute_force() -> None:
    rng = np.random.default_rng(4)
    train = [rng.integers(-3, 4, size=int(rng.integers(0, 40))).tolist() for _ in range(7)]
    queries = [rng.integers(-3, 4, size=int(rng.integers(0, 30))).tolist() for _ in range(5)]
    queries.append(train[2][3:20])
    matrix = copy_pairs.pair_lengths(train, queries)
    assert matrix.shape == (6, 7)
    assert matrix.tolist() == [_pair_brute(train, query) for query in queries]
    assert np.array_equal(copy_pairs.pair_lengths(train, queries, workers=2), matrix)


def test_pair_lengths_max_equals_longest_match() -> None:
    rng = np.random.default_rng(5)
    train = [rng.integers(-2, 3, size=30).tolist() for _ in range(5)]
    queries = [rng.integers(-2, 3, size=25).tolist() for _ in range(4)]
    automaton = copies.build_automaton(train)
    matrix = copy_pairs.pair_lengths(train, queries)
    for query, row in zip(queries, matrix, strict=True):
        match = copies.longest_match(automaton, query)
        assert row.max() == match.length
        assert int(np.argmax(row)) == match.row


def test_main_writes_pair_matrix(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    out_dir = tmp_path / "b3"
    assert copies.main(["--out-dir", str(out_dir)]) == 0
    matrix = np.load(out_dir / "pair_max_len.npy")
    rows = _read_csv(out_dir / "copies.csv")
    assert matrix.shape == (3, 6)
    assert matrix.max(axis=1).tolist() == [int(row["max_len"]) for row in rows]
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["pairs"]["file"] == "pair_max_len.npy"
    assert summary["pairs"]["copied_pairs"] == int((matrix > summary["threshold"]).sum())
    processed = symbolic_data.data_dir / "processed"
    assert summary["settings"]["data_sha256"]["heldout.npy"] == file_sha256(processed / "heldout.npy")


def test_main_rejects_data_changed_after_manifest(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    np.save(symbolic_data.data_dir / "processed" / "heldout.npy", symbolic_data.heldout[::-1])
    with pytest.raises(ValueError, match="manifestu danych"):
        copies.main(["--out-dir", str(tmp_path / "b3")])
    assert not (tmp_path / "b3" / "copies.csv").exists()
