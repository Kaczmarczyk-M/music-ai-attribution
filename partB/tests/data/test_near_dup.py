"""Testy wykrywania bliskich duplikatów po wspólnych n-gramach tokenów."""

from __future__ import annotations

import numpy as np
import pytest

from partb.data import near_dup

N = 4


def _random_tokens(seed: int, size: int = 200) -> np.ndarray:
    return np.random.default_rng(seed).integers(3, 400, size=size).astype(np.uint16)


def test_ngram_hashes_are_unique_and_order_free() -> None:
    tokens = np.array([5, 6, 7, 8, 5, 6, 7, 8, 5], dtype=np.uint16)
    hashes = near_dup.ngram_hashes(tokens, N)
    assert hashes.dtype == np.uint64
    assert hashes.size == 4
    assert np.array_equal(hashes, np.unique(hashes))


def test_ngram_hashes_of_short_sequence_are_empty() -> None:
    assert near_dup.ngram_hashes(np.arange(3, dtype=np.uint16), N).size == 0


def test_ngram_hashes_differ_for_different_grams() -> None:
    first = near_dup.ngram_hashes(np.array([1, 2, 3, 4], dtype=np.uint16), N)
    second = near_dup.ngram_hashes(np.array([1, 2, 4, 3], dtype=np.uint16), N)
    assert first[0] != second[0]


def test_shifted_copy_shares_almost_every_gram() -> None:
    base = _random_tokens(1)
    shifted = np.concatenate([[9], base[:-1]]).astype(np.uint16)
    pairs = near_dup.near_duplicate_pairs([base, _random_tokens(2), shifted], N, 0.5)
    assert [(p.first, p.second) for p in pairs] == [(0, 2)]
    assert pairs[0].fraction > 0.98


def test_few_changed_tokens_still_count_as_duplicate() -> None:
    base = _random_tokens(3)
    edited = base.copy()
    edited[[20, 90, 150]] = 401
    pairs = near_dup.near_duplicate_pairs([base, edited], N, 0.5)
    assert len(pairs) == 1
    shared = len(np.intersect1d(near_dup.ngram_hashes(base, N), near_dup.ngram_hashes(edited, N)))
    assert pairs[0].shared == shared
    assert pairs[0].fraction == pytest.approx(shared / near_dup.ngram_hashes(edited, N).size)


def test_unrelated_sequences_have_no_pairs() -> None:
    heads = [_random_tokens(seed) for seed in range(6)]
    assert near_dup.near_duplicate_pairs(heads, N, 0.5) == ()


def test_threshold_is_inclusive_and_uses_smaller_set() -> None:
    base = _random_tokens(4, size=100)
    half = np.concatenate([base[:50], _random_tokens(5, size=50)]).astype(np.uint16)
    pairs = near_dup.near_duplicate_pairs([base, half], N, 0.0)
    fraction = pairs[0].fraction
    assert near_dup.near_duplicate_pairs([base, half], N, fraction)
    assert not near_dup.near_duplicate_pairs([base, half], N, min(1.0, fraction + 1e-9))


def test_select_distinct_keeps_first_and_skips_its_duplicates() -> None:
    pairs = (near_dup.NearPair(0, 2, 10, 0.9), near_dup.NearPair(1, 3, 10, 0.8))
    selection = near_dup.select_distinct(5, pairs, need=3)
    assert selection.kept == (0, 1, 4)
    assert [(d.dropped, d.kept) for d in selection.dropped] == [(2, 0), (3, 1)]


def test_select_distinct_ignores_duplicates_of_dropped_items() -> None:
    pairs = (near_dup.NearPair(0, 1, 10, 0.9), near_dup.NearPair(1, 2, 10, 0.9))
    selection = near_dup.select_distinct(3, pairs, need=3)
    assert selection.kept == (0, 2)
    assert [(d.dropped, d.kept) for d in selection.dropped] == [(1, 0)]


def test_select_distinct_stops_at_need() -> None:
    selection = near_dup.select_distinct(10, (), need=4)
    assert selection.kept == (0, 1, 2, 3)
    assert selection.dropped == ()


def test_select_distinct_reports_strongest_kept_match() -> None:
    pairs = (near_dup.NearPair(0, 2, 10, 0.6), near_dup.NearPair(1, 2, 12, 0.9))
    selection = near_dup.select_distinct(3, pairs, need=3)
    assert selection.dropped[0].kept == 1
    assert selection.dropped[0].fraction == 0.9


def test_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="ngram"):
        near_dup.near_duplicate_pairs([_random_tokens(1)], 0, 0.5)
    with pytest.raises(ValueError, match="1D"):
        near_dup.ngram_hashes(np.zeros((2, 5), dtype=np.uint16), N)
