"""Bliskie duplikaty: utwory, których pierwsze E tokenów ma w dużej części te same n-gramy.

Hash treści w dedup łączy tylko identyczne nuty. Ta sama aranżacja pod dwoma artystami
z drobną zmianą albo przesunięciem o jeden token ma inny hash, a prawie te same tokeny.
Dla każdego utworu liczymy zbiór n-gramów jego tokenów. Udział wspólnych n-gramów pary
to liczba wspólnych podzielona przez rozmiar mniejszego zbioru. Para z udziałem co najmniej
progu to bliskie duplikaty. Porównanie nie zależy od przesunięcia, bo n-gram nie ma pozycji.

n-gram dostaje 64-bitowy hash wielomianowy. Kolizja dwóch różnych n-gramów jest możliwa,
ale przy kilku milionach n-gramów jej szansa jest rzędu 1e-6 i może tylko lekko zawyżyć udział.

select_distinct idzie po utworach w zadanej kolejności. Utwór zostaje, gdy nie ma bliskiego
duplikatu wśród utworów już zostawionych. Inaczej odpada i trafia do raportu z najmocniejszym
dopasowaniem. Duplikat utworu, który odpadł, niczego nie blokuje.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HASH_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)
HASH_VERSION = "partb-ngram-v1"


@dataclass(frozen=True)
class NearPair:
    """Para indeksów first < second, liczba wspólnych n-gramów i ich udział."""

    first: int
    second: int
    shared: int
    fraction: float


@dataclass(frozen=True)
class Dropped:
    """Utwór pominięty jako bliski duplikat utworu kept."""

    dropped: int
    kept: int
    fraction: float


@dataclass(frozen=True)
class Selection:
    """Indeksy zostawionych utworów w kolejności przejścia i lista pominiętych."""

    kept: tuple[int, ...]
    dropped: tuple[Dropped, ...]


def ngram_hashes(tokens: np.ndarray, n: int) -> np.ndarray:
    """Posortowane, unikalne hashe uint64 wszystkich n-gramów sekwencji."""
    if n < 1:
        raise ValueError(f"ngram musi być dodatnie, jest {n}")
    array = np.asarray(tokens)
    if array.ndim != 1:
        raise ValueError(f"oczekiwano sekwencji 1D tokenów, jest kształt {array.shape}")
    if array.size < n:
        return np.zeros(0, dtype=np.uint64)
    windows = sliding_window_view(array.astype(np.uint64), n)
    hashes = np.zeros(windows.shape[0], dtype=np.uint64)
    for column in range(n):
        # Mnożenie uint64 przekręca się modulo 2**64. Tak ma być w hashu wielomianowym.
        hashes = hashes * HASH_MULTIPLIER + windows[:, column] + np.uint64(1)
    return np.unique(hashes)


def _pair_counts(sets: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Klucze par first * len(sets) + second i liczby ich wspólnych n-gramów."""
    hashes = np.concatenate([*sets, np.zeros(0, np.uint64)])
    owners = np.repeat(np.arange(len(sets), dtype=np.int64), [s.size for s in sets])
    order = np.argsort(hashes, kind="stable")
    hashes, owners = hashes[order], owners[order]
    starts = np.flatnonzero(np.r_[True, hashes[1:] != hashes[:-1]]) if hashes.size else np.zeros(0, int)
    lengths = np.diff(np.r_[starts, hashes.size])
    keys: list[np.ndarray] = [np.zeros(0, np.int64)]
    for length in np.unique(lengths[lengths > 1]):
        # Właściciele w jednym biegu są rosnący, bo sortowanie jest stabilne.
        block = owners[starts[lengths == length][:, None] + np.arange(length)]
        upper, lower = np.triu_indices(int(length), 1)
        keys.append((block[:, upper] * len(sets) + block[:, lower]).ravel())
    return np.unique(np.concatenate(keys), return_counts=True)


def near_duplicate_pairs(heads: Sequence[np.ndarray], n: int, threshold: float) -> tuple[NearPair, ...]:
    """Pary sekwencji, których udział wspólnych n-gramów jest co najmniej równy progowi."""
    if n < 1:
        raise ValueError(f"ngram musi być dodatnie, jest {n}")
    sets = [ngram_hashes(head, n) for head in heads]
    keys, shared = _pair_counts(sets)
    pairs = []
    for key, count in zip(keys.tolist(), shared.tolist(), strict=True):
        first, second = divmod(key, len(sets))
        smaller = min(sets[first].size, sets[second].size)
        fraction = count / smaller
        if fraction >= threshold:
            pairs.append(NearPair(first, second, count, fraction))
    return tuple(pairs)


def select_distinct(n_items: int, pairs: Sequence[NearPair], need: int) -> Selection:
    """Przejście po indeksach 0..n_items-1 według reguły z opisu modułu, aż do need zostawionych."""
    partners: dict[int, list[tuple[int, float]]] = {}
    for pair in pairs:
        partners.setdefault(pair.first, []).append((pair.second, pair.fraction))
        partners.setdefault(pair.second, []).append((pair.first, pair.fraction))
    kept: list[int] = []
    taken: set[int] = set()
    dropped: list[Dropped] = []
    for index in range(n_items):
        if len(kept) >= need:
            break
        matches = [(fraction, other) for other, fraction in partners.get(index, []) if other in taken]
        if matches:
            fraction, other = max(matches)
            dropped.append(Dropped(index, other, fraction))
            continue
        kept.append(index)
        taken.add(index)
    return Selection(tuple(kept), tuple(dropped))
