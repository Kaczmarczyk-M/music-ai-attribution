"""B3 dla par: najdłuższy wspólny spójny ciąg interwałów każdego utworu z każdym utworem train.

Dla zapytania buduję jeden automat sufiksowy jego ciągu i przepuszczam przez niego każdy ciąg train.
Największa długość dopasowania w przejściu to długość najdłuższego wspólnego podciągu pary.
Maksimum wiersza macierzy jest więc równe max_len z copies.csv. Macierz pozwala policzyć audyt
memoryzacji: jaka część utworów z top-20 metody albo z losowego zbioru jest skopiowanym źródłem.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from partb.analysis.automaton import SuffixAutomaton, build_automaton

logger = logging.getLogger(__name__)

PAIR_DTYPE = np.int16


def _walk_length(automaton: SuffixAutomaton, text: Sequence[int]) -> int:
    """Najdłuższy fragment text obecny w ciągu automatu."""
    transitions, links, lengths = automaton.transitions, automaton.links, automaton.lengths
    state, length, best = 0, 0, 0
    for symbol in text:
        while state and symbol not in transitions[state]:
            state = links[state]
            length = lengths[state]
        if symbol in transitions[state]:
            state = transitions[state][symbol]
            length += 1
        best = max(best, length)
    return best


def _query_row(args: tuple[Sequence[int], Sequence[Sequence[int]]]) -> list[int]:
    query, train = args
    automaton = build_automaton([query])
    return [_walk_length(automaton, text) for text in train]


def pair_lengths(
    train: Sequence[Sequence[int]], queries: Sequence[Sequence[int]], *, workers: int = 1
) -> np.ndarray:
    """Macierz [zapytania, train] długości najdłuższego wspólnego spójnego ciągu, w interwałach."""
    jobs = [(tuple(query), train) for query in queries]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_query_row, jobs))
    else:
        rows = [_query_row(job) for job in jobs]
    matrix = np.asarray(rows, dtype=np.int64).reshape(len(queries), len(train))
    if matrix.size and matrix.max() > np.iinfo(PAIR_DTYPE).max:
        raise ValueError(f"długość {matrix.max()} nie mieści się w {np.dtype(PAIR_DTYPE).name}")
    return matrix.astype(PAIR_DTYPE)
