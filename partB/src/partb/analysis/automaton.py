"""Automat sufiksowy ciągów interwałów i najdłuższe dopasowanie zapytania, wspólne dla B3.

Jeden automat powstaje nad połączonymi ciągami, każdy zakończony własnym separatorem. Separatora nie
ma w żadnym zapytaniu, więc dopasowanie nie przechodzi przez granicę ciągów. Przejście zapytania
przez automat daje w każdej pozycji najdłuższy sufiks, który występuje w którymś ciągu.
Pierwsze wystąpienie stanu wskazuje najniższy wiersz z tym podciągiem.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

SEPARATOR_BASE = 1 << 20


@dataclass(frozen=True)
class Match:
    """Najdłuższe dopasowanie: długość w interwałach i wiersz train. Brak dopasowania: 0 i wiersz -1."""

    length: int
    row: int


@dataclass(frozen=True)
class SuffixAutomaton:
    """Automat sufiksowy połączonych ciągów train. starts to początek każdego ciągu w tekście."""

    transitions: tuple[dict[int, int], ...]
    links: tuple[int, ...]
    lengths: tuple[int, ...]
    first_end: tuple[int, ...]
    starts: tuple[int, ...]

    def row_of(self, position: int) -> int:
        """Wiersz train, do którego należy pozycja połączonego tekstu."""
        return bisect.bisect_right(self.starts, position) - 1


class _Builder:
    """Budowa automatu online, wariant klasyczny z klonowaniem stanów."""

    def __init__(self) -> None:
        self.transitions: list[dict[int, int]] = [{}]
        self.links: list[int] = [-1]
        self.lengths: list[int] = [0]
        self.first_end: list[int] = [-1]
        self.last = 0

    def _new_state(self, length: int, link: int, transitions: dict[int, int], first_end: int) -> int:
        self.transitions.append(transitions)
        self.links.append(link)
        self.lengths.append(length)
        self.first_end.append(first_end)
        return len(self.lengths) - 1

    def _clone(self, p: int, q: int, symbol: int) -> int:
        clone = self._new_state(
            self.lengths[p] + 1, self.links[q], dict(self.transitions[q]), self.first_end[q]
        )
        while p != -1 and self.transitions[p].get(symbol) == q:
            self.transitions[p][symbol] = clone
            p = self.links[p]
        self.links[q] = clone
        return clone

    def extend(self, symbol: int, position: int) -> None:
        """Dopisuje symbol na pozycji position połączonego tekstu."""
        cur = self._new_state(self.lengths[self.last] + 1, 0, {}, position)
        p = self.last
        while p != -1 and symbol not in self.transitions[p]:
            self.transitions[p][symbol] = cur
            p = self.links[p]
        if p != -1:
            q = self.transitions[p][symbol]
            self.links[cur] = q if self.lengths[p] + 1 == self.lengths[q] else self._clone(p, q, symbol)
        self.last = cur


def build_automaton(sequences: Sequence[Sequence[int]]) -> SuffixAutomaton:
    """Automat sufiksowy ciągów interwałów train. Wartości muszą mieć moduł poniżej SEPARATOR_BASE."""
    builder = _Builder()
    starts: list[int] = []
    position = 0
    for row, sequence in enumerate(sequences):
        values = [int(value) for value in sequence]
        if any(abs(value) >= SEPARATOR_BASE for value in values):
            raise ValueError(f"wiersz {row}: interwał o module {SEPARATOR_BASE} lub większym")
        starts.append(position)
        for symbol in (*values, SEPARATOR_BASE + row):
            builder.extend(symbol, position)
            position += 1
    return SuffixAutomaton(
        tuple(builder.transitions),
        tuple(builder.links),
        tuple(builder.lengths),
        tuple(builder.first_end),
        tuple(starts),
    )


def longest_match(automaton: SuffixAutomaton, query: Sequence[int]) -> Match:
    """Najdłuższy wspólny spójny podciąg query z jednym ciągiem train i najniższy wiersz z nim."""
    transitions, links, lengths = automaton.transitions, automaton.links, automaton.lengths
    state, length, best = 0, 0, Match(0, -1)
    for symbol in query:
        while state and symbol not in transitions[state]:
            state = links[state]
            length = lengths[state]
        if symbol in transitions[state]:
            state = transitions[state][symbol]
            length += 1
        if length and length >= best.length:
            row = automaton.row_of(automaton.first_end[state])
            if length > best.length or row < best.row:
                best = Match(length, row)
    return best
