"""Hash treści nut i łączenie grup artysta/tytuł, które mają wspólną treść.

Hash liczy się z nut wszystkich ścieżek poza perkusją. Każda nuta to start, wysokość i długość
zaokrąglone do [dedup].resolution kroków na ćwierćnutę. Tempo, głośność, program i podział
na ścieżki nie mają wpływu. Nuty są sortowane, więc kolejność ścieżek też nie.
Plik, którego nie da się wczytać, dostaje status load_error z treścią błędu.
Plik z mniej niż [filter].min_notes nutami nie ma hasha i nie łączy grup.

Grupy z różnymi nazwami i wspólnym hashem łączy union-find. Łączenie jest przechodnie.
Przy merge_aliases union-find łączy też grupy o tym samym kluczu aliasu, opis w alias_key.
Grupy są posortowane po najmniejszym kluczu nazwy. group_id to g i numer z pięcioma cyframi.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from symusic import Score

from partb.data.lakh import MidiFile
from partb.data.settings import DataSettings, DedupSettings

logger = logging.getLogger(__name__)

STATUS_OK = "ok"
STATUS_LOAD_ERROR = "load_error"
STATUS_TOO_FEW_NOTES = "too_few_notes"
HASH_VERSION = "partb-content-v1"
NOTE_FIELDS = ("time", "duration", "pitch", "velocity")
ALIAS_SKIPPED_WORDS = frozenset({"the"})
WORD = re.compile(r"\w+")
APOSTROPHES = re.compile("['`\u2019]")
BRACKETED = re.compile(r"\([^)]*\)|\[[^\]]*\]")


@dataclass(frozen=True)
class ContentInfo:
    """Wynik analizy jednego pliku. Klucz to sha256 bajtów pliku."""

    sha256: str
    status: str
    n_notes: int
    end_quarters: float
    content_hash: str | None
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        """Słownik pól do zapisu w pamięci podręcznej JSONL."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContentInfo:
        """Odtwarza wynik ze słownika zapisanego przez to_dict."""
        return cls(**{key: data[key] for key in cls.__dataclass_fields__})


def non_drum_notes(score: Score) -> dict[str, np.ndarray]:
    """Nuty wszystkich ścieżek poza perkusją jako tablice int64."""
    arrays = [track.notes.numpy() for track in score.tracks if not track.is_drum]
    return {
        name: np.concatenate([a[name].astype(np.int64) for a in arrays]) if arrays else np.zeros(0, np.int64)
        for name in NOTE_FIELDS
    }


def _to_grid(ticks: np.ndarray, tpq: int, resolution: int) -> np.ndarray:
    """Zaokrąglenie połówek w górę na siatkę resolution kroków na ćwierćnutę."""
    return (2 * ticks * resolution + tpq) // (2 * tpq)


def content_hash(notes: Mapping[str, np.ndarray], tpq: int, dedup: DedupSettings) -> str:
    """sha256 posortowanych trójek start, wysokość, długość na siatce z ustawień."""
    onset = _to_grid(notes["time"], tpq, dedup.resolution)
    length = _to_grid(notes["duration"], tpq, dedup.resolution)
    if dedup.shift_to_first_onset and onset.size:
        onset = onset - onset.min()
    order = np.lexsort((length, notes["pitch"], onset))
    table = np.stack([onset[order], notes["pitch"][order], length[order]], axis=1).astype("<i8")
    header = f"{HASH_VERSION}|{dedup.resolution}|{int(dedup.shift_to_first_onset)}|".encode()
    return hashlib.sha256(header + table.tobytes()).hexdigest()


def analyze_score(score: Score, sha256: str, settings: DataSettings) -> ContentInfo:
    """Wynik analizy treści wczytanego utworu: status, liczba nut, koniec i hash."""
    tpq = int(score.ticks_per_quarter)
    if tpq <= 0:
        raise ValueError(f"nieobsługiwany podział czasu: {tpq} tyknięć na ćwierćnutę")
    notes = non_drum_notes(score)
    n_notes = int(notes["time"].size)
    end_quarters = float((notes["time"] + notes["duration"]).max()) / tpq if n_notes else 0.0
    if n_notes < settings.filter.min_notes:
        return ContentInfo(sha256, STATUS_TOO_FEW_NOTES, n_notes, end_quarters, None, None)
    return ContentInfo(
        sha256, STATUS_OK, n_notes, end_quarters, content_hash(notes, tpq, settings.dedup), None
    )


def analyze_bytes(data: bytes, sha256: str, settings: DataSettings) -> ContentInfo:
    """Wczytuje plik przez symusic. Błąd wczytania trafia do wyniku, nie ginie."""
    try:
        score = Score.from_midi(data)
        return analyze_score(score, sha256, settings)
    except Exception as err:
        # Błąd jednego pliku zapisujemy w jego wyniku, zamiast przerywać cały przebieg.
        logger.debug("plik %s: %s", sha256, err)
        return ContentInfo(sha256, STATUS_LOAD_ERROR, 0, 0.0, None, f"{type(err).__name__}: {err}")


def analyze_file(path: Path, sha256: str, settings: DataSettings) -> ContentInfo:
    """Analiza treści pliku z dysku, opis w analyze_bytes."""
    return analyze_bytes(Path(path).read_bytes(), sha256, settings)


@dataclass(frozen=True)
class Group:
    """Grupa duplikatów po połączeniu nazw. members to relpath posortowane rosnąco."""

    group_id: str
    index: int
    keys: tuple[str, ...]
    members: tuple[str, ...]


@dataclass(frozen=True)
class Grouping:
    """groups po wszystkich połączeniach. n_after_content to liczba grup po samym łączeniu treści."""

    groups: tuple[Group, ...]
    n_name_groups: int
    n_after_content: int
    merged: tuple[tuple[str, ...], ...]


class _UnionFind:
    """Union-find na kluczach nazw. Stan żyje tylko w czasie jednego wywołania group_files."""

    def __init__(self, keys: Sequence[str]) -> None:
        self._parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[key] != root:
            self._parent[key], key = root, self._parent[key]
        return root

    def union(self, first: str, second: str) -> None:
        a, b = self.find(first), self.find(second)
        if a != b:
            self._parent[max(a, b)] = min(a, b)

    def components(self) -> list[tuple[str, ...]]:
        members: dict[str, list[str]] = {}
        for key in self._parent:
            members.setdefault(self.find(key), []).append(key)
        return sorted(tuple(sorted(group)) for group in members.values())


def _components(keys: Sequence[str], links: Sequence[Sequence[str]]) -> list[tuple[str, ...]]:
    forest = _UnionFind(keys)
    for linked in links:
        for other in linked[1:]:
            forest.union(linked[0], other)
    return forest.components()


def _words(text: str) -> list[str]:
    """Słowa bez interpunkcji. Apostrof nie dzieli słowa, więc don't i dont to to samo."""
    return WORD.findall(APOSTROPHES.sub("", text))


def _title_alias(title_key: str) -> str:
    """Tytuł bez części w nawiasach okrągłych i kwadratowych, bez interpunkcji i spacji."""
    base = "".join(_words(BRACKETED.sub(" ", title_key)))
    return base or "".join(_words(title_key)) or title_key


def alias_key(file: MidiFile) -> str:
    """Klucz aliasu: słowa artysty bez "the" w kolejności alfabetycznej, potem tytuł.

    Ten sam klucz mają "Jackson Michael" i "Michael Jackson" albo "The Beatles" i "Beatles".
    W tytule nie liczą się interpunkcja, spacje ani dopiski w nawiasach, np. "Rock 'n Me" i "Rock'n Me".
    Gdy po odrzuceniu słów nic nie zostaje, ta część klucza się nie zmienia.
    """
    artist_key, title_key = file.group_key.split("/", 1)
    artist_words = sorted(word for word in _words(artist_key) if word not in ALIAS_SKIPPED_WORDS)
    return f"{' '.join(artist_words) or artist_key}/{_title_alias(title_key)}"


def _links(files: Sequence[MidiFile], key_of: Callable[[MidiFile], str | None]) -> list[list[str]]:
    """Klucze nazw plików o tej samej wartości key_of. Wartość None niczego nie łączy."""
    keys_by_value: dict[str, set[str]] = {}
    for file in files:
        value = key_of(file)
        if value is not None:
            keys_by_value.setdefault(value, set()).add(file.group_key)
    return [sorted(keys) for keys in keys_by_value.values() if len(keys) > 1]


def group_files(
    files: Sequence[MidiFile], content: Mapping[str, ContentInfo], *, merge_aliases: bool
) -> Grouping:
    """Łączy grupy artysta/tytuł o wspólnym hashu treści i opcjonalnie aliasy artystów.

    Wymaga wyniku analizy treści dla każdego pliku.
    """
    for file in files:
        if file.sha256 not in content:
            raise KeyError(f"brak analizy treści dla {file.relpath}, sha256 {file.sha256}")
    name_keys = sorted({file.group_key for file in files})
    content_links = _links(files, lambda file: content[file.sha256].content_hash)
    alias_links = _links(files, alias_key) if merge_aliases else []
    n_after_content = len(_components(name_keys, content_links))
    components = _components(name_keys, content_links + alias_links)
    members_by_key: dict[str, list[str]] = {}
    for file in files:
        members_by_key.setdefault(file.group_key, []).append(file.relpath)
    groups = tuple(
        Group(
            group_id=f"g{index:05d}",
            index=index,
            keys=component,
            members=tuple(sorted(relpath for key in component for relpath in members_by_key[key])),
        )
        for index, component in enumerate(components)
    )
    merged = tuple(component for component in components if len(component) > 1)
    return Grouping(
        groups=groups, n_name_groups=len(name_keys), n_after_content=n_after_content, merged=merged
    )
