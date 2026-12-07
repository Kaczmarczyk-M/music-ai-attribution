"""Ciąg interwałów melodii z tokenów REMI.

Tokeny dekoduje tokenizer MidiTok zapisany w data/processed/tokenizer.json, ten sam, który je zrobił.
Zapisane sekwencje nie mają BOS, PAD ani EOS, więc ich obecność to błąd danych.

Reguła melodii: nuty wszystkich ścieżek łączę i grupuję po chwili startu w tickach. Z każdej chwili
startu biorę najwyższą wysokość, chwile idą w kolejności rosnącego czasu. To prosty odpowiednik
górnego głosu, bez rozdzielania głosów i bez progów długości. Ciąg interwałów to różnice wysokości
kolejnych nut melodii w półtonach. Melodia z mniej niż dwóch nut daje pusty ciąg.
Tokeny, z których MidiTok nie złoży nuty, np. Pitch bez Velocity i Duration na końcu okna, odpadają.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from partb.data.tokenize import SPECIAL_NAMES, load_miditok

logger = logging.getLogger(__name__)

INTERVAL_DTYPE = np.int16


def load_tokenizer(path: Path) -> Any:
    """Tokenizer REMI z pliku tokenizer.json zapisanego przez pipeline danych."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"{source}: brak pliku tokenizer.json")
    return load_miditok().REMI(params=source)


def melody(times: np.ndarray, pitches: np.ndarray) -> np.ndarray:
    """Najwyższa wysokość w każdej chwili startu, chwile w kolejności rosnącego czasu."""
    times = np.asarray(times, dtype=np.int64)
    pitches = np.asarray(pitches, dtype=np.int64)
    if times.shape != pitches.shape or times.ndim != 1:
        raise ValueError(f"czasy i wysokości muszą mieć tę samą długość 1-D: {times.shape}, {pitches.shape}")
    if times.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort((-pitches, times))
    sorted_times = times[order]
    first_of_onset = np.concatenate(([True], sorted_times[1:] != sorted_times[:-1]))
    return pitches[order][first_of_onset]


def intervals_from_melody(melody_pitches: np.ndarray) -> np.ndarray:
    """Różnice kolejnych wysokości jako int16. Mniej niż dwie nuty daje pusty ciąg."""
    pitches = np.asarray(melody_pitches, dtype=np.int64)
    if pitches.size < 2:
        return np.zeros(0, dtype=INTERVAL_DTYPE)
    return np.diff(pitches).astype(INTERVAL_DTYPE)


def _special_ids(tokenizer: Any) -> frozenset[int]:
    return frozenset(int(tokenizer[name]) for name in SPECIAL_NAMES.values())


def _checked_ids(tokenizer: Any, ids: np.ndarray) -> np.ndarray:
    array = np.asarray(ids)
    if array.ndim != 1:
        raise ValueError(f"oczekiwano 1-D sekwencji id tokenów, jest kształt {array.shape}")
    values = array.astype(np.int64)
    if values.size and (values.min() < 0 or values.max() >= len(tokenizer)):
        raise ValueError(f"id tokenu poza słownikiem 0..{len(tokenizer) - 1}: {values.min()}..{values.max()}")
    special = sorted(_special_ids(tokenizer).intersection(np.unique(values).tolist()))
    if special:
        raise ValueError(f"sekwencja zawiera id tokenów specjalnych {special}, zapis ich nie ma")
    return values


def decode_notes(tokenizer: Any, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Czasy startu w tickach i wysokości wszystkich nut z dekodowania sekwencji REMI."""
    values = _checked_ids(tokenizer, ids)
    if values.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    score = tokenizer.decode(values[None, :])
    tracks = [track.notes.numpy() for track in score.tracks]
    times = [np.asarray(notes["time"], dtype=np.int64) for notes in tracks]
    pitches = [np.asarray(notes["pitch"], dtype=np.int64) for notes in tracks]
    if not times:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(times), np.concatenate(pitches)


def interval_sequence(tokenizer: Any, ids: np.ndarray) -> np.ndarray:
    """Ciąg interwałów melodii jednej sekwencji REMI, reguła w docstringu modułu."""
    return intervals_from_melody(melody(*decode_notes(tokenizer, ids)))


def interval_sequences(tokenizer: Any, rows: np.ndarray) -> tuple[np.ndarray, ...]:
    """Ciąg interwałów każdego wiersza tablicy [N, L] z id tokenów."""
    array = np.asarray(rows)
    if array.ndim != 2:
        raise ValueError(f"oczekiwano tablicy 2-D [N, L] z id tokenów, jest kształt {array.shape}")
    result = tuple(interval_sequence(tokenizer, row) for row in array)
    short = sum(1 for seq in result if seq.size == 0)
    if short:
        logger.warning("%d z %d sekwencji ma mniej niż dwie nuty melodii", short, len(result))
    return result


def split_unit_ids(processed_dir: Path, split: str) -> tuple[str, ...]:
    """unit_id utworów części split z units.csv w kolejności wierszy pliku <split>.npy."""
    path = Path(processed_dir) / "units.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        pairs = sorted(
            (int(rec["row"]), rec["unit_id"]) for rec in csv.DictReader(handle) if rec["split"] == split
        )
    if not pairs:
        raise ValueError(f"{path}: brak utworów części {split!r}")
    rows = [row for row, _ in pairs]
    if rows != list(range(len(rows))):
        raise ValueError(f"{path}: kolumna row części {split!r} nie jest ciągiem 0..{len(rows) - 1}")
    return tuple(unit_id for _, unit_id in pairs)


def load_split_intervals(
    processed_dir: Path, split: str, tokenizer: Any, n_tokens: int | None = None
) -> tuple[np.ndarray, ...]:
    """Ciągi interwałów utworów części split z pierwszych n_tokens tokenów każdego utworu.

    None oznacza cały utwór. Liczba wierszy pliku .npy musi się zgadzać z units.csv.
    """
    tokens = np.load(Path(processed_dir) / f"{split}.npy", mmap_mode="r")
    expected_rows = len(split_unit_ids(processed_dir, split))
    if tokens.ndim != 2 or tokens.shape[0] != expected_rows:
        raise ValueError(f"{split}.npy: kształt {tokens.shape}, units.csv ma {expected_rows} wierszy")
    width = tokens.shape[1] if n_tokens is None else n_tokens
    if not 0 < width <= tokens.shape[1]:
        raise ValueError(f"{split}.npy ma {tokens.shape[1]} tokenów na utwór, żądano {width}")
    return interval_sequences(tokenizer, np.asarray(tokens[:, :width]))


def as_int_lists(sequences: Sequence[np.ndarray]) -> tuple[tuple[int, ...], ...]:
    """Ciągi interwałów jako krotki liczb Pythona, wygodne do słowników i automatu."""
    return tuple(tuple(seq.tolist()) for seq in sequences)
