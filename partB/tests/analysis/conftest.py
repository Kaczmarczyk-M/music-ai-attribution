"""Fixtures analiz symbolicznych: prawdziwy tokenizer REMI i małe dane processed z prawdziwych nut."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from symusic import Note, Score, Track

from partb.analysis.pieces import select_indices
from partb.data.settings import load_settings
from partb.data.tokenize import build_tokenizer, token_ids, tokenizer_json_text
from partb.fileio import file_sha256
from tests.helpers import write_manifest

TICKS_PER_QUARTER = 480
UNITS_COLUMNS = (
    "unit_id",
    "split",
    "row",
    "group_id",
    "artist",
    "title",
    "source_relpath",
    "source_sha256",
    "n_tokens_full",
)


@pytest.fixture(scope="session")
def tokenizer() -> Any:
    """Tokenizer REMI z configs/data.toml, ten sam co w pipeline danych."""
    return build_tokenizer(load_settings().tokenizer)


def score_from_notes(times: Sequence[int], pitches: Sequence[int], duration: int = 240) -> Score:
    """Score z jedną ścieżką. Czasy w tickach przy 480 tickach na ćwierćnutę."""
    score = Score(TICKS_PER_QUARTER)
    track = Track(name="t", program=0, is_drum=False)
    count = len(times)
    track.notes = Note.from_numpy(
        time=np.asarray(times, dtype=np.int32),
        duration=np.full(count, duration, dtype=np.int32),
        pitch=np.asarray(pitches, dtype=np.int8),
        velocity=np.full(count, 80, dtype=np.int8),
    )
    score.tracks.append(track)
    return score


def melody_tokens(tokenizer: Any, pitches: Sequence[int], step: int = 240) -> np.ndarray:
    """Tokeny REMI jednogłosowej melodii z nutą co step ticków."""
    times = [i * step for i in range(len(pitches))]
    return token_ids(tokenizer, score_from_notes(times, pitches))


def random_unit(tokenizer: Any, rng: np.random.Generator, n_tokens: int) -> np.ndarray:
    """Pierwsze n_tokens tokenów losowej melodii jako uint16."""
    pitches = rng.integers(48, 84, size=n_tokens).tolist()
    ids = melody_tokens(tokenizer, pitches)
    if ids.size < n_tokens:
        raise AssertionError(f"za mało tokenów: {ids.size} < {n_tokens}")
    return ids[:n_tokens].astype(np.uint16)


@dataclass(frozen=True)
class SymbolicData:
    """Dane processed w tmp: train, heldout, units.csv, tokenizer.json i utwory wygenerowane."""

    data_dir: Path
    train: np.ndarray
    heldout: np.ndarray
    generated: np.ndarray
    train_unit_ids: tuple[str, ...]


def _write_units(path: Path, train_ids: Sequence[str], n_heldout: int, n_tokens: int) -> None:
    rows = [("train", row, uid) for row, uid in enumerate(train_ids)]
    rows += [("heldout", row, str(9000 + row)) for row in range(n_heldout)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(UNITS_COLUMNS)
        # Odwrócona kolejność wierszy CSV: kod ma sortować po row, a nie polegać na pliku.
        for split, row, uid in reversed(rows):
            writer.writerow((uid, split, row, f"g{uid}", "a", "t", "p.mid", "0" * 64, n_tokens))


@pytest.fixture
def symbolic_data(tmp_path: Path, tokenizer: Any, monkeypatch: pytest.MonkeyPatch) -> SymbolicData:
    """6 utworów train po 192 tokeny, 5 heldout i 3 wygenerowane po 96 tokenów.

    Utwór wygenerowany 1 to dokładna kopia początku utworu train w wierszu 4.
    """
    rng = np.random.default_rng(11)
    train = np.stack([random_unit(tokenizer, rng, 192) for _ in range(6)])
    heldout = np.stack([random_unit(tokenizer, rng, 192) for _ in range(5)])
    generated = np.stack([random_unit(tokenizer, rng, 96) for _ in range(3)])
    generated[1] = train[4, :96]
    data_dir = tmp_path / "data"
    processed = data_dir / "processed"
    processed.mkdir(parents=True)
    np.save(processed / "train.npy", train)
    np.save(processed / "heldout.npy", heldout)
    (processed / "tokenizer.json").write_text(tokenizer_json_text(tokenizer), encoding="utf-8")
    train_ids = tuple(str(500 + 3 * row) for row in range(len(train)))
    _write_units(processed / "units.csv", train_ids, len(heldout), 192)
    write_manifest(processed, ("train.npy", "heldout.npy", "units.csv", "tokenizer.json"))
    (data_dir / "interim").mkdir()
    np.save(data_dir / "interim" / "generated.npy", generated.astype(np.uint16))
    monkeypatch.setenv("PARTB_DATA_DIR", str(data_dir))
    return SymbolicData(data_dir, train, heldout, generated.astype(np.uint16), train_ids)


def write_pieces_json(path: Path, generated: Path, n_select: int, seed: int = 1) -> tuple[int, ...]:
    """pieces.json zgodny z make pieces: indices to prefiks permutacji z seedem z argumentu seed."""
    n_total = int(np.load(generated, mmap_mode="r").shape[0])
    indices = select_indices(n_total, n_select, seed)
    record = {
        "seed": seed,
        "source": "data/interim/generated.npy",
        "source_sha256": file_sha256(generated),
        "indices": list(indices),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return indices
