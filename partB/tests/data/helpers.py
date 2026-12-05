"""Pomocnicze funkcje testów danych: zapis TOML, syntetyczne pliki MIDI i archiwa tar.gz."""

from __future__ import annotations

import copy
import io
import json
import re
import tarfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from symusic import Note, Score, Track

from partb.paths import CONFIGS_DIR

REPO_DATA_TOML = CONFIGS_DIR / "data.toml"
BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")
SMALL_SECTIONS: Mapping[str, Mapping[str, Any]] = {
    "filter": {"min_notes": 8},
    "units": {"tokens_per_unit": 32},
    "split": {"seed": 7, "n_train": 3, "n_val": 1, "n_heldout": 1},
}


def repo_settings_dict() -> dict[str, Any]:
    """configs/data.toml jako słownik."""
    return tomllib.loads(REPO_DATA_TOML.read_text(encoding="utf-8"))


def settings_dict(**sections: Mapping[str, Any]) -> dict[str, Any]:
    """Kopia configs/data.toml z nadpisanymi kluczami w podanych sekcjach."""
    data = copy.deepcopy(repo_settings_dict())
    for name, values in sections.items():
        data[name] = {**data.get(name, {}), **values}
    return data


def small_settings_dict(**sections: Mapping[str, Any]) -> dict[str, Any]:
    """Konfiguracja dla małego korpusu testowego: E=32, min_notes=8, podział 3, 1, 1."""
    merged = {name: dict(values) for name, values in SMALL_SECTIONS.items()}
    for name, values in sections.items():
        merged[name] = {**merged.get(name, {}), **values}
    return settings_dict(**merged)


def _toml_key(key: str) -> str:
    return key if BARE_KEY.fullmatch(key) else json.dumps(key)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"nieobsługiwany typ w TOML: {value!r}")


def toml_dumps(data: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> str:
    """Zapis zagnieżdżonych tabel do TOML. Wystarcza dla struktury configs/data.toml."""
    lines: list[str] = []
    if prefix:
        lines.append("[" + ".".join(_toml_key(part) for part in prefix) + "]")
    for key, value in data.items():
        if not isinstance(value, Mapping):
            lines.append(f"{_toml_key(key)} = {_toml_value(value)}")
    for key, value in data.items():
        if isinstance(value, Mapping):
            lines.append(toml_dumps(value, (*prefix, key)))
    return "\n".join(lines) + "\n"


def write_settings(path: Path, data: Mapping[str, Any]) -> Path:
    path.write_text(toml_dumps(data), encoding="utf-8")
    return path


@dataclass(frozen=True)
class TrackSpec:
    """Ścieżka syntetycznego pliku: nuty jako start i długość w ćwierćnutach oraz wysokość."""

    notes: tuple[tuple[float, float, int], ...]
    program: int = 0
    is_drum: bool = False
    velocity: int = 80


def make_score(*tracks: TrackSpec, tpq: int = 480) -> Score:
    score = Score(tpq)
    for spec in tracks:
        track = Track(name="t", program=spec.program, is_drum=spec.is_drum)
        for onset, duration, pitch in spec.notes:
            track.notes.append(Note(round(onset * tpq), max(1, round(duration * tpq)), pitch, spec.velocity))
        score.tracks.append(track)
    return score


def make_midi(*tracks: TrackSpec, tpq: int = 480) -> bytes:
    return make_score(*tracks, tpq=tpq).dumps_midi()


def melody(seed: int, n_notes: int = 40, *, offset_q: float = 0.0, step_q: float = 0.5) -> TrackSpec:
    """Losowa melodia o stałym kroku. To samo ziarno daje te same nuty."""
    rng = np.random.default_rng(seed)
    pitches = 48 + rng.integers(0, 36, size=n_notes)
    notes = tuple((offset_q + i * step_q, step_q, int(p)) for i, p in enumerate(pitches))
    return TrackSpec(notes=notes)


def drums(n_notes: int = 16) -> TrackSpec:
    return TrackSpec(notes=tuple((i * 0.5, 0.25, 36) for i in range(n_notes)), is_drum=True)


def song(seed: int, n_notes: int = 40, *, tpq: int = 480, offset_q: float = 0.0) -> bytes:
    return make_midi(melody(seed, n_notes, offset_q=offset_q), tpq=tpq)


def make_tar_gz(path: Path, files: Mapping[str, bytes], root: str = "clean_midi") -> Path:
    """Archiwum tar.gz z plikami root/<relpath>. Katalogi powstają przy rozpakowaniu."""
    with tarfile.open(path, "w:gz") as tar:
        for relpath, payload in sorted(files.items()):
            info = tarfile.TarInfo(f"{root}/{relpath}" if root else relpath)
            info.size = len(payload)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))
    return path


def add_link(path: Path, name: str, target: str, *, hard: bool = False) -> Path:
    """Dopisuje do nowego archiwum tar.gz jeden link. Służy do testów odrzucania."""
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(name)
        info.type = tarfile.LNKTYPE if hard else tarfile.SYMTYPE
        info.linkname = target
        tar.addfile(info)
    return path


def lakh_corpus() -> dict[str, bytes]:
    """Mały korpus w układzie clean_midi z duplikatami nazw, kopiami treści i błędnymi plikami."""
    return {
        "Artist A/Song One.mid": song(1),
        "Artist A/Song One.1.mid": make_midi(melody(1), drums()),
        "Artist A/Song Two.mid": song(2),
        "Copycat/Song One Cover.mid": song(1, tpq=96),
        "Artist B/Song Three.mid": song(3),
        "Artist B/Song Four.mid": song(4),
        "Artist B/Short.mid": song(5, n_notes=5),
        "Artist B/Broken.mid": b"to nie jest plik MIDI",
        "Artist B/Drums Only.mid": make_midi(drums()),
        "Artist C/Song Five.mid": song(6),
        "Artist C/Song Six.mid": song(7),
        "Artist C/Song Six.2.mid": song(8),
        "Artist D/Song Seven.mid": song(9),
        "Queen/temp2.wav": b"RIFF....WAVE",
        "out.txt": b"log",
    }
