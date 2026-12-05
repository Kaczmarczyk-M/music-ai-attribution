"""Podział grup na train, val i heldout oraz zapis plików processed według kontraktu.

Reguła podziału: grupy z reprezentantem o co najmniej E tokenach sortujemy po numerze grupy.
Kolejność wyznacza permutacja z numpy.random.default_rng z ziarnem [split].seed. Pierwsze n_train grup
trafia do train, następne n_val do val, następne n_heldout do heldout. Reszta zostaje poza zbiorem.
Przebieg prepare idzie po tej samej permutacji, ale pomija bliskie duplikaty utworów już wybranych,
opis w partb.data.near_dup. Bez bliskich duplikatów wynik jest ten sam co z assign_splits.
unit_id to numer grupy, więc jest unikalny w całym zbiorze. row to numer wiersza w <split>.npy.

Zapis: najpierw walidacja, potem usunięcie starego manifest.json, potem pliki atomowo,
na końcu nowy manifest. Bez manifestu core danych nie wczyta, więc przerwany zapis
nie zostawi zbioru, który wygląda na gotowy.
"""

from __future__ import annotations

import csv
import io
import itertools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from partb.data.fsio import (
    READ_ONLY,
    file_sha256,
    fsync_directory,
    read_json,
    save_npy_atomic,
    write_json_atomic,
    write_text_atomic,
)
from partb.data.settings import SplitSettings

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "heldout")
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
CONTRACT_FILES = ("train.npy", "val.npy", "heldout.npy", "units.csv", "vocab.json", "tokenizer.json")
MANIFEST_NAME = "manifest.json"
FORMAT = "partb-processed-v1"
RESERVED_KEYS = ("format", "files", "units", "vocab")
VOCAB_KEYS = ("vocab_size", "pad_id", "bos_id", "eos_id")
SPECIAL_KEYS = ("pad_id", "bos_id", "eos_id")


@dataclass(frozen=True)
class Candidate:
    """Grupa z reprezentantem o co najmniej E tokenach."""

    group_id: str
    index: int
    artist: str
    title: str
    relpath: str
    sha256: str
    n_tokens_full: int


@dataclass(frozen=True)
class Unit:
    """Wiersz units.csv. Pola mają nazwy i kolejność kolumn z kontraktu."""

    unit_id: int
    split: str
    row: int
    group_id: str
    artist: str
    title: str
    source_relpath: str
    source_sha256: str
    n_tokens_full: int


@dataclass(frozen=True, eq=False)
class ProcessedOutput:
    """Wszystko, co trafia do processed/ poza manifestem."""

    units: tuple[Unit, ...]
    tokens: Mapping[str, np.ndarray]
    vocab: Mapping[str, int]
    tokenizer_json: str
    extra_files: Mapping[str, str] = field(default_factory=dict)


def _unit(candidate: Candidate, split: str, row: int) -> Unit:
    return Unit(
        unit_id=candidate.index,
        split=split,
        row=row,
        group_id=candidate.group_id,
        artist=candidate.artist,
        title=candidate.title,
        source_relpath=candidate.relpath,
        source_sha256=candidate.sha256,
        n_tokens_full=candidate.n_tokens_full,
    )


def split_size(settings: SplitSettings) -> int:
    """Liczba utworów we wszystkich podziałach razem."""
    return settings.n_train + settings.n_val + settings.n_heldout


def shuffled_candidates(candidates: Sequence[Candidate], settings: SplitSettings) -> tuple[Candidate, ...]:
    """Kandydaci po numerze grupy, przestawieni permutacją default_rng(split.seed)."""
    ordered = sorted(candidates, key=lambda candidate: candidate.index)
    if len({c.group_id for c in ordered}) != len(ordered) or len({c.index for c in ordered}) != len(ordered):
        raise ValueError("powtórzone grupy wśród kandydatów do podziału")
    permutation = np.random.default_rng(settings.seed).permutation(len(ordered))
    return tuple(ordered[int(position)] for position in permutation)


def _too_few(count: int, settings: SplitSettings) -> ValueError:
    return ValueError(
        f"za mało grup z reprezentantem: {count}, a podział potrzebuje {split_size(settings)}. "
        "Zmniejsz liczności w [split] albo units.tokens_per_unit"
    )


def assign_rows(chosen: Sequence[Candidate], settings: SplitSettings) -> tuple[Unit, ...]:
    """Kolejno n_train utworów do train, n_val do val i n_heldout do heldout."""
    if len(chosen) < split_size(settings):
        raise _too_few(len(chosen), settings)
    if len(chosen) > split_size(settings):
        raise ValueError(f"podział przyjmuje dokładnie {split_size(settings)} utworów, jest {len(chosen)}")
    sizes = (settings.n_train, settings.n_val, settings.n_heldout)
    bounds = list(itertools.accumulate(sizes, initial=0))
    return tuple(
        _unit(candidate, name, row)
        for name, start, stop in zip(SPLITS, bounds[:-1], bounds[1:], strict=True)
        for row, candidate in enumerate(chosen[start:stop])
    )


def assign_splits(candidates: Sequence[Candidate], settings: SplitSettings) -> tuple[Unit, ...]:
    """Utwory train, val i heldout według reguły z opisu modułu, bez reguły bliskich duplikatów."""
    shuffled = shuffled_candidates(candidates, settings)
    if len(shuffled) < split_size(settings):
        raise _too_few(len(shuffled), settings)
    return assign_rows(shuffled[: split_size(settings)], settings)


def ordered_units(units: Sequence[Unit]) -> tuple[Unit, ...]:
    """Utwory w kolejności podziałów train, val, heldout, a w podziale po row."""
    return tuple(sorted(units, key=lambda unit: (SPLITS.index(unit.split), unit.row)))


def units_csv_text(units: Sequence[Unit]) -> str:
    """Treść units.csv z kolumnami z kontraktu, wiersze w kolejności ordered_units."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(UNITS_COLUMNS)
    writer.writerows([getattr(unit, column) for column in UNITS_COLUMNS] for unit in ordered_units(units))
    return buffer.getvalue()


def _check_units(units: Sequence[Unit]) -> None:
    unknown = sorted({unit.split for unit in units} - set(SPLITS))
    if unknown:
        raise ValueError(f"nieznane podziały: {', '.join(unknown)}")
    ids = [unit.unit_id for unit in units]
    if len(set(ids)) != len(ids):
        raise ValueError("unit_id musi być unikalne w całym zbiorze")
    for name in SPLITS:
        rows = sorted(unit.row for unit in units if unit.split == name)
        if rows != list(range(len(rows))):
            raise ValueError(f"{name}: numery wierszy nie tworzą ciągu 0..n-1")


def _check_vocab(vocab: Mapping[str, int]) -> None:
    for key in VOCAB_KEYS:
        value = vocab.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"vocab.{key} musi być nieujemną liczbą całkowitą, jest {value!r}")


def _check_array(name: str, array: np.ndarray, n_rows: int, vocab: Mapping[str, int]) -> None:
    if array.dtype != np.uint16 or array.ndim != 2:
        raise ValueError(f"{name}: oczekiwano uint16 o kształcie [N, E], jest {array.dtype} {array.shape}")
    if array.shape[0] != n_rows:
        raise ValueError(f"{name}: {array.shape[0]} wierszy tokenów, a utworów w podziale {n_rows}")
    if array.size and int(array.max()) >= vocab["vocab_size"]:
        raise ValueError(
            f"{name}: token {int(array.max())} poza słownikiem o rozmiarze {vocab['vocab_size']}"
        )
    if np.isin(array, [vocab[key] for key in SPECIAL_KEYS]).any():
        raise ValueError(f"{name}: w danych są tokeny specjalne PAD, BOS albo EOS")


def _check_output(output: ProcessedOutput) -> int:
    """Waliduje całość przed zapisem i zwraca E."""
    _check_units(output.units)
    _check_vocab(output.vocab)
    widths = set()
    for name in SPLITS:
        if name not in output.tokens:
            raise ValueError(f"brak tokenów podziału {name}")
        array = output.tokens[name]
        _check_array(name, array, sum(unit.split == name for unit in output.units), output.vocab)
        widths.add(int(array.shape[1]))
    if len(widths) != 1:
        raise ValueError(f"tablice podziałów mają różną szerokość: {sorted(widths)}")
    taken = {*CONTRACT_FILES, MANIFEST_NAME}
    for name in output.extra_files:
        if name in taken or Path(name).name != name:
            raise ValueError(f"niedozwolona nazwa dodatkowego pliku: {name}")
    return widths.pop()


def _file_entry(path: Path) -> dict[str, Any]:
    return {"sha256": file_sha256(path), "size_bytes": path.stat().st_size}


def _write_files(target: Path, output: ProcessedOutput) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for name in SPLITS:
        path = target / f"{name}.npy"
        save_npy_atomic(path, output.tokens[name], mode=READ_ONLY)
        files[path.name] = {**_file_entry(path), "shape": list(output.tokens[name].shape), "dtype": "uint16"}
    write_json_atomic(target / "vocab.json", dict(output.vocab), mode=READ_ONLY)
    files["vocab.json"] = _file_entry(target / "vocab.json")
    texts = {"units.csv": units_csv_text(output.units), "tokenizer.json": output.tokenizer_json}
    for name, text in {**texts, **output.extra_files}.items():
        write_text_atomic(target / name, text, mode=READ_ONLY)
        files[name] = _file_entry(target / name)
    return files


def write_processed(directory: Path, output: ProcessedOutput, metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Zapisuje pliki processed i manifest. Zwraca manifest w postaci odczytanej z dysku."""
    reserved = sorted(set(metadata) & set(RESERVED_KEYS))
    if reserved:
        raise ValueError(f"metadane manifestu nie mogą zawierać kluczy: {', '.join(reserved)}")
    width = _check_output(output)
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = target / MANIFEST_NAME
    if manifest_path.exists():
        logger.info("usuwam stary %s przed zapisem nowych danych", manifest_path)
        manifest_path.unlink()
        fsync_directory(target)
    files = _write_files(target, output)
    counts = {name: sum(unit.split == name for unit in output.units) for name in SPLITS}
    manifest = {
        **metadata,
        "format": FORMAT,
        "files": files,
        "units": {**counts, "tokens_per_unit": width},
        "vocab": dict(output.vocab),
    }
    write_json_atomic(manifest_path, manifest, mode=READ_ONLY)
    logger.info("zapisano %s: %s, E=%d", target, counts, width)
    return read_json(manifest_path)
