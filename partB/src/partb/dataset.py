"""Okna treningowe z processed/ i wagi okien do maskowania usuniętych utworów.

Czyta tylko pliki .npy, units.csv, vocab.json i manifest.json. Nie importuje partb.data.
Do każdego utworu doklejany jest BOS na początku. Okno ma T+1 tokenów: T wejść i T celów
przesuniętych o 1. Okna idą co T tokenów, każde należy do jednego utworu. Niepełny ogon
utworu krótszy niż T tokenów jest pomijany.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from partb import paths
from partb.fileio import file_sha256, read_json_object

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
NAME_KEYS = ("name", "file", "filename", "path", "relpath")
SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


@dataclass(frozen=True)
class Vocab:
    vocab_size: int
    pad_id: int
    bos_id: int
    eos_id: int


@dataclass(frozen=True)
class SplitWindows:
    """Okna jednego podziału: windows [n_windows, T+1] int64 i unit_ids [n_windows] int64."""

    split: str
    windows: torch.Tensor
    unit_ids: torch.Tensor
    row_unit_ids: tuple[int, ...]

    @property
    def n_windows(self) -> int:
        """Liczba okien w zbiorze."""
        return int(self.windows.shape[0])


@dataclass(frozen=True)
class ProcessedData:
    """Dane do treningu. manifest_sha256 to hash pliku manifest.json, None dla danych z pamięci."""

    vocab: Vocab
    train: SplitWindows
    val: SplitWindows
    manifest_sha256: str | None


def build_windows(tokens: np.ndarray, bos_id: int, block_size: int) -> np.ndarray:
    """[N, E] tokenów bez BOS na N * K okien długości T + 1, gdzie K = E // T.

    s to utwór z BOS na początku. Okno k utworu to s[kT : kT + T + 1].
    """
    n_units, n_tokens = tokens.shape
    per_unit = n_tokens // block_size
    if per_unit == 0:
        raise ValueError(f"utwór ma {n_tokens} tokenów, mniej niż block_size={block_size}")
    bos = np.full((n_units, 1), bos_id, dtype=np.int64)
    sequences = np.concatenate([bos, tokens.astype(np.int64)], axis=1)
    offsets = np.arange(per_unit)[:, None] * block_size + np.arange(block_size + 1)[None, :]
    return sequences[:, offsets].reshape(n_units * per_unit, block_size + 1)


def _validate_tokens(tokens: np.ndarray, vocab: Vocab, name: str) -> None:
    if tokens.dtype != np.uint16 or tokens.ndim != 2:
        raise ValueError(f"{name}: oczekiwano uint16 o kształcie [N, E], jest {tokens.dtype} {tokens.shape}")
    if tokens.size == 0:
        raise ValueError(f"{name}: brak tokenów")
    if int(tokens.max()) >= vocab.vocab_size:
        raise ValueError(f"{name}: token {int(tokens.max())} poza słownikiem o rozmiarze {vocab.vocab_size}")
    for label, token_id in (("pad_id", vocab.pad_id), ("bos_id", vocab.bos_id)):
        if np.any(tokens == token_id):
            raise ValueError(
                f"{name}: wiersze zawierają {label}={token_id}, a kontrakt wymaga pełnych tokenów bez BOS"
            )


def make_split(
    split: str, tokens: np.ndarray, row_unit_ids: Sequence[int], vocab: Vocab, block_size: int
) -> SplitWindows:
    """Okna podziału z tablicy tokenów i unit_id kolejnych wierszy."""
    _validate_tokens(tokens, vocab, split)
    if len(row_unit_ids) != tokens.shape[0]:
        raise ValueError(f"{split}: {tokens.shape[0]} wierszy tokenów, ale {len(row_unit_ids)} unit_id")
    windows = build_windows(tokens, vocab.bos_id, block_size)
    per_unit = windows.shape[0] // tokens.shape[0]
    unit_ids = np.repeat(np.asarray(row_unit_ids, dtype=np.int64), per_unit)
    return SplitWindows(
        split, torch.from_numpy(windows), torch.from_numpy(unit_ids), tuple(map(int, row_unit_ids))
    )


def load_vocab(path: Path) -> Vocab:
    """Czyta vocab.json i sprawdza cztery wymagane pola."""
    raw = read_json_object(path)
    values = {}
    for key in ("vocab_size", "pad_id", "bos_id", "eos_id"):
        value = raw.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{path}: {key} musi być nieujemną liczbą całkowitą, jest {value!r}")
        values[key] = value
    vocab = Vocab(**values)
    special = (vocab.pad_id, vocab.bos_id, vocab.eos_id)
    if max(special) >= vocab.vocab_size or vocab.pad_id == vocab.bos_id:
        raise ValueError(f"{path}: niespójne tokeny specjalne {special} przy vocab_size={vocab.vocab_size}")
    return vocab


def _names_file(value: Any, filename: str) -> bool:
    return isinstance(value, str) and (value == filename or value.endswith("/" + filename))


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def _find_sha256(node: Any, filename: str) -> Iterator[str]:
    if isinstance(node, list):
        for item in node:
            yield from _find_sha256(item, filename)
        return
    if not isinstance(node, Mapping):
        return
    if any(_names_file(node.get(key), filename) for key in NAME_KEYS) and _is_sha256(node.get("sha256")):
        yield node["sha256"].lower()
    for key, value in node.items():
        if _names_file(key, filename):
            if _is_sha256(value):
                yield value.lower()
            elif isinstance(value, Mapping) and _is_sha256(value.get("sha256")):
                yield value["sha256"].lower()
        yield from _find_sha256(value, filename)


def manifest_file_sha256(manifest: Mapping[str, Any], filename: str) -> str:
    """sha256 pliku z manifestu danych.

    Kontrakt mówi tylko, że manifest ma sha256 każdego pliku, więc obsługiwane są układy
    {"files": {nazwa: sha}}, {"files": {nazwa: {"sha256": sha}}}, {"sha256": {nazwa: sha}}
    i listy rekordów z polem name albo path oraz sha256. Znalezione wartości muszą być zgodne.
    """
    found = sorted(set(_find_sha256(manifest, filename)))
    if not found:
        raise ValueError(f"manifest.json nie zawiera sha256 pliku {filename}")
    if len(found) > 1:
        raise ValueError(f"manifest.json ma sprzeczne sha256 pliku {filename}: {', '.join(found)}")
    return found[0]


def _verify_file(root: Path, filename: str, manifest: Mapping[str, Any]) -> Path:
    path = root / filename
    expected = manifest_file_sha256(manifest, filename)
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(
            f"{path}: sha256 {actual} różni się od manifestu {expected}. Dane zmieniono po prepare."
        )
    return path


def _parse_int(row: Mapping[str, str], key: str, path: Path, line: int) -> int:
    try:
        return int(row[key])
    except (TypeError, ValueError) as err:
        raise ValueError(f"{path}:{line}: {key} nie jest liczbą całkowitą: {row[key]!r}") from err


def read_units(path: Path) -> tuple[tuple[int, str, int], ...]:
    """Wiersze units.csv jako krotki unit_id, split, row. Sprawdza kolumny i unikalność unit_id."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in UNITS_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: brak kolumn {', '.join(missing)}")
        records = tuple(
            (_parse_int(row, "unit_id", path, line), row["split"], _parse_int(row, "row", path, line))
            for line, row in enumerate(reader, start=2)
        )
    unit_ids = [record[0] for record in records]
    if len(set(unit_ids)) != len(unit_ids):
        raise ValueError(f"{path}: unit_id musi być unikalne w całym pliku")
    return records


def split_unit_ids(
    records: Iterable[tuple[int, str, int]], split: str, n_rows: int, path: Path
) -> tuple[int, ...]:
    """unit_id kolejnych wierszy pliku <split>.npy."""
    ordered = sorted((row, unit_id) for unit_id, name, row in records if name == split)
    rows = [row for row, _ in ordered]
    if rows != list(range(n_rows)):
        raise ValueError(f"{path}: wiersze podziału {split} nie pokrywają 0..{n_rows - 1} z {split}.npy")
    return tuple(unit_id for _, unit_id in ordered)


def _load_split(
    root: Path, split: str, manifest: Mapping[str, Any], units: tuple, vocab: Vocab, block_size: int
) -> SplitWindows:
    tokens = np.load(_verify_file(root, f"{split}.npy", manifest), allow_pickle=False)
    _validate_tokens(tokens, vocab, f"{split}.npy")
    row_unit_ids = split_unit_ids(units, split, tokens.shape[0], root / "units.csv")
    return make_split(split, tokens, row_unit_ids, vocab, block_size)


def load_processed(block_size: int, directory: Path | None = None) -> ProcessedData:
    """Wczytuje train i val z processed/ i sprawdza ich sha256 z manifestem."""
    root = paths.processed_dir() if directory is None else Path(directory)
    manifest_path = root / "manifest.json"
    manifest = read_json_object(manifest_path)
    vocab = load_vocab(_verify_file(root, "vocab.json", manifest))
    units = read_units(_verify_file(root, "units.csv", manifest))
    train = _load_split(root, "train", manifest, units, vocab, block_size)
    val = _load_split(root, "val", manifest, units, vocab, block_size)
    return ProcessedData(vocab, train, val, file_sha256(manifest_path))


def _epoch_seed(seed: int, epoch: int) -> int:
    digest = hashlib.sha256(f"partb-batch-order:{seed}:{epoch}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def batch_order(n_windows: int, seed: int, epoch: int) -> torch.Tensor:
    """Permutacja okien w epoce. Zależy tylko od ziarna i numeru epoki, nie od usuniętych utworów."""
    if n_windows <= 0 or seed < 0 or epoch < 0:
        raise ValueError(f"batch_order: n_windows={n_windows}, seed={seed}, epoch={epoch}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_epoch_seed(seed, epoch))
    return torch.randperm(n_windows, generator=generator)


def window_weights(unit_ids: torch.Tensor | Sequence[int], removed: frozenset[int]) -> torch.Tensor:
    """Waga okna: 0 dla usuniętego utworu, 1 dla pozostałych. Usunięte id muszą być w treningu."""
    ids = torch.as_tensor(unit_ids, dtype=torch.long)
    missing = sorted(set(removed) - set(ids.tolist()))
    if missing:
        raise ValueError(f"usunięte unit_id spoza zbioru treningowego: {missing[:10]}")
    if not removed:
        return torch.ones(ids.shape[0], dtype=torch.float32)
    is_removed = torch.isin(ids, torch.tensor(sorted(removed), dtype=torch.long))
    return (~is_removed).to(torch.float32)


def blank_removed_windows(windows: torch.Tensor, weights: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Nowy tensor okien, w którym okna z wagą 0 mają same tokeny pad.

    Przy wadze 0 gradient z okna i tak jest zerem. Bez podmiany treść usuniętego utworu wpływałaby
    jednak na kolejność sumowania gradientu embeddingów na GPU, a przez to na zaokrąglenia.
    """
    if windows.shape[0] != weights.shape[0]:
        raise ValueError(f"liczba okien {windows.shape[0]} różni się od liczby wag {weights.shape[0]}")
    keep = (weights != 0).view(-1, 1).to(windows.device)
    return torch.where(keep, windows, torch.full_like(windows, pad_id))


def synthetic_data(
    *, n_train_units: int, n_val_units: int, n_tokens: int, vocab_size: int, block_size: int, seed: int
) -> ProcessedData:
    """Losowe dane w pamięci, np. do check-determinism. Tokeny specjalne: pad 0, bos 1, eos 2."""
    rng = np.random.default_rng(seed)
    vocab = Vocab(vocab_size=vocab_size, pad_id=0, bos_id=1, eos_id=2)
    train = rng.integers(3, vocab_size, size=(n_train_units, n_tokens), dtype=np.uint16)
    val = rng.integers(3, vocab_size, size=(n_val_units, n_tokens), dtype=np.uint16)
    train_ids = range(n_train_units)
    val_ids = range(n_train_units, n_train_units + n_val_units)
    return ProcessedData(
        vocab,
        make_split("train", train, train_ids, vocab, block_size),
        make_split("val", val, val_ids, vocab, block_size),
        None,
    )
