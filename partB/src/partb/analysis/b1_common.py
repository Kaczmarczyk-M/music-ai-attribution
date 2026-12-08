"""Wspólne części metod B1: dane sprawdzone z manifestem, top-k, kontrola sensu i huby.

Każda metoda czyta pliki processed przez verified_files albo verified_unit_ids. Oba porównują sha256
pliku z manifest.json danych, więc wynik nie powstanie po cichu na innych danych.
Ranking top-k idzie po wartościach malejąco, remis wygrywa niższy wiersz train.npy.
Kontrola sensu bierze początki utworów train z wierszy crop_rows i liczy, na którym miejscu rankingu
jest utwór, z którego pochodzi zapytanie.
Huby to utwory train obecne w wielu listach top-k jednej metody.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from partb.dataset import manifest_file_sha256, read_units, split_unit_ids
from partb.fileio import file_sha256, read_json_object


def verified_files(processed: Path, names: Sequence[str]) -> dict[str, str]:
    """sha256 plików processed. Każdy musi się zgadzać z manifest.json danych."""
    root = Path(processed)
    manifest = read_json_object(root / "manifest.json")
    hashes = {}
    for name in names:
        expected = manifest_file_sha256(manifest, name)
        actual = file_sha256(root / name)
        if actual != expected:
            raise ValueError(f"{root / name}: sha256 {actual} różni się od manifestu danych {expected}")
        hashes[name] = actual
    return hashes


def verified_unit_ids(processed: Path, split: str) -> tuple[str, ...]:
    """unit_id kolejnych wierszy <split>.npy jako tekst. units.csv i <split>.npy sprawdzone z manifestem."""
    root = Path(processed)
    tokens = f"{split}.npy"
    verified_files(root, ("units.csv", tokens))
    n_rows = int(np.load(root / tokens, mmap_mode="r", allow_pickle=False).shape[0])
    ids = split_unit_ids(read_units(root / "units.csv"), split, n_rows, root / "units.csv")
    return tuple(str(unit) for unit in ids)


def train_unit_ids(processed: Path) -> tuple[str, ...]:
    """unit_id kolejnych wierszy train.npy jako tekst."""
    return verified_unit_ids(processed, "train")


def crop_rows(n_units: int, count: int) -> tuple[int, ...]:
    """Wiersze train do kontroli sensu: count wierszy równo rozłożonych od 0 do n_units-1."""
    count = min(count, n_units)
    if count <= 0:
        return ()
    return tuple(int(row) for row in np.linspace(0, n_units - 1, count).astype(np.int64))


def top_order(row: np.ndarray, k: int) -> np.ndarray:
    """Numery k najwyższych wyników malejąco. Remis rozstrzyga niższy numer."""
    values = np.asarray(row, dtype=np.float64)
    if not 0 < k <= values.shape[0]:
        raise ValueError(f"k={k} musi spełniać 0 < k <= {values.shape[0]}")
    if not np.all(np.isfinite(values)):
        raise ValueError("wyniki zawierają NaN albo nieskończoność")
    return np.lexsort((np.arange(values.shape[0]), -values))[:k]


def top_record(
    method: str,
    scores: np.ndarray,
    pieces: Sequence[int],
    unit_ids: Sequence[str],
    pieces_sha256: str,
    *,
    k: int,
) -> dict[str, Any]:
    """Treść top20.json: dla każdego utworu k unit_id od najlepszego i ich wyniki."""
    entries = []
    for piece, row in zip(pieces, scores, strict=True):
        best = top_order(row, k)
        entries.append(
            {
                "piece": int(piece),
                "unit_ids": [unit_ids[int(j)] for j in best],
                "scores": [float(row[j]) for j in best],
            }
        )
    return {"method": method, "pieces_sha256": pieces_sha256, "pieces": entries}


def self_rank_summary(sims: np.ndarray, own_cols: Sequence[int]) -> dict[str, Any]:
    """Miejsce własnego utworu w rankingu każdego zapytania. Remis liczę na korzyść własnego."""
    values = np.asarray(sims, dtype=np.float64)
    cols = np.asarray(own_cols, dtype=np.int64)
    own = values[np.arange(len(cols)), cols]
    ranks = (values > own[:, None]).sum(axis=1) + 1
    return {
        "crop_rows": [int(c) for c in cols],
        "self_ranks": [int(r) for r in ranks],
        "self_top1": int((ranks == 1).sum()),
        "self_rank_median": float(np.median(ranks)),
    }


def hub_summary(top: Mapping[str, Any], *, n_top: int = 10) -> dict[str, Any]:
    """Ile różnych utworów train zajmuje miejsca w listach top-k i które wracają najczęściej."""
    lists = [tuple(str(unit) for unit in item["unit_ids"]) for item in top["pieces"]]
    counts = Counter(unit for units in lists for unit in set(units))
    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], int(pair[0])))
    return {
        "n_lists": len(lists),
        "n_slots": sum(len(units) for units in lists),
        "distinct_units": len(counts),
        "top_units": [{"unit_id": unit, "lists": count} for unit, count in ranked[:n_top]],
        "units_in_half_or_more_lists": sum(1 for count in counts.values() if 2 * count >= len(lists)),
    }
