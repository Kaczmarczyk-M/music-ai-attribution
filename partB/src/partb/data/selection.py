"""Wybór utworów do podziału z pominięciem bliskich duplikatów i ich tokeny.

Kandydaci idą w kolejności permutacji z split.shuffled_candidates. Tokenizujemy pierwsze E tokenów
tylko tylu kandydatów, ilu potrzeba. Gdy reguła z near_dup pominie część z nich, przebieg dobiera
kolejnych z permutacji, aż zbierze n_train + n_val + n_heldout utworów albo skończą się kandydaci.
Decyzja o utworze zależy tylko od utworów przed nim, więc dobieranie nie zmienia wcześniejszych decyzji.
"""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from partb.data.jobs import KIND_HEAD, HeadResult, Job, progress, run_jobs
from partb.data.near_dup import near_duplicate_pairs, select_distinct
from partb.data.settings import DataSettings
from partb.data.split import (
    SPLITS,
    Candidate,
    Unit,
    assign_rows,
    ordered_units,
    shuffled_candidates,
    split_size,
)

logger = logging.getLogger(__name__)

NEAR_DUPLICATES_NAME = "near_duplicates.csv"
NEAR_DUPLICATES_COLUMNS = (
    "dropped_group_id",
    "dropped_relpath",
    "kept_group_id",
    "kept_relpath",
    "shared_fraction",
)


@dataclass(frozen=True)
class NearDuplicate:
    """Kandydat pominięty, bo jego pierwsze E tokenów prawie powtarza utwór kept."""

    dropped: Candidate
    kept: Candidate
    fraction: float


@dataclass(frozen=True, eq=False)
class UnitSelection:
    """Utwory podziału, ich pierwsze E tokenów według sha256 i pominięte bliskie duplikaty."""

    units: tuple[Unit, ...]
    heads: Mapping[str, HeadResult]
    near_duplicates: tuple[NearDuplicate, ...]


def fetch_heads(
    cfg: DataSettings, root: Path, candidates: Sequence[Candidate], workers: int
) -> dict[str, HeadResult]:
    """Pierwsze E tokenów każdego kandydata według sha256 pliku."""
    width = cfg.units.tokens_per_unit
    todo = sorted({Job(c.relpath, c.sha256, width) for c in candidates}, key=lambda job: job.relpath)
    results = run_jobs(KIND_HEAD, todo, settings=cfg, root=root, workers=workers)
    return {result.sha256: result for result in progress(results, len(todo), KIND_HEAD)}


def select_units(
    cfg: DataSettings, root: Path, candidates: Sequence[Candidate], workers: int
) -> UnitSelection:
    """Utwory podziału według reguły z opisu modułu."""
    order = shuffled_candidates(candidates, cfg.split)
    need = split_size(cfg.split)
    heads: dict[str, HeadResult] = {}
    limit = min(need, len(order))
    while True:
        heads.update(fetch_heads(cfg, root, [c for c in order[:limit] if c.sha256 not in heads], workers))
        prefix = order[:limit]
        pairs = near_duplicate_pairs(
            [heads[c.sha256].tokens for c in prefix],
            cfg.dedup.near_duplicate_ngram,
            cfg.dedup.near_duplicate_threshold,
        )
        chosen = select_distinct(len(prefix), pairs, need)
        if len(chosen.kept) >= need or limit == len(order):
            break
        limit = min(len(order), limit + need - len(chosen.kept))
    found = tuple(NearDuplicate(prefix[d.dropped], prefix[d.kept], d.fraction) for d in chosen.dropped)
    for item in found:
        logger.info(
            "bliski duplikat %s pominięty, %.3f wspólnych n-gramów z %s",
            item.dropped.relpath,
            item.fraction,
            item.kept.relpath,
        )
    if len(chosen.kept) < need:
        raise ValueError(
            f"za mało grup z reprezentantem po pominięciu {len(found)} bliskich duplikatów: "
            f"{len(chosen.kept)}, a podział potrzebuje {need}. Zmniejsz liczności w [split]"
        )
    units = assign_rows([prefix[index] for index in chosen.kept], cfg.split)
    return UnitSelection(units, heads, found)


def token_arrays(units: Sequence[Unit], heads: Mapping[str, HeadResult]) -> dict[str, np.ndarray]:
    """Tablice uint16 [N, E] podziałów, wiersze w kolejności row."""
    arrays = {}
    for name in SPLITS:
        rows = [unit for unit in ordered_units(units) if unit.split == name]
        for unit in rows:
            if heads[unit.source_sha256].n_tokens_full != unit.n_tokens_full:
                raise ValueError(
                    f"{unit.source_relpath}: teraz {heads[unit.source_sha256].n_tokens_full} tokenów, "
                    f"w pamięci podręcznej {unit.n_tokens_full}. Usuń interim/cache i uruchom ponownie"
                )
        arrays[name] = np.stack([heads[unit.source_sha256].tokens for unit in rows])
    return arrays


def near_duplicates_csv_text(found: Sequence[NearDuplicate]) -> str:
    """Pominięte bliskie duplikaty z utworem, który został, i udziałem wspólnych n-gramów."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(NEAR_DUPLICATES_COLUMNS)
    writer.writerows(
        [item.dropped.group_id, item.dropped.relpath, item.kept.group_id, item.kept.relpath]
        + [f"{item.fraction:.6f}"]
        for item in found
    )
    return buffer.getvalue()
