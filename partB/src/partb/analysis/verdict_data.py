"""Wczytanie ukończonych retreningów do analizy kroku 19.

Każdy przebieg musi mieć manifest.json, model ze zgodnym sha256 i log p wszystkich utworów
wygenerowanych, czytany przez partb.logp_store.load_logp. Specyfikacja z manifestu, czyli ziarno
i lista usuniętych utworów, musi być taka sama jak w pliku kolejki. Wszystkie przebiegi, razem z base,
mają tę samą konfigurację, dane, kod treningu i urządzenie.

Utwory biorę w kolejności oceny z pieces.json. Utwór wchodzi, gdy są przebiegi top-20 wszystkich
metod. Biorę najdłuższy początek tej kolejności bez braków, jak w kroku 18 planu: raport idzie
na pierwszych ukończonych utworach. Przebiegi losowe biorę wszystkie ukończone z kolejki R1..R20.
Spadek to log p pod base minus log p pod retreningiem, dla wszystkich utworów wygenerowanych.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from partb.analysis.gate_runs import RunInfo, check_same_provenance, read_run
from partb.harness import RunSpec
from partb.logp_store import load_logp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrainSet:
    """Spadki log p z ukończonych retreningów. Wiersze method_drops idą w kolejności pieces."""

    pieces: tuple[int, ...]
    pending: tuple[int, ...]
    methods: tuple[str, ...]
    base_logp: np.ndarray
    method_drops: Mapping[str, np.ndarray]
    random_ids: tuple[str, ...]
    random_drops: np.ndarray
    runs: Mapping[str, Mapping[str, Any]]


def top20_run_id(method: str, piece: int) -> str:
    """Nazwa przebiegu top-20 metody dla utworu, taka jak w kolejce top20.json."""
    return f"top20-{method}-p{piece}"


def _is_complete(runs_dir: Path, run_id: str) -> bool:
    return (Path(runs_dir) / run_id / "manifest.json").is_file()


def _checked_run(runs_dir: Path, spec: RunSpec) -> RunInfo:
    info = read_run(Path(runs_dir) / spec.run_id)
    if info.seed != spec.seed or tuple(sorted(info.removed)) != tuple(sorted(spec.removed)):
        raise ValueError(f"{spec.run_id}: ziarno albo usunięte utwory w manifeście różnią się od kolejki")
    return info


def complete_pieces(
    runs_dir: Path, indices: Sequence[int], methods: Sequence[str]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Najdłuższy początek kolejności oceny z przebiegami wszystkich metod i reszta utworów."""
    done: list[int] = []
    for position, piece in enumerate(indices):
        if not all(_is_complete(runs_dir, top20_run_id(method, piece)) for method in methods):
            rest = tuple(indices[position:])
            later = [p for p in rest[1:] if all(_is_complete(runs_dir, top20_run_id(m, p)) for m in methods)]
            if later:
                logger.warning("utwory %s są gotowe, ale po brakującym %d, pomijam je", later, piece)
            return tuple(done), rest
        done.append(int(piece))
    return tuple(done), ()


def _drops(runs_dir: Path, info: RunInfo, generated: Path, base: np.ndarray) -> np.ndarray:
    logp = load_logp(Path(runs_dir) / info.run_id, generated)
    if logp.shape != base.shape:
        raise ValueError(f"{info.run_id}: log p ma kształt {logp.shape}, base {base.shape}")
    return base - logp


def _queue_map(queue: Sequence[RunSpec]) -> dict[str, RunSpec]:
    return {spec.run_id: spec for spec in queue}


def _run_record(info: RunInfo) -> dict[str, Any]:
    return {"model_sha256": info.model_sha256, "seed": info.seed, "removed": list(info.removed)}


def load_retrain_set(
    *,
    runs_dir: Path,
    generated: Path,
    indices: Sequence[int],
    methods: Sequence[str],
    random_queue: Sequence[RunSpec],
    top20_queue: Sequence[RunSpec],
    base_id: str = "base",
) -> RetrainSet:
    """Spadki log p ukończonych retreningów losowych i top-20, sprawdzone z kolejkami."""
    base_info = read_run(Path(runs_dir) / base_id)
    if base_info.removed:
        raise ValueError(f"{base_id}: przebieg bazowy nie może mieć usuniętych utworów")
    base = load_logp(Path(runs_dir) / base_id, generated).astype(np.float64)
    randoms = [_checked_run(runs_dir, spec) for spec in random_queue if _is_complete(runs_dir, spec.run_id)]
    pieces, pending = complete_pieces(runs_dir, indices, methods)
    queue = _queue_map(top20_queue)
    tops: dict[str, list[RunInfo]] = {method: [] for method in methods}
    for piece in pieces:
        for method in methods:
            run_id = top20_run_id(method, piece)
            if run_id not in queue:
                raise ValueError(f"{run_id}: przebieg jest w runs, ale nie ma go w kolejce top-20")
            tops[method].append(_checked_run(runs_dir, queue[run_id]))
    infos = [base_info, *randoms, *(info for group in tops.values() for info in group)]
    check_same_provenance(infos)
    width = base.shape[0]
    return RetrainSet(
        pieces=pieces,
        pending=pending,
        methods=tuple(methods),
        base_logp=base,
        method_drops={
            m: np.stack([_drops(runs_dir, i, generated, base) for i in tops[m]])
            if pieces
            else np.zeros((0, width))
            for m in methods
        },
        random_ids=tuple(info.run_id for info in randoms),
        random_drops=(
            np.stack([_drops(runs_dir, i, generated, base) for i in randoms])
            if randoms
            else np.zeros((0, width))
        ),
        runs={info.run_id: _run_record(info) for info in infos},
    )
