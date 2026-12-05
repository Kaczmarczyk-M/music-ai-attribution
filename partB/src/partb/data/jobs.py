"""Zadania na pojedynczych plikach: analiza treści, liczba tokenów, pierwsze E tokenów.

Pula procesów startuje metodą spawn, tak samo na Linuksie i macOS. Każdy proces roboczy buduje
tokenizer raz, w inicjalizatorze puli, i trzyma go w zmiennej modułu _STATE.
Zadanie zna relpath i sha256 ze skanu. Plik o innym sha256 przerywa przebieg, bo jego wynik
trafiłby do pamięci podręcznej pod cudzym kluczem.
"""

from __future__ import annotations

import logging
import multiprocessing
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from partb.data.dedup import analyze_bytes
from partb.data.fsio import sha256_bytes
from partb.data.settings import DataSettings
from partb.data.tokenize import build_tokenizer, count_tokens_bytes, first_tokens_bytes

logger = logging.getLogger(__name__)

KIND_CONTENT = "content"
KIND_COUNT = "count"
KIND_HEAD = "head"
NEEDS_TOKENIZER = {KIND_CONTENT: False, KIND_COUNT: True, KIND_HEAD: True}
PROGRESS_EVERY_S = 30.0
MAX_CHUNK = 32

T = TypeVar("T")


@dataclass(frozen=True)
class Job:
    """Plik do przetworzenia. n_tokens dotyczy tylko zadań head."""

    relpath: str
    sha256: str
    n_tokens: int = 0


@dataclass(frozen=True, eq=False)
class HeadResult:
    sha256: str
    tokens: np.ndarray
    n_tokens_full: int


@dataclass(frozen=True)
class WorkerState:
    settings: DataSettings
    root: Path
    tokenizer: Any


_STATE: WorkerState | None = None


def make_state(settings: DataSettings, root: Path, need_tokenizer: bool) -> WorkerState:
    """Stan procesu roboczego. Tokenizer powstaje tylko dla zadań, które go potrzebują."""
    tokenizer = build_tokenizer(settings.tokenizer) if need_tokenizer else None
    return WorkerState(settings=settings, root=Path(root), tokenizer=tokenizer)


def _init_worker(settings: DataSettings, root: str, need_tokenizer: bool) -> None:
    global _STATE
    _STATE = make_state(settings, Path(root), need_tokenizer)


def read_checked(root: Path, job: Job) -> bytes:
    """Bajty pliku zadania. Inne sha256 niż ze skanu daje ValueError."""
    data = (root / job.relpath).read_bytes()
    actual = sha256_bytes(data)
    if actual != job.sha256:
        raise ValueError(
            f"{job.relpath}: sha256 {actual} zamiast {job.sha256}. Plik zmienił się po skanowaniu"
        )
    return data


def content_job(state: WorkerState, job: Job) -> dict[str, Any]:
    """Analiza treści jednego pliku jako słownik do pamięci podręcznej."""
    return analyze_bytes(read_checked(state.root, job), job.sha256, state.settings).to_dict()


def count_job(state: WorkerState, job: Job) -> dict[str, Any]:
    """Liczba tokenów jednego pliku jako słownik do pamięci podręcznej."""
    return count_tokens_bytes(read_checked(state.root, job), job.sha256, state.tokenizer).to_dict()


def head_job(state: WorkerState, job: Job) -> HeadResult:
    """Pierwsze job.n_tokens tokenów pliku i liczba tokenów całego pliku."""
    tokens, n_full = first_tokens_bytes(read_checked(state.root, job), state.tokenizer, job.n_tokens)
    return HeadResult(job.sha256, tokens, n_full)


JOBS = {KIND_CONTENT: content_job, KIND_COUNT: count_job, KIND_HEAD: head_job}


def _pooled(kind: str, job: Job) -> Any:
    if _STATE is None:
        raise RuntimeError("proces roboczy bez inicjalizacji")
    return JOBS[kind](_STATE, job)


def _chunksize(n_jobs: int, workers: int) -> int:
    return max(1, min(MAX_CHUNK, n_jobs // (workers * 16)))


def run_jobs(
    kind: str, jobs: Sequence[Job], *, settings: DataSettings, root: Path, workers: int
) -> Iterator[Any]:
    """Wyniki zadań. Przy workers > 1 kolejność wyników jest dowolna."""
    if kind not in JOBS:
        raise ValueError(f"nieznany rodzaj zadania: {kind}")
    pending = list(jobs)
    if not pending:
        return
    need = NEEDS_TOKENIZER[kind]
    if workers <= 1:
        state = make_state(settings, root, need)
        for job in pending:
            yield JOBS[kind](state, job)
        return
    if need:
        # Wyjątek w inicjalizatorze puli nie wraca do procesu głównego. Pula tworzy wtedy procesy
        # od nowa bez końca, więc błąd konfiguracji tokenizera musi wyjść tutaj.
        build_tokenizer(settings.tokenizer)
    context = multiprocessing.get_context("spawn")
    processes = min(workers, len(pending))
    with context.Pool(processes, initializer=_init_worker, initargs=(settings, str(root), need)) as pool:
        yield from pool.imap_unordered(partial(_pooled, kind), pending, _chunksize(len(pending), processes))


def progress(items: Iterable[T], total: int, label: str) -> Iterator[T]:
    """Przepuszcza elementy i co PROGRESS_EVERY_S sekund zapisuje postęp do logu."""
    start = last = time.monotonic()
    count = 0
    for count, item in enumerate(items, start=1):
        now = time.monotonic()
        if now - last >= PROGRESS_EVERY_S:
            logger.info("%s: %d/%d, %.0f s", label, count, total, now - start)
            last = now
        yield item
    logger.info("%s: %d/%d, %.0f s", label, count, total, time.monotonic() - start)
