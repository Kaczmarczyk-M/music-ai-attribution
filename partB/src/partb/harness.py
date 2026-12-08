"""Przebiegi treningowe: specyfikacja, katalog przebiegu i kolejka z wznawianiem.

Przebieg ma katalog <runs>/<run_id>. Najpierw powstaje spec.json, potem atomowo model.pt,
a manifest.json na samym końcu, też atomowo. Katalog bez manifestu albo z model.pt o innym sha256
niż w manifeście to przebieg przerwany: kolejka usuwa go i trenuje od nowa.
Każdy przebieg z kolejki idzie w osobnym procesie python -m partb train --spec <plik>.
Po awarii albo restarcie wystarczy uruchomić kolejkę ponownie. Gotowe przebiegi są pomijane, ale
tylko gdy ich manifest zgadza się z bieżącym kodem, środowiskiem, konfiguracją i danymi.
Kolejka z --pieces dba, żeby każdy przebieg miał ważny log p właśnie tych utworów.
Dane i utwory sprawdza run_inputs, zanim powstanie katalog. Specyfikacja idzie bez zmian do train_run.
Pełny ślad błędu przebiegu trafia do train.log, na konsolę idzie krótki komunikat.
"""

from __future__ import annotations

import fcntl
import logging
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from partb import LOG_FORMAT, paths
from partb.code_hash import code_sha256
from partb.config import MAX_SEED, Config, load_config
from partb.dataset import load_processed
from partb.fileio import is_json_int, read_json, read_json_object, sha256_json, write_json_atomic
from partb.logp_store import ensure_run_logp
from partb.manifest import (
    LogpOutput,
    RunConflictError,
    RunTiming,
    build_manifest,
    check_provenance,
    current_provenance,
)
from partb.provenance import utc_now
from partb.run_inputs import check_pieces, require_processed
from partb.runs import model_matches
from partb.train import train_run

logger = logging.getLogger(__name__)
# Ślady błędów tylko do train.log. Nie propaguje do konsoli.
trace_logger = logging.getLogger(f"{__name__}.trace")
trace_logger.propagate = False
trace_logger.addHandler(logging.NullHandler())

RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
SPEC_KEYS = ("run_id", "seed", "removed", "tags")
QUEUE_DIR = ".queue"
LOCK_NAME = ".queue.lock"


class QueueLockedError(RuntimeError):
    """Inna kolejka działa już na tym samym katalogu przebiegów."""


@dataclass(frozen=True)
class RunSpec:
    """Jeden przebieg: ziarno i posortowane unit_id usuniętych utworów. Tagi tylko go opisują."""

    run_id: str
    seed: int
    removed: tuple[int, ...] = ()
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or RUN_ID_PATTERN.fullmatch(self.run_id) is None:
            raise ValueError(f"run_id {self.run_id!r}: dozwolone litery, cyfry, kropka, minus i podkreślnik")
        if not is_json_int(self.seed) or not 0 <= self.seed <= MAX_SEED:
            raise ValueError(
                f"{self.run_id}: seed musi być liczbą całkowitą 0..{MAX_SEED}, jest {self.seed!r}"
            )
        if not isinstance(self.removed, tuple) or not all(is_json_int(unit) for unit in self.removed):
            raise ValueError(f"{self.run_id}: removed musi zawierać liczby całkowite, jest {self.removed!r}")
        if list(self.removed) != sorted(set(self.removed)):
            raise ValueError(f"{self.run_id}: removed muszą być posortowane i bez powtórzeń")
        if not isinstance(self.tags, tuple) or not all(isinstance(tag, str) for tag in self.tags):
            raise ValueError(f"{self.run_id}: tags musi być krotką napisów")

    def to_dict(self) -> dict[str, Any]:
        """Specyfikacja przebiegu jako słownik gotowy do zapisu w JSON."""
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "removed": list(self.removed),
            "tags": list(self.tags),
        }

    def spec_hash(self) -> str:
        """sha256 kanonicznego JSON z run_id, seed i removed. Tagi nie zmieniają przebiegu i nie wchodzą."""
        return sha256_json({"run_id": self.run_id, "seed": self.seed, "removed": list(self.removed)})

    @classmethod
    def from_dict(cls, raw: Any) -> RunSpec:
        """Specyfikacja z JSON. Sprawdza pola i sortuje removed. Wartości sprawdza __post_init__."""
        if not isinstance(raw, Mapping):
            raise ValueError(f"specyfikacja musi być obiektem JSON, jest {raw!r}")
        unknown = sorted(set(raw) - set(SPEC_KEYS))
        missing = [key for key in ("run_id", "seed") if key not in raw]
        if unknown or missing:
            raise ValueError(f"specyfikacja: nieznane pola {unknown}, brakujące pola {missing}")
        removed, tags = raw.get("removed", []), raw.get("tags", [])
        if not isinstance(removed, list | tuple) or not isinstance(tags, list | tuple):
            raise ValueError(f"removed i tags muszą być listami, są {removed!r} i {tags!r}")
        # Sortuję tylko same liczby. Listę z innymi wartościami odrzuci __post_init__.
        if all(is_json_int(unit) for unit in removed):
            removed = sorted(removed)
        return cls(run_id=raw["run_id"], seed=raw["seed"], removed=tuple(removed), tags=tuple(tags))


def load_spec_file(path: Path) -> RunSpec:
    """Czyta specyfikację przebiegu z pliku JSON."""
    try:
        return RunSpec.from_dict(read_json(path))
    except ValueError as err:
        raise ValueError(f"{path}: {err}") from err


def load_queue(path: Path) -> tuple[RunSpec, ...]:
    """Plik kolejki to lista specyfikacji JSON z unikalnymi run_id."""
    raw = read_json(path)
    if not isinstance(raw, list):
        raise ValueError(f"{path}: kolejka musi być listą specyfikacji JSON")
    specs: list[RunSpec] = []
    for index, item in enumerate(raw):
        try:
            specs.append(RunSpec.from_dict(item))
        except ValueError as err:
            raise ValueError(f"{path}: pozycja [{index}]: {err}") from err
    run_ids = [spec.run_id for spec in specs]
    repeated = sorted({run_id for run_id in run_ids if run_ids.count(run_id) > 1})
    if repeated:
        raise ValueError(f"{path}: powtórzone run_id: {', '.join(repeated)}")
    return tuple(specs)


def run_dir_for(spec: RunSpec) -> Path:
    """Katalog przebiegu o tym run_id."""
    return paths.runs_dir() / spec.run_id


def is_complete(run_dir: Path, spec: RunSpec) -> bool:
    """Przebieg jest gotowy, gdy ma manifest z tym samym spec_hash i model.pt o sha256 z manifestu."""
    manifest_path = Path(run_dir) / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = read_json_object(manifest_path)
    return manifest.get("spec_hash") == spec.spec_hash() and model_matches(run_dir, manifest)


def remove_partial(run_dir: Path) -> None:
    """Usuwa przerwany przebieg. Odmawia dla katalogu spoza katalogu przebiegów albo z manifestem."""
    runs = paths.runs_dir().resolve()
    target = Path(run_dir).resolve()
    if target.parent != runs:
        raise RuntimeError(f"odmowa usunięcia {target}: katalog spoza {runs}")
    if (target / "manifest.json").exists():
        raise RuntimeError(f"odmowa usunięcia {target}: katalog ma manifest")
    logger.warning("usuwam przerwany przebieg %s", target)
    shutil.rmtree(target)


def prepare_run_dir(run_dir: Path, spec: RunSpec, expected: Mapping[str, str | None]) -> bool:
    """True, gdy przebieg trzeba wykonać. Przerwany katalog usuwa, obcy zgłasza jako RunConflictError.

    Gotowy zostawia, ale tylko z pochodzeniem expected w manifeście, inaczej też RunConflictError.
    """
    if is_complete(run_dir, spec):
        check_provenance(run_dir, expected)
        logger.info("przebieg %s jest gotowy, pomijam trening", spec.run_id)
        return False
    manifest_path = Path(run_dir) / "manifest.json"
    if manifest_path.is_file():
        found = read_json_object(manifest_path).get("spec_hash")
        if found == spec.spec_hash():
            logger.warning("%s: model.pt nie zgadza się z manifestem, przebieg do powtórki", run_dir)
            manifest_path.unlink()
            remove_partial(run_dir)
            return True
        raise RunConflictError(
            f"{run_dir}: manifest ma spec_hash {found}, a specyfikacja {spec.spec_hash()}. "
            "Ten run_id użyto już z inną specyfikacją. Zmień run_id albo usuń katalog ręcznie."
        )
    if Path(run_dir).exists():
        remove_partial(run_dir)
    return True


@contextmanager
def _file_logging(path: Path) -> Iterator[None]:
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    targets = (logging.getLogger(), trace_logger)
    for target in targets:
        target.addHandler(handler)
    try:
        yield
    finally:
        for target in targets:
            target.removeHandler(handler)
        handler.close()


def _checked_inputs(cfg: Config, device: str, pieces: Path | None) -> dict[str, str | None]:
    """Sprawdza dane i utwory, zanim powstanie katalog przebiegu. Zwraca bieżące pochodzenie."""
    require_processed()
    if pieces is not None:
        check_pieces(pieces, cfg)
    return current_provenance(cfg, device)


def _record_logp(run_dir: Path, cfg: Config, pieces: Path, device: str) -> LogpOutput:
    record = ensure_run_logp(run_dir, cfg=cfg, pieces=pieces, device=device)
    return LogpOutput(record.path, record.logp_sha256, Path(record.pieces_path), record.pieces_sha256)


def _train_and_record(
    spec: RunSpec, cfg: Config, run_dir: Path, device: str, pieces: Path | None
) -> dict[str, Any]:
    started, clock, code = utc_now(), time.monotonic(), code_sha256()
    data = load_processed(cfg.model.block_size)
    result = train_run(cfg, data, seed=spec.seed, removed=spec.removed, run_dir=run_dir, device=device)
    logp = None if pieces is None else _record_logp(run_dir, cfg, pieces, device)
    timing = RunTiming(started, utc_now(), time.monotonic() - clock)
    manifest = build_manifest(
        spec=spec.to_dict(),
        spec_hash=spec.spec_hash(),
        cfg=cfg,
        data_manifest_sha256=data.manifest_sha256,
        code=code,
        result=result,
        timing=timing,
        logp=logp,
    )
    write_json_atomic(run_dir / "manifest.json", manifest)
    logger.info("przebieg %s gotowy: val_loss %.4f, %.1f s", spec.run_id, result.val_loss, timing.duration_s)
    return manifest


def execute_run(
    spec: RunSpec, cfg: Config, *, device: str = "auto", pieces: Path | None = None
) -> dict[str, Any]:
    """Wykonuje przebieg w <runs>/<run_id> i zwraca manifest.

    Gotowy przebieg zwraca bez treningu, jeśli jego pochodzenie zgadza się z bieżącym.
    Z pieces dolicza wtedy brakujący log p. Inne pochodzenie to RunConflictError.
    Brak danych albo złe utwory przerywają pracę przed utworzeniem katalogu przebiegu.
    """
    expected = _checked_inputs(cfg, device, pieces)
    run_dir = run_dir_for(spec)
    if not prepare_run_dir(run_dir, spec, expected):
        if pieces is not None:
            ensure_run_logp(run_dir, cfg=cfg, pieces=Path(pieces), device=device)
        return read_json_object(run_dir / "manifest.json")
    run_dir.mkdir(parents=True)
    write_json_atomic(run_dir / "spec.json", spec.to_dict())
    with _file_logging(run_dir / "train.log"):
        try:
            return _train_and_record(spec, cfg, run_dir, device, None if pieces is None else Path(pieces))
        except Exception as err:
            log_path = run_dir / "train.log"
            logger.error("przebieg %s przerwany błędem: %s. Pełny ślad w %s", spec.run_id, err, log_path)
            trace_logger.exception("ślad błędu przebiegu %s", spec.run_id)
            raise


@dataclass(frozen=True)
class QueueReport:
    """Wynik kolejki. failed i error opisują przebieg, na którym kolejka stanęła."""

    completed: tuple[str, ...]
    skipped: tuple[str, ...]
    failed: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        """Prawda, gdy żaden przebieg w kolejce nie zakończył się błędem."""
        return self.failed is None

    @property
    def message(self) -> str:
        """Jedno zdanie dla człowieka: podsumowanie albo przebieg, na którym kolejka stanęła, i błąd."""
        if self.ok:
            done, ready = len(self.completed), len(self.skipped)
            return f"Kolejka zakończona: {done} wykonanych, {ready} gotowych wcześniej."
        reason = str(self.error).rstrip().rstrip(".")
        return f"Kolejka zatrzymana na przebiegu {self.failed}: {reason}. Ponowne uruchomienie wznowi pracę."


def train_in_subprocess(
    spec_file: Path, *, config_path: Path | None, device: str, pieces: Path | None
) -> int:
    """Uruchamia python -m partb train --spec <plik> w osobnym procesie i zwraca jego kod wyjścia."""
    command = [sys.executable, "-m", "partb", "train", "--spec", str(spec_file), "--device", device]
    if config_path is not None:
        command += ["--config", str(Path(config_path).resolve())]
    if pieces is not None:
        command += ["--pieces", str(Path(pieces).resolve())]
    return subprocess.run(command, check=False).returncode


@contextmanager
def queue_lock(runs: Path) -> Iterator[Path]:
    """Blokada flock na runs/.queue.lock. System zwalnia ją sam, gdy proces zginie."""
    runs.mkdir(parents=True, exist_ok=True)
    lock_path = runs / LOCK_NAME
    with lock_path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise QueueLockedError(f"Inna kolejka już działa na {runs}. Blokada: {lock_path}") from err
        try:
            yield lock_path
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write_spec_file(spec: RunSpec) -> Path:
    directory = paths.runs_dir() / QUEUE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{spec.run_id}.json"
    write_json_atomic(path, spec.to_dict())
    return path


def _execute_or_skip(
    spec: RunSpec,
    expected: Mapping[str, str | None],
    runner: Callable[[Path], int],
    logp: Callable[[Path], object] | None,
) -> bool:
    """True, gdy przebieg wykonano teraz. False, gdy był gotowy wcześniej. Potem dba o log p."""
    run_dir = run_dir_for(spec)
    executed = prepare_run_dir(run_dir, spec, expected)
    if executed:
        logger.info("start przebiegu %s", spec.run_id)
        code = runner(_write_spec_file(spec))
        if code != 0:
            raise RuntimeError(
                f"przebieg {spec.run_id} zakończył się kodem {code}. Log: {run_dir / 'train.log'}"
            )
        if not is_complete(run_dir, spec):
            raise RuntimeError(f"przebieg {spec.run_id} zakończył się bez manifestu w {run_dir}")
        check_provenance(run_dir, expected)
    if logp is not None:
        logp(run_dir)
    return executed


def run_queue(
    path: Path,
    *,
    config_path: Path | None = None,
    device: str = "auto",
    pieces: Path | None = None,
    runner: Callable[[Path], int] | None = None,
) -> QueueReport:
    """Wykonuje po kolei niegotowe przebiegi z pliku kolejki. Staje na pierwszym błędzie.

    runner dostaje plik specyfikacji i zwraca kod wyjścia. Domyślnie to train_in_subprocess.
    """
    specs = load_queue(path)
    cfg = load_config(config_path)
    expected = _checked_inputs(cfg, device, pieces)
    logp = None if pieces is None else partial(ensure_run_logp, cfg=cfg, pieces=Path(pieces), device=device)
    run = runner or partial(train_in_subprocess, config_path=config_path, device=device, pieces=pieces)
    completed: list[str] = []
    skipped: list[str] = []
    with queue_lock(paths.runs_dir()):
        for spec in specs:
            try:
                executed = _execute_or_skip(spec, expected, run, logp)
            except (RuntimeError, ValueError, OSError) as err:
                logger.error("kolejka zatrzymana na %s: %s", spec.run_id, err)
                return QueueReport(tuple(completed), tuple(skipped), spec.run_id, str(err))
            (completed if executed else skipped).append(spec.run_id)
    report = QueueReport(tuple(completed), tuple(skipped))
    logger.info(report.message)
    return report
