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
import json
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

from partb import paths
from partb.code_hash import code_sha256
from partb.config import MAX_SEED, Config, load_config
from partb.dataset import load_processed
from partb.fileio import file_sha256, read_json_object, sha256_json, write_json_atomic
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
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

Runner = Callable[["RunSpec", Path], int]
LogpJob = Callable[[Path], object]


class QueueLockedError(RuntimeError):
    """Inna kolejka działa już na tym samym katalogu przebiegów."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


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
        if not _is_int(self.seed) or not 0 <= self.seed <= MAX_SEED:
            raise ValueError(
                f"{self.run_id}: seed musi być liczbą całkowitą 0..{MAX_SEED}, jest {self.seed!r}"
            )
        if not isinstance(self.removed, tuple) or not all(_is_int(unit) for unit in self.removed):
            raise ValueError(f"{self.run_id}: removed musi być krotką liczb całkowitych")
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
        """Specyfikacja z JSON. removed jest sortowane, powtórzenia i nieznane pola to błąd."""
        if not isinstance(raw, Mapping):
            raise ValueError(f"specyfikacja musi być obiektem JSON, jest {raw!r}")
        unknown = sorted(set(raw) - set(SPEC_KEYS))
        missing = [key for key in ("run_id", "seed") if key not in raw]
        if unknown or missing:
            raise ValueError(f"specyfikacja: nieznane pola {unknown}, brakujące pola {missing}")
        removed, tags = raw.get("removed", []), raw.get("tags", [])
        if not isinstance(removed, list | tuple) or not all(_is_int(unit) for unit in removed):
            raise ValueError(f"removed musi być listą liczb całkowitych, jest {removed!r}")
        if len(set(removed)) != len(removed):
            raise ValueError("removed zawiera powtórzone unit_id")
        if not isinstance(tags, list | tuple):
            raise ValueError(f"tags musi być listą napisów, jest {tags!r}")
        return cls(run_id=raw["run_id"], seed=raw["seed"], removed=tuple(sorted(removed)), tags=tuple(tags))


def _load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ValueError(f"{path}: niepoprawny JSON: {err}") from err


def load_spec_file(path: Path) -> RunSpec:
    """Czyta specyfikację przebiegu z pliku JSON."""
    try:
        return RunSpec.from_dict(_load_json(path))
    except ValueError as err:
        raise ValueError(f"{path}: {err}") from err


def load_queue(path: Path) -> tuple[RunSpec, ...]:
    """Plik kolejki to lista specyfikacji JSON z unikalnymi run_id."""
    raw = _load_json(path)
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


def _model_matches(run_dir: Path, manifest: dict[str, Any]) -> bool:
    model_path = Path(run_dir) / "model.pt"
    return model_path.is_file() and file_sha256(model_path) == manifest.get("model_sha256")


def is_complete(run_dir: Path, spec: RunSpec) -> bool:
    """Przebieg jest gotowy, gdy ma manifest z tym samym spec_hash i model.pt o sha256 z manifestu."""
    manifest_path = Path(run_dir) / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = read_json_object(manifest_path)
    return manifest.get("spec_hash") == spec.spec_hash() and _model_matches(run_dir, manifest)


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


def prepare_run_dir(run_dir: Path, spec: RunSpec) -> bool:
    """True, gdy przebieg trzeba wykonać. Przerwany katalog usuwa, gotowy zostawia, obcy zgłasza."""
    if is_complete(run_dir, spec):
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
    require_processed()
    if pieces is not None:
        check_pieces(pieces, cfg)
    run_dir = run_dir_for(spec)
    if not prepare_run_dir(run_dir, spec):
        check_provenance(run_dir, current_provenance(cfg, device))
        logger.info("przebieg %s jest gotowy, pomijam trening", spec.run_id)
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
    completed: tuple[str, ...]
    skipped: tuple[str, ...]
    failed: str | None
    message: str

    @property
    def ok(self) -> bool:
        """Prawda, gdy żaden przebieg w kolejce nie zakończył się błędem."""
        return self.failed is None


def subprocess_runner(*, config_path: Path | None, device: str, pieces: Path | None) -> Runner:
    """Runner uruchamiający python -m partb train --spec <plik> w osobnym procesie."""

    def run(spec: RunSpec, spec_file: Path) -> int:
        command = [sys.executable, "-m", "partb", "train", "--spec", str(spec_file), "--device", device]
        if config_path is not None:
            command += ["--config", str(Path(config_path).resolve())]
        if pieces is not None:
            command += ["--pieces", str(Path(pieces).resolve())]
        logger.info("start przebiegu %s", spec.run_id)
        return subprocess.run(command, check=False).returncode

    return run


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


def _execute_or_skip(spec: RunSpec, expected: Mapping[str, str | None], runner: Runner) -> bool:
    run_dir = run_dir_for(spec)
    if not prepare_run_dir(run_dir, spec):
        check_provenance(run_dir, expected)
        logger.info("pomijam gotowy przebieg %s", spec.run_id)
        return False
    code = runner(spec, _write_spec_file(spec))
    if code != 0:
        raise RuntimeError(f"przebieg {spec.run_id} zakończył się kodem {code}. Log: {run_dir / 'train.log'}")
    if not is_complete(run_dir, spec):
        raise RuntimeError(f"przebieg {spec.run_id} zakończył się bez manifestu w {run_dir}")
    check_provenance(run_dir, expected)
    return True


def _run_one(spec: RunSpec, expected: Mapping[str, str | None], runner: Runner, logp: LogpJob | None) -> bool:
    """True, gdy przebieg wykonano teraz. False, gdy był gotowy wcześniej. Potem dba o log p."""
    executed = _execute_or_skip(spec, expected, runner)
    if logp is not None:
        logp(run_dir_for(spec))
    return executed


def run_queue(
    path: Path,
    *,
    config_path: Path | None = None,
    device: str = "auto",
    pieces: Path | None = None,
    runner: Runner | None = None,
) -> QueueReport:
    """Wykonuje po kolei niegotowe przebiegi z pliku kolejki. Staje na pierwszym błędzie."""
    specs = load_queue(path)
    cfg = load_config(config_path)
    require_processed()
    if pieces is not None:
        check_pieces(pieces, cfg)
    expected = current_provenance(cfg, device)
    logp = None if pieces is None else partial(ensure_run_logp, cfg=cfg, pieces=Path(pieces), device=device)
    run = runner or subprocess_runner(config_path=config_path, device=device, pieces=pieces)
    completed: list[str] = []
    skipped: list[str] = []
    with queue_lock(paths.runs_dir()):
        for spec in specs:
            try:
                executed = _run_one(spec, expected, run, logp)
            except (RuntimeError, ValueError, OSError) as err:
                logger.error("kolejka zatrzymana na %s: %s", spec.run_id, err)
                message = (
                    f"Kolejka zatrzymana na przebiegu {spec.run_id}: {str(err).rstrip().rstrip('.')}. "
                    "Ponowne uruchomienie wznowi pracę."
                )
                return QueueReport(tuple(completed), tuple(skipped), spec.run_id, message)
            (completed if executed else skipped).append(spec.run_id)
    summary = f"Kolejka zakończona: {len(completed)} wykonanych, {len(skipped)} gotowych wcześniej."
    logger.info(summary)
    return QueueReport(tuple(completed), tuple(skipped), None, summary)
