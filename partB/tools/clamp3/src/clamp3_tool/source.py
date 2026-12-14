"""Kod CLaMP 3 z archiwum: rozpakowanie do third_party i import oficjalnych modułów.

Archiwum to migawka repozytorium sanderwood/clamp3 przy jednym commicie, nazwa
clamp3-<commit>.tar.gz. Rozpakowanie idzie do third_party/clamp3-<commit>/ obok tego projektu.
Plik .archive_sha256 w tym katalogu pamięta hash archiwum, więc drugie wywołanie nic nie robi.
Moduły config i utils z katalogu code/ oraz batch_midi2mtf z preprocessing/midi/ są importowane
bez zmian. Dzięki temu konwersja MIDI na MTF i model są dokładnie te z oficjalnego kodu.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import logging
import re
import shutil
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

logger = logging.getLogger(__name__)

TOOL_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY_DIR = TOOL_ROOT / "third_party"
SOURCE_PATTERN = re.compile(r"^clamp3-([0-9a-f]{40})$")
MARKER_NAME = ".archive_sha256"
REQUIRED_FILES = ("code/config.py", "code/utils.py", "preprocessing/midi/batch_midi2mtf.py")
CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class Official:
    """Oficjalne moduły CLaMP 3 i commit, z którego pochodzą."""

    commit: str
    source_dir: Path
    config: ModuleType
    utils: ModuleType
    midi2mtf: ModuleType


def file_sha256(path: Path) -> str:
    """sha256 pliku liczone porcjami."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def commit_of(directory_name: str) -> str:
    """Commit z nazwy katalogu albo archiwum clamp3-<commit>. Inna nazwa daje ValueError."""
    stem = directory_name.removesuffix(".tar.gz")
    match = SOURCE_PATTERN.match(stem)
    if match is None:
        raise ValueError(f"{directory_name}: oczekiwano nazwy clamp3-<40 znaków hex commitu>")
    return match.group(1)


def _check_layout(source_dir: Path) -> None:
    missing = [name for name in REQUIRED_FILES if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{source_dir}: brak plików CLaMP 3: {', '.join(missing)}")


def _extract_to(archive: Path, target: Path, digest: str) -> None:
    """Rozpakowuje do katalogu tymczasowego obok celu i przenosi go jednym rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=target.parent))
    try:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(staging, filter="data")
        top = [path for path in staging.iterdir()]
        if [path.name for path in top] != [target.name]:
            names = ", ".join(sorted(path.name for path in top))
            raise ValueError(f"{archive}: archiwum ma mieć jeden katalog {target.name}, ma: {names}")
        _check_layout(top[0])
        (top[0] / MARKER_NAME).write_text(digest + "\n", encoding="utf-8")
        top[0].rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def extract_archive(archive: Path, third_party: Path = THIRD_PARTY_DIR) -> Path:
    """Rozpakowuje archiwum CLaMP 3 do third_party i zwraca katalog kodu.

    Gotowy katalog z tym samym hashem archiwum zostaje bez zmian. Katalog z innym hashem
    albo bez znacznika daje błąd, bo nie wiadomo, skąd pochodzi.
    """
    archive = Path(archive)
    if not archive.is_file():
        raise FileNotFoundError(f"brak archiwum CLaMP 3: {archive}")
    commit = commit_of(archive.name)
    target = Path(third_party) / f"clamp3-{commit}"
    digest = file_sha256(archive)
    if target.exists():
        marker = target / MARKER_NAME
        found = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
        if found != digest:
            raise ValueError(f"{target} już istnieje, ale nie pochodzi z {archive}. Usuń go ręcznie.")
        logger.info("kod CLaMP 3 już rozpakowany w %s", target)
        return target
    _extract_to(archive, target, digest)
    logger.info("rozpakowano CLaMP 3 %s do %s", commit, target)
    return target


def find_source(third_party: Path = THIRD_PARTY_DIR) -> Path:
    """Jedyny katalog clamp3-<commit> w third_party."""
    root = Path(third_party)
    found = sorted(p for p in root.glob("clamp3-*") if p.is_dir()) if root.is_dir() else []
    if len(found) != 1:
        raise FileNotFoundError(
            f"w {root} ma być dokładnie jeden katalog clamp3-<commit>, jest {len(found)}. "
            "Uruchom najpierw: python -m clamp3_tool setup --archive <clamp3-commit.tar.gz>"
        )
    return found[0]


def _import_from(directory: Path, name: str) -> ModuleType:
    """Import modułu name z katalogu directory. Moduł o tej nazwie spoza katalogu to błąd."""
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    module = importlib.import_module(name)
    origin = Path(module.__file__ or "").resolve()
    if origin.parent != directory.resolve():
        raise ImportError(f"moduł {name} pochodzi z {origin}, oczekiwano katalogu {directory}")
    return module


def _import_file(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"nie da się wczytać {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_official(source_dir: Path) -> Official:
    """Importuje config i utils z code/ oraz batch_midi2mtf. utils importuje torch i transformers."""
    source_dir = Path(source_dir).resolve()
    _check_layout(source_dir)
    code_dir = source_dir / "code"
    config = _import_from(code_dir, "config")
    utils = _import_from(code_dir, "utils")
    midi2mtf = _import_file(source_dir / "preprocessing/midi/batch_midi2mtf.py", "clamp3_batch_midi2mtf")
    return Official(commit_of(source_dir.name), source_dir, config, utils, midi2mtf)


def load_midi2mtf(source_dir: Path) -> ModuleType:
    """Sam moduł batch_midi2mtf, bez torch. Wystarcza do konwersji MIDI na MTF."""
    source_dir = Path(source_dir).resolve()
    _check_layout(source_dir)
    return _import_file(source_dir / "preprocessing/midi/batch_midi2mtf.py", "clamp3_batch_midi2mtf")
