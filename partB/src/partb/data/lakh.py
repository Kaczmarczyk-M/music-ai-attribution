"""Lakh clean_midi: bezpieczne rozpakowanie archiwum i skan plików z kluczem grupy.

Archiwum rozpakowuje się do katalogu tymczasowego obok celu, a po sprawdzeniu zmienia nazwę.
Każdy element archiwum przechodzi kontrolę przed rozpakowaniem czegokolwiek. Ścieżka absolutna,
składnik .., link prowadzący poza cel albo plik specjalny kończą się UnsafeArchiveError.
Znacznik w katalogu celu ma sha256 archiwum i każdego rozpakowanego pliku.

Klucz grupy to artysta i tytuł po normalizacji: Unicode NFC, casefold i pojedyncze spacje.
Przyrostek .N oznacza duplikat tylko wtedy, gdy w tym samym katalogu artysty jest plik bez niego.
Dlatego "Nr.12.1.mid" trafia do grupy "Nr.12", a samo "Nr.12.mid" zostaje tytułem "Nr.12".
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tarfile
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from partb.data.fsio import file_sha256, read_json, write_json_atomic

logger = logging.getLogger(__name__)

MARKER_NAME = ".partb_extracted.json"
DUPLICATE_SUFFIX = re.compile(r"(.+)\.(\d+)")
DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


class UnsafeArchiveError(ValueError):
    """Element archiwum mógłby zapisać coś poza katalogiem celu."""


@dataclass(frozen=True)
class MidiFile:
    """Plik MIDI z clean_midi. relpath jest względny wobec katalogu głównego archiwum."""

    artist: str
    title: str
    relpath: str
    sha256: str
    size_bytes: int
    group_key: str


@dataclass(frozen=True)
class SkippedFile:
    relpath: str
    reason: str


@dataclass(frozen=True)
class ScanResult:
    files: tuple[MidiFile, ...]
    skipped: tuple[SkippedFile, ...]


def _inside(path: str, root: str) -> bool:
    return os.path.commonpath([path, root]) == root


def check_member(member: tarfile.TarInfo, dest: Path) -> None:
    """Rzuca UnsafeArchiveError dla elementu, który wyszedłby poza dest albo nie jest plikiem."""
    name = member.name
    root = os.path.normpath(os.path.abspath(dest))
    if not name or PurePosixPath(name).is_absolute() or DRIVE_PREFIX.match(name):
        raise UnsafeArchiveError(f"element archiwum ze ścieżką absolutną: {name!r}")
    if ".." in PurePosixPath(name).parts or not _inside(os.path.normpath(os.path.join(root, name)), root):
        raise UnsafeArchiveError(f"element archiwum wychodzi poza katalog celu: {name!r}")
    if member.issym() or member.islnk():
        link = member.linkname
        base = os.path.dirname(os.path.join(root, name)) if member.issym() else root
        target = os.path.normpath(os.path.join(base, link))
        if PurePosixPath(link).is_absolute() or not _inside(target, root):
            raise UnsafeArchiveError(f"link {name!r} prowadzi poza katalog celu: {link!r}")
        return
    if not (member.isfile() or member.isdir()):
        raise UnsafeArchiveError(f"nieobsługiwany typ elementu archiwum: {name!r}")


def read_marker(dest: Path) -> dict[str, Any] | None:
    """Znacznik rozpakowania z katalogu dest albo None, gdy go nie ma."""
    marker = Path(dest) / MARKER_NAME
    return read_json(marker) if marker.is_file() else None


def _regular_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for directory, _, names in os.walk(root, followlinks=False):
        found.extend(Path(directory) / name for name in names)
    return sorted(path for path in found if path.name != MARKER_NAME)


def _remove_tree(path: Path) -> None:
    def report(_function: object, failed: str, _info: object) -> None:
        logger.warning("nie udało się usunąć %s po przerwanym rozpakowaniu", failed)

    shutil.rmtree(path, onerror=report)


def _extract_into(archive: Path, tmp: Path, archive_sha256: str) -> None:
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        for member in members:
            check_member(member, tmp)
        tar.extractall(tmp, members=members, filter="data")
    files = {path.relative_to(tmp).as_posix(): file_sha256(path) for path in _regular_files(tmp)}
    marker = {
        "archive": archive.name,
        "archive_sha256": archive_sha256,
        "n_files": len(files),
        "files": files,
    }
    write_json_atomic(tmp / MARKER_NAME, marker)


def safe_extract(archive: Path, dest: Path, *, archive_sha256: str) -> Path:
    """Rozpakowuje archiwum do dest. Gotowy katalog z tego samego archiwum zostaje bez zmian."""
    dest = Path(dest)
    marker = read_marker(dest)
    if marker is not None:
        if marker.get("archive_sha256") == archive_sha256:
            logger.info("archiwum już rozpakowane w %s", dest)
            return dest
        raise ValueError(f"{dest}: rozpakowane z innego archiwum. Usuń katalog i uruchom ponownie")
    if dest.exists():
        raise ValueError(f"{dest}: katalog istnieje bez znacznika rozpakowania. Usuń go i uruchom ponownie")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
    try:
        logger.info("rozpakowanie %s do %s", archive, dest)
        _extract_into(Path(archive), tmp, archive_sha256)
        os.replace(tmp, dest)
    except BaseException:
        _remove_tree(tmp)
        raise
    return dest


def normalize_key(text: str) -> str:
    """Klucz porównania nazw: NFC, casefold, pojedyncze spacje, bez spacji na brzegach."""
    folded = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())
    return " ".join(folded.split())


def strip_duplicate_suffix(stem: str, plain_keys: set[str]) -> str:
    """Usuwa końcowe .N, gdy w katalogu artysty jest plik o nazwie bez tego przyrostka."""
    match = DUPLICATE_SUFFIX.fullmatch(stem)
    if match and normalize_key(match.group(1)) in plain_keys:
        return match.group(1)
    return stem


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _records_for_artist(root: Path, artist: str, relpaths: Sequence[str]) -> list[MidiFile]:
    stems = {relpath: PurePosixPath(relpath).stem for relpath in relpaths}
    plain_keys = {normalize_key(stem) for stem in stems.values()}
    records = []
    for relpath in relpaths:
        base = strip_duplicate_suffix(stems[relpath], plain_keys)
        path = root / relpath
        records.append(
            MidiFile(
                artist=_clean(artist),
                title=_clean(base),
                relpath=relpath,
                sha256=file_sha256(path),
                size_bytes=path.stat().st_size,
                group_key=f"{normalize_key(artist)}/{normalize_key(base)}",
            )
        )
    return records


def scan(root: Path, extensions: Sequence[str]) -> ScanResult:
    """Pliki <artysta>/<tytuł><rozszerzenie>. Inne pliki trafiają do skipped z powodem."""
    root = Path(root)
    allowed = {extension.lower() for extension in extensions}
    by_artist: dict[str, list[str]] = {}
    skipped: list[SkippedFile] = []
    for path in _regular_files(root):
        relpath = path.relative_to(root).as_posix()
        parts = relpath.split("/")
        if len(parts) != 2:
            skipped.append(SkippedFile(relpath, "plik poza katalogiem artysty"))
        elif path.suffix.lower() not in allowed:
            skipped.append(SkippedFile(relpath, f"rozszerzenie {path.suffix or 'brak'} spoza listy"))
        else:
            by_artist.setdefault(parts[0], []).append(relpath)
    files = [
        record for artist, rels in by_artist.items() for record in _records_for_artist(root, artist, rels)
    ]
    return ScanResult(
        tuple(sorted(files, key=lambda f: f.relpath)), tuple(sorted(skipped, key=lambda s: s.relpath))
    )


def verify_against_marker(result: ScanResult, marker: Mapping[str, Any], archive_root: str) -> None:
    """Sprawdza, że pliki w interim są te same co tuż po rozpakowaniu archiwum."""
    prefix = f"{archive_root}/"
    expected = {key[len(prefix) :]: value for key, value in marker["files"].items() if key.startswith(prefix)}
    seen = {f.relpath for f in result.files} | {s.relpath for s in result.skipped}
    extra = sorted(seen - set(expected))
    missing = sorted(set(expected) - seen)
    changed = sorted(f.relpath for f in result.files if expected.get(f.relpath, f.sha256) != f.sha256)
    for label, items in (("nowe pliki", extra), ("brak plików", missing), ("zmienione pliki", changed)):
        if items:
            raise ValueError(
                f"interim różni się od archiwum, {label}: {', '.join(items[:5])}. "
                "Usuń katalog interim i uruchom ponownie"
            )
