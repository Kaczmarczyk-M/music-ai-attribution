"""Pochodzenie danych do manifestu: commit gita, wersje bibliotek, czas utworzenia."""

from __future__ import annotations

import logging
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

GIT_TIMEOUT_S = 10
LIBRARIES = ("numpy", "miditok", "symusic", "tokenizers", "requests")


def utc_now() -> str:
    """Bieżący czas UTC w ISO 8601 z dokładnością do sekundy."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=GIT_TIMEOUT_S
    )
    return completed.stdout.strip()


def git_state(root: Path) -> dict[str, Any]:
    """Commit HEAD i flaga niezacommitowanych zmian w root. Poza repozytorium oba pola to None."""
    try:
        commit = _git(root, "rev-parse", "HEAD")
        dirty = bool(_git(root, "status", "--porcelain", "--", "."))
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as err:
        logger.warning("brak informacji z gita dla %s: %s", root, err)
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def library_versions() -> dict[str, str | None]:
    """Wersja Pythona i bibliotek danych. Brak biblioteki to None."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions
