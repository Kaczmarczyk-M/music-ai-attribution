"""Pochodzenie wyniku do manifestów: czas UTC, stan gita i wersje bibliotek.

Moduł nie importuje torch ani partb.data. Używa go manifest przebiegu treningu
i manifest danych z partb.data.pipeline.
"""

from __future__ import annotations

import hashlib
import logging
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

logger = logging.getLogger(__name__)

GIT_TIMEOUT_S = 30
# Biblioteki, od których zależą dane w processed/. Ich wersje trafiają do manifestu danych.
DATA_LIBRARIES = ("numpy", "miditok", "symusic", "tokenizers", "requests")

_GIT_ERRORS = (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired)


def utc_now() -> str:
    """Bieżący czas UTC jako tekst ISO 8601 z dokładnością do sekundy."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=GIT_TIMEOUT_S
    )
    return completed.stdout.strip()


def git_state(root: Path) -> tuple[str | None, bool | None]:
    """Commit HEAD i flaga niezacommitowanych zmian w root. Bez gita albo poza repo: None, None."""
    try:
        commit = _git(root, "rev-parse", "HEAD")
        dirty = bool(_git(root, "status", "--porcelain", "--", "."))
    except _GIT_ERRORS as err:
        logger.warning("brak informacji z gita dla %s: %s", root, err)
        return None, None
    return commit, dirty


def git_diff_sha256(root: Path) -> str | None:
    """sha256 wyniku git diff HEAD dla root. Bez gita albo poza repo: None."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "diff", "HEAD", "--binary", "--", "."],
            capture_output=True,
            check=True,
            timeout=GIT_TIMEOUT_S,
        )
    except _GIT_ERRORS as err:
        logger.warning("brak diffu z gita dla %s: %s", root, err)
        return None
    return hashlib.sha256(completed.stdout).hexdigest()


def library_versions() -> dict[str, str | None]:
    """Wersja Pythona i bibliotek z DATA_LIBRARIES. Brak biblioteki to None."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in DATA_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions
