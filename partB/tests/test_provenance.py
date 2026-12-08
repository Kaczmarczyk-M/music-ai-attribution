"""Testy pochodzenia wyniku: git, wersje bibliotek, czas utworzenia."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from partb import paths, provenance

GIT_ENV = {
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@invalid",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@invalid",
}


def _git(root: Path, *args: str) -> None:
    env = {**os.environ, **GIT_ENV}
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, env=env)


def test_library_versions_lists_data_libraries() -> None:
    versions = provenance.library_versions()
    assert re.fullmatch(r"3\.\d+\.\d+", versions["python"])
    for name in ("numpy", "miditok", "symusic"):
        assert isinstance(versions[name], str) and versions[name]


def test_missing_library_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance, "DATA_LIBRARIES", ("numpy", "nie-ma-takiej-biblioteki"))
    versions = provenance.library_versions()
    assert versions["nie-ma-takiej-biblioteki"] is None


def test_utc_now_has_timezone() -> None:
    assert provenance.utc_now().endswith("+00:00")


def test_git_state_outside_repository(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert provenance.git_state(tmp_path) == (None, None)
        assert provenance.git_diff_sha256(tmp_path) is None
    assert "git" in caplog.text


def test_git_state_without_git_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(provenance.subprocess, "run", missing)
    assert provenance.git_state(paths.PARTB_ROOT) == (None, None)
    assert provenance.git_diff_sha256(paths.PARTB_ROOT) is None


@pytest.mark.skipif(shutil.which("git") is None, reason="brak gita")
def test_git_state_reports_commit_and_dirty_flag(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    commit, dirty = provenance.git_state(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{40}", commit or "")
    assert dirty is False
    assert provenance.git_diff_sha256(tmp_path) == hashlib.sha256(b"").hexdigest()
    (tmp_path / "a.txt").write_text("b", encoding="utf-8")
    assert provenance.git_state(tmp_path)[1] is True
    assert provenance.git_diff_sha256(tmp_path) != hashlib.sha256(b"").hexdigest()
