"""Rozpakowanie archiwum CLaMP 3 i import modułu konwersji MIDI na MTF."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from clamp3_tool import source

COMMIT = "9016d2b0c8d12d1aa79c2e0ab201e6822bdc83a8"
FAKE_MIDI2MTF = """
def load_midi(filename, m3_compatible):
    return "ticks_per_beat 480\\n" + filename
"""


def _add(tar: tarfile.TarFile, name: str, text: str) -> None:
    data = text.encode("utf-8")
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def make_archive(directory: Path, top: str = f"clamp3-{COMMIT}", extra: tuple[str, ...] = ()) -> Path:
    """Małe archiwum o układzie repozytorium CLaMP 3."""
    path = directory / f"clamp3-{COMMIT}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        _add(tar, f"{top}/code/config.py", "PATCH_LENGTH = 512\n")
        _add(tar, f"{top}/code/utils.py", "X = 1\n")
        _add(tar, f"{top}/preprocessing/midi/batch_midi2mtf.py", FAKE_MIDI2MTF)
        for name in extra:
            _add(tar, name, "x")
    return path


def test_commit_of_accepts_archive_and_directory_names() -> None:
    assert source.commit_of(f"clamp3-{COMMIT}.tar.gz") == COMMIT
    assert source.commit_of(f"clamp3-{COMMIT}") == COMMIT
    with pytest.raises(ValueError, match="clamp3-<40"):
        source.commit_of("clamp3-main.tar.gz")


def test_extract_archive_is_idempotent(tmp_path: Path) -> None:
    archive = make_archive(tmp_path)
    third_party = tmp_path / "third_party"
    first = source.extract_archive(archive, third_party)
    assert first == third_party / f"clamp3-{COMMIT}"
    assert (first / "code" / "config.py").is_file()
    assert source.extract_archive(archive, third_party) == first
    assert source.find_source(third_party) == first
    assert [p.name for p in third_party.iterdir()] == [first.name]


def test_extract_archive_refuses_foreign_directory(tmp_path: Path) -> None:
    archive = make_archive(tmp_path)
    third_party = tmp_path / "third_party"
    (third_party / f"clamp3-{COMMIT}").mkdir(parents=True)
    with pytest.raises(ValueError, match="nie pochodzi"):
        source.extract_archive(archive, third_party)


def test_extract_archive_rejects_wrong_top_directory(tmp_path: Path) -> None:
    archive = make_archive(tmp_path, top="other")
    third_party = tmp_path / "third_party"
    with pytest.raises(ValueError, match="jeden katalog"):
        source.extract_archive(archive, third_party)
    assert list(third_party.iterdir()) == []


def test_extract_archive_blocks_path_traversal(tmp_path: Path) -> None:
    archive = make_archive(tmp_path, extra=("../escape.txt",))
    with pytest.raises(tarfile.TarError):
        source.extract_archive(archive, tmp_path / "third_party")
    assert not (tmp_path / "escape.txt").exists()


def test_find_source_requires_setup(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="setup"):
        source.find_source(tmp_path / "missing")


def test_load_midi2mtf_uses_archive_module(tmp_path: Path) -> None:
    target = source.extract_archive(make_archive(tmp_path), tmp_path / "third_party")
    module = source.load_midi2mtf(target)
    assert module.load_midi("a.mid", True) == "ticks_per_beat 480\na.mid"
