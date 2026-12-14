"""Testy bezpiecznego rozpakowania clean_midi i skanowania plików."""

from __future__ import annotations

import hashlib
import io
import tarfile
import unicodedata
from pathlib import Path

import pytest

from partb.data import lakh
from tests.data.helpers import add_link, make_tar_gz


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _archive_with_member(path: Path, name: str, payload: bytes = b"x") -> Path:
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return path


def _extract(archive: Path, dest: Path) -> Path:
    return lakh.safe_extract(archive, dest, archive_sha256=_sha(archive.read_bytes()))


def test_extracts_and_writes_marker(tmp_path: Path) -> None:
    archive = make_tar_gz(tmp_path / "a.tar.gz", {"Artist/Song.mid": b"abc", "Artist/Other.mid": b"def"})
    dest = _extract(archive, tmp_path / "out")
    assert (dest / "clean_midi" / "Artist" / "Song.mid").read_bytes() == b"abc"
    marker = lakh.read_marker(dest)
    assert marker is not None
    assert marker["archive_sha256"] == _sha(archive.read_bytes())
    assert marker["files"]["clean_midi/Artist/Song.mid"] == _sha(b"abc")
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out")]


def test_second_extraction_is_skipped(tmp_path: Path) -> None:
    archive = make_tar_gz(tmp_path / "a.tar.gz", {"Artist/Song.mid": b"abc"})
    dest = _extract(archive, tmp_path / "out")
    song = dest / "clean_midi" / "Artist" / "Song.mid"
    before = song.stat().st_mtime_ns
    assert _extract(archive, tmp_path / "out") == dest
    assert song.stat().st_mtime_ns == before


def test_marker_from_other_archive_is_an_error(tmp_path: Path) -> None:
    first = make_tar_gz(tmp_path / "a.tar.gz", {"Artist/Song.mid": b"abc"})
    second = make_tar_gz(tmp_path / "b.tar.gz", {"Artist/Song.mid": b"zzz"})
    dest = _extract(first, tmp_path / "out")
    with pytest.raises(ValueError, match="innego archiwum"):
        _extract(second, dest)


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
def test_interrupted_extraction_removes_tmp_and_reraises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    archive = make_tar_gz(tmp_path / "a.tar.gz", {"Artist/Song.mid": b"abc"})
    original = lakh._extract_into

    def interrupted(archive_path: Path, tmp: Path, archive_sha256: str) -> None:
        original(archive_path, tmp, archive_sha256)
        raise error("przerwane")

    monkeypatch.setattr(lakh, "_extract_into", interrupted)
    with pytest.raises(error, match="przerwane"):
        _extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out")]


def test_failed_cleanup_is_logged_and_original_error_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    archive = make_tar_gz(tmp_path / "a.tar.gz", {"Artist/Song.mid": b"abc"})

    def interrupted(_archive: Path, tmp: Path, _sha256: str) -> None:
        (tmp / "partial.mid").write_bytes(b"x")
        raise KeyboardInterrupt("przerwane")

    def failing_unlink(path: str, *args: object, **kwargs: object) -> None:
        raise PermissionError(path)

    monkeypatch.setattr(lakh, "_extract_into", interrupted)
    monkeypatch.setattr(lakh.os, "unlink", failing_unlink)
    with pytest.raises(KeyboardInterrupt):
        _extract(archive, tmp_path / "out")
    assert "nie udało się usunąć" in caplog.text


def test_existing_directory_without_marker_is_an_error(tmp_path: Path) -> None:
    archive = make_tar_gz(tmp_path / "a.tar.gz", {"Artist/Song.mid": b"abc"})
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="znacznika"):
        _extract(archive, tmp_path / "out")


@pytest.mark.parametrize("name", ["/abs/evil.mid", "../evil.mid", "clean_midi/../../evil.mid", "a/./../../x"])
def test_rejects_paths_outside(tmp_path: Path, name: str) -> None:
    archive = _archive_with_member(tmp_path / "bad.tar.gz", name)
    with pytest.raises(lakh.UnsafeArchiveError):
        _extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "evil.mid").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.tar.gz"]


@pytest.mark.parametrize(
    ("name", "target", "hard"),
    [
        ("clean_midi/link", "../../outside", False),
        ("clean_midi/link", "/etc/passwd", False),
        ("clean_midi/hard", "../outside", True),
    ],
)
def test_rejects_links_pointing_outside(tmp_path: Path, name: str, target: str, hard: bool) -> None:
    archive = add_link(tmp_path / "bad.tar.gz", name, target, hard=hard)
    with pytest.raises(lakh.UnsafeArchiveError, match="link"):
        _extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_rejects_device_members(tmp_path: Path) -> None:
    path = tmp_path / "dev.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo("clean_midi/fifo")
        info.type = tarfile.FIFOTYPE
        tar.addfile(info)
    with pytest.raises(lakh.UnsafeArchiveError, match="typ"):
        _extract(path, tmp_path / "out")


def test_check_member_accepts_link_inside(tmp_path: Path) -> None:
    info = tarfile.TarInfo("clean_midi/Artist/link.mid")
    info.type = tarfile.SYMTYPE
    info.linkname = "Song.mid"
    lakh.check_member(info, tmp_path)


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("Stevens Shakin ", "stevens shakin"),
        ("The  Mamas &  The Papas", "the mamas & the papas"),
        ("VIVO Per Lei", "vivo per lei"),
        (unicodedata.normalize("NFD", "Café"), "café"),
    ],
)
def test_normalize_key(text: str, key: str) -> None:
    assert lakh.normalize_key(text) == key


@pytest.mark.parametrize(
    ("stem", "others", "base"),
    [
        ("Eleanor Rigby.1", {"Eleanor Rigby"}, "Eleanor Rigby"),
        ("Eleanor Rigby.12", {"Eleanor Rigby"}, "Eleanor Rigby"),
        ("Vivo per lei.1", {"Vivo Per Lei"}, "Vivo per lei"),
        ("Etude Nr.12", set(), "Etude Nr.12"),
        ("Etude Nr.12.1", {"Etude Nr.12"}, "Etude Nr.12"),
        ("Lonely.1", set(), "Lonely.1"),
        ("Song", set(), "Song"),
    ],
)
def test_duplicate_suffix_rule(stem: str, others: set[str], base: str) -> None:
    plain = {lakh.normalize_key(s) for s in {stem, *others}}
    assert lakh.strip_duplicate_suffix(stem, plain) == base


def _tree(root: Path, files: dict[str, bytes]) -> Path:
    for relpath, payload in files.items():
        path = root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return root


def test_scan_builds_records_and_groups(tmp_path: Path) -> None:
    root = _tree(
        tmp_path / "clean_midi",
        {
            "The Beatles/Eleanor Rigby.mid": b"1",
            "The Beatles/Eleanor Rigby.1.mid": b"2",
            "The Beatles/Help.MID": b"3",
            "Chopin/Etude Nr.12.mid": b"4",
            "Chopin/Etude Nr.12.1.mid": b"5",
            "Stevens Shakin /You Drive Me Crazy.mid": b"6",
            "Queen/temp2.wav": b"7",
            "out.txt": b"8",
        },
    )
    result = lakh.scan(root, (".mid",))
    by_path = {f.relpath: f for f in result.files}
    assert [f.relpath for f in result.files] == sorted(by_path)
    rigby = by_path["The Beatles/Eleanor Rigby.1.mid"]
    assert (rigby.artist, rigby.title, rigby.group_key) == (
        "The Beatles",
        "Eleanor Rigby",
        "the beatles/eleanor rigby",
    )
    assert rigby.sha256 == _sha(b"2") and rigby.size_bytes == 1
    assert by_path["The Beatles/Eleanor Rigby.mid"].group_key == rigby.group_key
    assert by_path["The Beatles/Help.MID"].title == "Help"
    assert by_path["Chopin/Etude Nr.12.1.mid"].group_key == "chopin/etude nr.12"
    assert by_path["Chopin/Etude Nr.12.mid"].group_key == "chopin/etude nr.12"
    shakin = by_path["Stevens Shakin /You Drive Me Crazy.mid"]
    assert (shakin.artist, shakin.group_key) == ("Stevens Shakin", "stevens shakin/you drive me crazy")
    skipped = {s.relpath: s.reason for s in result.skipped}
    assert set(skipped) == {"Queen/temp2.wav", "out.txt"}
    assert "rozszerzenie" in skipped["Queen/temp2.wav"]
    assert "artysty" in skipped["out.txt"]


def test_scan_keeps_empty_midi_for_later_stages(tmp_path: Path) -> None:
    root = _tree(tmp_path / "clean_midi", {"A/empty.mid": b"", "A/ok.mid": b"x"})
    result = lakh.scan(root, (".mid",))
    assert [f.relpath for f in result.files] == ["A/empty.mid", "A/ok.mid"]
    assert result.skipped == ()


def test_verify_scan_against_marker(tmp_path: Path) -> None:
    archive = make_tar_gz(tmp_path / "a.tar.gz", {"A/Song.mid": b"abc", "out.txt": b"log"})
    dest = _extract(archive, tmp_path / "out")
    marker = lakh.read_marker(dest)
    assert marker is not None
    result = lakh.scan(dest / "clean_midi", (".mid",))
    lakh.verify_against_marker(result, marker, "clean_midi")
    song = dest / "clean_midi" / "A" / "Song.mid"
    song.chmod(0o644)
    song.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Song.mid"):
        lakh.verify_against_marker(lakh.scan(dest / "clean_midi", (".mid",)), marker, "clean_midi")
    (dest / "clean_midi" / "A" / "New.mid").write_bytes(b"new")
    with pytest.raises(ValueError, match="New.mid"):
        lakh.verify_against_marker(lakh.scan(dest / "clean_midi", (".mid",)), marker, "clean_midi")
