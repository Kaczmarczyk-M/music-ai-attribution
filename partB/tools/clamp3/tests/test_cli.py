"""CLI narzędzia: lista plików, setup i błędy bez śladu stosu."""

from __future__ import annotations

from pathlib import Path

import pytest

from clamp3_tool import cli
from tests.test_source import COMMIT, make_archive


def test_read_list_skips_blank_lines(tmp_path: Path) -> None:
    midi = tmp_path / "a.mid"
    midi.write_bytes(b"MThd")
    listing = tmp_path / "list.txt"
    listing.write_text(f"{midi}\n\n", encoding="utf-8")
    assert cli.read_list(listing) == [midi]


def test_read_list_reports_missing_file(tmp_path: Path) -> None:
    listing = tmp_path / "list.txt"
    listing.write_text(f"{tmp_path / 'none.mid'}\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="none.mid"):
        cli.read_list(listing)


def test_read_list_rejects_empty_list(tmp_path: Path) -> None:
    listing = tmp_path / "list.txt"
    listing.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pusta"):
        cli.read_list(listing)


def test_setup_and_mtf_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    archive = make_archive(tmp_path)
    third_party = tmp_path / "tp"
    assert cli.main(["--third-party", str(third_party), "setup", "--archive", str(archive)]) == 0
    assert capsys.readouterr().out.strip().endswith(f"clamp3-{COMMIT}")
    midi = tmp_path / "song.mid"
    midi.write_bytes(b"MThd")
    listing = tmp_path / "list.txt"
    listing.write_text(f"{midi}\n", encoding="utf-8")
    out = tmp_path / "mtf"
    args = ["--third-party", str(third_party), "mtf", "--list", str(listing), "--output-dir", str(out)]
    assert cli.main(args) == 0
    assert (out / "song.mtf").read_text(encoding="utf-8") == f"ticks_per_beat 480\n{midi}"


def test_error_returns_one_with_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["--third-party", str(tmp_path), "setup", "--archive", str(tmp_path / "x.tar.gz")])
    assert code == 1
    assert "brak archiwum" in capsys.readouterr().err
