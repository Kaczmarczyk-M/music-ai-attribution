"""Testy CLI danych: download, prepare, stats i przekazanie z python -m partb."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from partb import __main__ as core_main
from partb.data import cli
from tests.data.conftest import DataEnv
from tests.data.helpers import small_settings_dict, write_settings


def test_help_lists_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert all(command in out for command in ("download", "prepare", "stats"))


def test_download_list(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["download", "--list"]) == 0
    out = capsys.readouterr().out
    assert "lakh_clean_midi" in out and "CC BY 4.0" in out
    lines = {line.split()[0]: line for line in out.splitlines() if line.strip()}
    assert "223.4 MiB" in lines["lakh_clean_midi"]
    assert " MB " not in out
    assert "CC BY-NC-SA 4.0" in lines["dattri_generated_music"]


def test_download_only_passes_names(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = []

    def fake_download_all(names: Sequence[str] | None) -> tuple[Path, ...]:
        seen.append(names)
        return (Path("raw/lakh/clean_midi.tar.gz"),)

    monkeypatch.setattr(cli, "download_all", fake_download_all)
    assert cli.main(["download", "--only", "lakh_clean_midi"]) == 0
    assert seen == [("lakh_clean_midi",)]
    assert "clean_midi.tar.gz" in capsys.readouterr().out


def test_unknown_download_name_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["download", "--only", "nie_ma_takiego"]) == 1
    assert "Błąd" in capsys.readouterr().err


def test_workers_must_be_positive() -> None:
    with pytest.raises(SystemExit):
        cli.main(["prepare", "--workers", "0"])


def test_stats_then_prepare(lakh_env: DataEnv, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = write_settings(tmp_path / "data.toml", small_settings_dict())
    assert cli.main(["stats", "--config", str(config), "--workers", "1"]) == 0
    assert "4096" in capsys.readouterr().out
    assert cli.main(["prepare", "--config", str(config), "--workers", "1"]) == 0
    assert "train 3" in capsys.readouterr().out
    assert (lakh_env.processed_dir / "manifest.json").exists()
    assert cli.main(["prepare", "--config", str(config), "--workers", "1"]) == 1
    assert "--force" in capsys.readouterr().err
    assert cli.main(["prepare", "--config", str(config), "--workers", "1", "--force"]) == 0


def test_core_entry_point_forwards_data_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert core_main.main(["download", "--list"]) == 0
    assert "lakh_clean_midi" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["-v", "download", "--list"],
        ["download", "-v", "--list"],
        ["download", "--list", "--verbose"],
        ["prepare", "-v"],
        ["stats", "-v", "--workers", "2"],
    ],
)
def test_verbose_flag_before_or_after_command(argv: list[str]) -> None:
    assert cli.build_parser().parse_args(argv).verbose is True


@pytest.mark.parametrize("argv", [["download", "--list"], ["prepare"], ["stats"]])
def test_verbose_is_off_by_default(argv: list[str]) -> None:
    assert cli.build_parser().parse_args(argv).verbose is False


def test_verbose_after_command_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["download", "--list", "-v"]) == 0
    assert "lakh_clean_midi" in capsys.readouterr().out
