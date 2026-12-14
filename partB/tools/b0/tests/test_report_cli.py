"""Raport b0.json i wiersz poleceń bez GPU i bez sieci."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from b0 import cli, report
from b0.settings import ARIA_TABLE1, DEFAULT, IDENTITY, method_by_name, projection_by_name


def _fake_run(method: str, projection: str, lds_mean: float) -> dict:
    return {
        "run": f"{method}_{projection}",
        "method": method,
        "projection": projection,
        "lds_mean": lds_mean,
        "lds_sem": 0.01,
        "lds_median": lds_mean,
        "n_test": 178,
        "n_nan": 0,
        "seconds_attribute": 1.0,
        "peak_gpu_mem_gib": 2.0,
        "settings": {"fixed_windows": False, "device": "cuda"},
        "versions": {"dattri": "0.3.0", "gpu": "RTX"},
    }


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    runs, bench = tmp_path / "runs", tmp_path / "bench"
    runs.mkdir()
    bench.mkdir()
    for run in (_fake_run("GradDot", "identity", 0.1), _fake_run("GradCos", "identity", 0.12)):
        (runs / f"{run['run']}.json").write_text(json.dumps(run), encoding="utf-8")
    (bench / "layout.json").write_text(json.dumps({"sha256": {"a": "b"}}), encoding="utf-8")
    return runs, bench


def test_report_compares_with_aria(tmp_path: Path) -> None:
    runs, bench = _write_inputs(tmp_path)
    out = tmp_path / "results" / "b0.json"
    result = report.write_report(runs, bench, out, ["uwaga"])
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == result
    rows = {row["run"]: row for row in saved["summary"]}
    assert rows["GradDot_identity"]["diff_vs_aria"] == pytest.approx(0.1 - ARIA_TABLE1["GradDot"])
    assert rows["GradCos_identity"]["aria_table1"] == ARIA_TABLE1["GradCos"]
    assert saved["notes"] == ["uwaga"] and saved["inputs"] == {"sha256": {"a": "b"}}
    assert saved["versions"] == {"dattri": "0.3.0"}
    assert saved["devices"]["GradDot_identity"] == "cuda, RTX"


def test_report_requires_runs(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    with pytest.raises(FileNotFoundError, match="brak wyników"):
        report.load_runs(tmp_path / "runs")


def test_cli_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs, bench = _write_inputs(tmp_path)
    out = tmp_path / "b0.json"
    code = cli.main(["report", "--runs", str(runs), "--bench", str(bench), "--out", str(out), "--note", "x"])
    assert code == 0 and out.is_file()
    assert "GradCos_identity: LDS 0.1200" in capsys.readouterr().out


def test_projection_kwargs_cover_dattri_defaults() -> None:
    """Każdy klucz DEFAULT_PROJECTOR_KWARGS z dattri jest podany jawnie, więc stan modułu nie przecieka."""
    expected_default = {"proj_dim": 512, "proj_max_batch_size": 32, "proj_seed": 0, "device": "cpu"}
    kwargs = DEFAULT.as_kwargs("cuda")
    assert {key: kwargs[key] for key in expected_default} == expected_default
    assert kwargs["proj_type"] == "normal"
    assert set(expected_default) <= set(IDENTITY.as_kwargs("cuda"))
    assert IDENTITY.as_kwargs("cuda")["proj_type"] == "identity"
    assert IDENTITY.as_kwargs("cuda")["device"] == "cuda"


def test_unknown_names_fail() -> None:
    with pytest.raises(ValueError, match="nieznana metoda"):
        method_by_name("TRAK")
    with pytest.raises(ValueError, match="nieznana projekcja"):
        projection_by_name("sjlt")
    with pytest.raises(SystemExit):
        cli.main(["run", "--bench", "x", "--out-dir", "y", "--method", "TRAK", "--projection", "identity"])
