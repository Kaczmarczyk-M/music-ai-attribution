"""Testy sprawdzenia gotowego przebiegu: manifest.json i model.pt o sha256 z manifestu."""

from __future__ import annotations

from pathlib import Path

import pytest

from partb import runs
from partb.fileio import file_sha256, write_json_atomic
from tests.helpers import PartbEnv


def _run(run_dir: Path, model: bytes = b"wagi") -> Path:
    run_dir.mkdir(parents=True)
    (run_dir / "model.pt").write_bytes(model)
    write_json_atomic(
        run_dir / "manifest.json", {"run_id": run_dir.name, "model_sha256": file_sha256(run_dir / "model.pt")}
    )
    return run_dir


def test_run_dir_from_arg_treats_plain_name_as_run_id(partb_env: PartbEnv, tmp_path: Path) -> None:
    assert runs.run_dir_from_arg("base") == partb_env.runs_dir.resolve() / "base"
    assert runs.run_dir_from_arg("x/base") == Path("x/base")
    assert runs.run_dir_from_arg(tmp_path / "base") == tmp_path / "base"


def test_verified_manifest_returns_manifest_of_matching_model(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "base")
    manifest = runs.verified_manifest(run_dir)
    assert manifest["run_id"] == "base"
    assert runs.model_matches(run_dir, manifest)


def test_verified_manifest_rejects_unfinished_or_changed_run(tmp_path: Path) -> None:
    half = tmp_path / "half"
    half.mkdir()
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        runs.verified_manifest(half)
    run_dir = _run(tmp_path / "base")
    (run_dir / "model.pt").write_bytes(b"inne wagi")
    with pytest.raises(ValueError, match="model_sha256"):
        runs.verified_manifest(run_dir)
    (run_dir / "model.pt").unlink()
    assert not runs.model_matches(run_dir, {"model_sha256": None})
    with pytest.raises(ValueError, match="model_sha256"):
        runs.verified_manifest(run_dir)
