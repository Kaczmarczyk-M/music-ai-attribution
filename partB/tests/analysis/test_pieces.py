"""Testy wyboru 30 utworów do B1 i pliku results/b1/pieces.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from partb.analysis import pieces
from partb.fileio import file_sha256
from tests.helpers import write_tiny_config

N_GENERATED = 100
LENGTH = 16


def _generated(path: Path, n: int = N_GENERATED, length: int = LENGTH) -> Path:
    rng = np.random.default_rng(3)
    np.save(path, rng.integers(3, 40, size=(n, length)).astype(np.uint16))
    return path


def test_select_indices_is_seeded_permutation_prefix() -> None:
    expected = np.random.default_rng(11).permutation(100)[:30].tolist()
    assert pieces.select_indices(100, 30, seed=11) == tuple(expected)
    assert len(set(pieces.select_indices(100, 30, seed=11))) == 30
    assert pieces.select_indices(100, 30, seed=12) != pieces.select_indices(100, 30, seed=11)


def test_select_indices_rejects_bad_counts() -> None:
    with pytest.raises(ValueError, match="n_select"):
        pieces.select_indices(10, 11, seed=0)
    with pytest.raises(ValueError, match="n_select"):
        pieces.select_indices(10, 0, seed=0)


def test_build_record_has_shared_format(tmp_path: Path) -> None:
    generated = _generated(tmp_path / "generated.npy")
    record = pieces.build_record(generated, n_generated=100, length=16, n_select=30, seed=5)
    assert set(record) == {"seed", "source", "source_sha256", "indices"}
    assert record["seed"] == 5
    assert record["source"] == pieces.DEFAULT_SOURCE
    assert record["source_sha256"] == file_sha256(generated)
    assert record["indices"] == list(pieces.select_indices(100, 30, seed=5))
    assert all(isinstance(index, int) for index in record["indices"])


def test_build_record_checks_shape(tmp_path: Path) -> None:
    generated = _generated(tmp_path / "generated.npy", n=50)
    with pytest.raises(ValueError, match=r"\[100, 16\]"):
        pieces.build_record(generated, n_generated=100, length=16, n_select=30, seed=5)


def test_build_record_checks_sidecar_hash(tmp_path: Path) -> None:
    generated = _generated(tmp_path / "generated.npy")
    sidecar = tmp_path / "generated.json"
    sidecar.write_text(json.dumps({"pieces_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="pieces_sha256"):
        pieces.build_record(generated, n_generated=100, length=16, n_select=30, seed=5)
    sidecar.write_text(json.dumps({"pieces_sha256": file_sha256(generated)}), encoding="utf-8")
    assert pieces.build_record(generated, n_generated=100, length=16, n_select=30, seed=5)["seed"] == 5


def test_write_record_refuses_different_content(tmp_path: Path) -> None:
    out = tmp_path / "b1" / "pieces.json"
    record = {"seed": 1, "source": "x", "source_sha256": "a" * 64, "indices": [3, 1]}
    assert pieces.write_record(record, out) is True
    assert pieces.write_record(dict(record), out) is False
    with pytest.raises(FileExistsError, match="inną treść"):
        pieces.write_record({**record, "indices": [1, 3]}, out)
    assert json.loads(out.read_text(encoding="utf-8")) == record


def test_load_selection_validates(tmp_path: Path) -> None:
    out = tmp_path / "pieces.json"
    record = {"seed": 1, "source": "x", "source_sha256": "a" * 64, "indices": [3, 1]}
    pieces.write_record(record, out)
    selection = pieces.load_selection(out)
    assert selection.indices == (3, 1)
    assert selection.file_sha256 == file_sha256(out)
    out.write_text(json.dumps({**record, "indices": [3, 3]}), encoding="utf-8")
    with pytest.raises(ValueError, match="powtórzone"):
        pieces.load_selection(out)
    out.write_text(json.dumps({"seed": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="pola"):
        pieces.load_selection(out)


def test_main_writes_file_from_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = write_tiny_config(tmp_path / "experiment.toml")
    generated = _generated(tmp_path / "generated.npy")
    out = tmp_path / "pieces.json"
    argv = ["--generated", str(generated), "--out", str(out), "--config", str(config)]
    assert pieces.main(argv) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["seed"] == 20261204
    assert len(record["indices"]) == 30
    assert pieces.main(argv) == 0
    assert "bez zmian" in capsys.readouterr().out


def test_main_reports_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = write_tiny_config(tmp_path / "experiment.toml")
    argv = ["--generated", str(tmp_path / "missing.npy"), "--out", str(tmp_path / "p.json")]
    assert pieces.main([*argv, "--config", str(config)]) == 1
    assert "Błąd" in capsys.readouterr().err


def _written(tmp_path: Path, seed: int = 5) -> tuple[Path, Path]:
    generated = _generated(tmp_path / "generated.npy")
    record = pieces.build_record(generated, n_generated=100, length=16, n_select=30, seed=seed)
    out = tmp_path / "pieces.json"
    pieces.write_record(record, out)
    return generated, out


def test_load_verified_selection_accepts_seeded_prefix(tmp_path: Path) -> None:
    generated, out = _written(tmp_path)
    selection = pieces.load_verified_selection(out, generated)
    assert selection.indices == pieces.select_indices(100, 30, seed=5)


def test_load_verified_selection_requires_file(tmp_path: Path) -> None:
    generated = _generated(tmp_path / "generated.npy")
    with pytest.raises(FileNotFoundError, match="make pieces"):
        pieces.load_verified_selection(tmp_path / "missing.json", generated)


def test_load_verified_selection_rejects_other_source(tmp_path: Path) -> None:
    _, out = _written(tmp_path)
    other = tmp_path / "other.npy"
    np.save(other, np.ones((100, 16), dtype=np.uint16))
    with pytest.raises(ValueError, match="source_sha256"):
        pieces.load_verified_selection(out, other)


def test_load_verified_selection_rejects_indices_not_from_seed(tmp_path: Path) -> None:
    generated, out = _written(tmp_path)
    record = json.loads(out.read_text(encoding="utf-8"))
    swapped = [record["indices"][1], record["indices"][0], *record["indices"][2:]]
    out.write_text(json.dumps({**record, "indices": swapped}), encoding="utf-8")
    with pytest.raises(ValueError, match="permutacji"):
        pieces.load_verified_selection(out, generated)


def test_bootstrap_stream_differs_from_selection_stream() -> None:
    first = pieces.bootstrap_rng(5).integers(0, 1 << 30, size=8)
    assert not np.array_equal(first, np.random.default_rng(5).integers(0, 1 << 30, size=8))
    assert np.array_equal(first, pieces.bootstrap_rng(5).integers(0, 1 << 30, size=8))
