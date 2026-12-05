"""Testy zapisu log p z opisem pochodzenia i bezpiecznego odczytu do analizy."""

from pathlib import Path

import numpy as np
import pytest
import torch

from partb import logp_store
from partb.evaluate import logp_per_piece
from partb.fileio import file_sha256, write_json_atomic
from partb.model import load_gpt
from tests.helpers import BOS_ID, tiny_config, write_tiny_model

CFG = tiny_config()


def _run_dir(tmp_path: Path, seed: int = 0) -> Path:
    run_dir = tmp_path / f"run{seed}"
    run_dir.mkdir()
    model_sha = write_tiny_model(run_dir / "model.pt", seed=seed)
    write_json_atomic(run_dir / "manifest.json", {"model_sha256": model_sha})
    return run_dir


def _pieces(path: Path, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    np.save(path, rng.integers(3, 40, size=(5, 16)).astype(np.uint16))
    return path


def _ensure(run_dir: Path, pieces: Path, batch_size: int = 2) -> tuple[logp_store.LogpRecord, bool]:
    return logp_store.ensure_logp(
        run_dir, CFG.model, pieces, bos_id=BOS_ID, batch_size=batch_size, device=torch.device("cpu")
    )


def test_ensure_logp_names_file_by_pieces_hash_and_writes_record(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    pieces = _pieces(tmp_path / "gen.npy", seed=1)
    record, computed = _ensure(run_dir, pieces)
    assert computed
    pieces_sha = file_sha256(pieces)
    assert record.path == run_dir / f"logp_{pieces_sha[:12]}.npy"
    assert logp_store.record_path(record.path).is_file()
    assert record.pieces_sha256 == pieces_sha
    assert record.model_sha256 == file_sha256(run_dir / "model.pt")
    assert record.logp_sha256 == file_sha256(record.path)
    assert record.batch_size == 2 and record.device == "cpu"
    model = load_gpt(run_dir / "model.pt", CFG.model, torch.device("cpu"))
    tokens = torch.from_numpy(np.load(pieces).astype(np.int64))
    expected = logp_per_piece(model, tokens, BOS_ID, 2)
    np.testing.assert_array_equal(logp_store.load_logp(run_dir, pieces), expected)


def test_ensure_logp_reuses_valid_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = _run_dir(tmp_path)
    pieces = _pieces(tmp_path / "gen.npy", seed=1)
    first, _ = _ensure(run_dir, pieces)

    def must_not_compute(*args: object, **kwargs: object) -> None:
        raise AssertionError("ważny wynik log p nie powinien być liczony ponownie")

    monkeypatch.setattr(logp_store, "logp_for_run", must_not_compute)
    again, computed = _ensure(run_dir, pieces)
    assert not computed and again == first


def test_ensure_logp_recomputes_damaged_or_other_batch(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    pieces = _pieces(tmp_path / "gen.npy", seed=1)
    record, _ = _ensure(run_dir, pieces)
    np.save(record.path, np.zeros(5))
    fixed, computed = _ensure(run_dir, pieces)
    assert computed and fixed.logp_sha256 == file_sha256(fixed.path)
    other_batch, computed = _ensure(run_dir, pieces, batch_size=5)
    assert computed and other_batch.batch_size == 5


def test_different_pieces_get_separate_files(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    first = _pieces(tmp_path / "a.npy", seed=1)
    second = _pieces(tmp_path / "b.npy", seed=2)
    a, _ = _ensure(run_dir, first)
    b, _ = _ensure(run_dir, second)
    assert a.path != b.path
    assert not np.array_equal(logp_store.load_logp(run_dir, first), logp_store.load_logp(run_dir, second))


def test_load_logp_rejects_missing_or_stale_results(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    pieces = _pieces(tmp_path / "gen.npy", seed=1)
    with pytest.raises(ValueError, match="brak wyniku log p"):
        logp_store.load_logp(run_dir, pieces)
    record, _ = _ensure(run_dir, pieces)
    np.save(record.path, np.zeros(5))
    with pytest.raises(ValueError, match="logp_sha256"):
        logp_store.load_logp(run_dir, pieces)
    _ensure(run_dir, pieces)
    write_json_atomic(run_dir / "manifest.json", {"model_sha256": "0" * 64})
    with pytest.raises(ValueError, match="model_sha256"):
        logp_store.load_logp(run_dir, pieces)


def test_explicit_output_gets_record_next_to_it(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    pieces = _pieces(tmp_path / "gen.npy", seed=1)
    out = tmp_path / "custom.npy"
    record = logp_store.compute_logp(
        run_dir, CFG.model, pieces, out, bos_id=BOS_ID, batch_size=1, device=torch.device("cpu")
    )
    assert record.path == out
    assert logp_store.read_record(out) == record
    assert logp_store.read_record(tmp_path / "none.npy") is None
