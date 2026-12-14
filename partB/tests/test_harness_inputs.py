"""Testy sprawdzeń przed treningiem: dane processed, utwory do log p i log p gotowego przebiegu."""

from pathlib import Path

import numpy as np
import pytest

from partb import harness, logp_store
from partb.config import Config, load_config
from tests.helpers import PartbEnv, SyntheticProcessed, write_tiny_config
from tests.test_harness import FakeRunner, _pieces_file, _spec, _write_queue


def test_queue_before_prepare_stops_without_creating_runs(partb_env: PartbEnv, tmp_path: Path) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    runner = FakeRunner(config_path)
    queue = _write_queue(tmp_path / "q.json", [_spec("base")])
    with pytest.raises(FileNotFoundError, match="make prepare"):
        harness.run_queue(queue, config_path=config_path, runner=runner)
    assert runner.calls == []
    assert not (partb_env.runs_dir / "base").exists()


def test_execute_run_before_prepare_does_not_create_run_dir(partb_env: PartbEnv, tmp_path: Path) -> None:
    cfg = load_config(write_tiny_config(tmp_path / "tiny.toml"))
    with pytest.raises(FileNotFoundError, match="make prepare"):
        harness.execute_run(_spec("base"), cfg, device="cpu")
    assert not (partb_env.runs_dir / "base").exists()


def _bad_pieces(path: Path, kind: str) -> Path:
    pieces = np.full((2, 16), 5, dtype=np.uint16)
    if kind == "bos":
        pieces[0, 0] = 1
    elif kind == "pad":
        pieces[1, 3] = 0
    elif kind == "vocab":
        pieces[0, 2] = 40
    elif kind == "length":
        pieces = np.full((2, 15), 5, dtype=np.uint16)
    elif kind == "bos_prefix":
        pieces = np.concatenate([np.ones((2, 1), dtype=np.uint16), np.full((2, 16), 5, dtype=np.uint16)], 1)
    np.save(path, pieces)
    return path


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("bos", "BOS"),
        ("pad", "PAD"),
        ("vocab", "słownik"),
        ("length", "gen_length"),
        ("bos_prefix", "block_size|gen_length|BOS"),
    ],
)
def test_queue_checks_pieces_before_training(
    processed: SyntheticProcessed, tmp_path: Path, kind: str, message: str
) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    runner = FakeRunner(config_path)
    pieces = _bad_pieces(tmp_path / "gen.npy", kind)
    queue = _write_queue(tmp_path / "q.json", [_spec("base")])
    with pytest.raises(ValueError, match=message):
        harness.run_queue(queue, config_path=config_path, pieces=pieces, runner=runner)
    assert runner.calls == []
    cfg = load_config(config_path)
    with pytest.raises(ValueError, match=message):
        harness.execute_run(_spec("single"), cfg, device="cpu", pieces=pieces)
    assert not (harness.paths.runs_dir() / "single").exists()


def test_execute_run_on_finished_run_computes_missing_logp(
    processed: SyntheticProcessed, tmp_path: Path
) -> None:
    cfg = load_config(write_tiny_config(tmp_path / "tiny.toml"))
    harness.execute_run(_spec("base"), cfg, device="cpu")
    pieces = _pieces_file(tmp_path / "gen.npy", seed=3)
    harness.execute_run(_spec("base"), cfg, device="cpu", pieces=pieces)
    run_dir = harness.paths.runs_dir() / "base"
    assert logp_store.load_logp(run_dir, pieces).shape == (4,)


def test_seed_override_and_removed_are_decided_in_hashed_training_code(
    processed: SyntheticProcessed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """harness nie wchodzi do code_sha256, więc przekazuje specyfikację bez przeróbek do train_run."""
    cfg = load_config(write_tiny_config(tmp_path / "tiny.toml"))
    seen: list[tuple[Config, int, tuple[int, ...]]] = []

    def fake_train_run(run_cfg: Config, data: object, *, seed: int, removed: tuple[int, ...], **kw: object):
        seen.append((run_cfg, seed, removed))
        raise RuntimeError("stop")

    monkeypatch.setattr(harness, "train_run", fake_train_run)
    removed = (processed.unit_ids["train"][0], processed.unit_ids["train"][3])
    with pytest.raises(RuntimeError, match="stop"):
        harness.execute_run(_spec("s7", seed=7, removed=removed), cfg, device="cpu")
    assert seen == [(cfg, 7, removed)]
