"""Testy GradCos i GradDot na dokładnych gradientach: partb.analysis.gradients."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional

from partb.analysis import grad_core, gradients
from partb.evaluate import logp_per_piece
from partb.fileio import file_sha256
from partb.model import GPT
from tests.analysis.conftest import write_pieces_json
from tests.helpers import BOS_ID, PAD_ID, tiny_config, write_processed, write_tiny_config, write_tiny_model

VOCAB_SIZE = 40
BLOCK = 16


def _model(seed: int = 0) -> GPT:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = GPT(tiny_config().model, VOCAB_SIZE)
    return model.eval()


def _tokens(shape: tuple[int, int], seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.integers(3, VOCAB_SIZE, size=shape).astype(np.int64))


def _unit_windows(tokens: torch.Tensor) -> torch.Tensor:
    """Okna [U, K, T+1] jak w partb.dataset: BOS na początku, krok T."""
    bos = torch.full((tokens.shape[0], 1), BOS_ID, dtype=torch.long)
    sequences = torch.cat([bos, tokens], dim=1)
    per_unit = tokens.shape[1] // BLOCK
    return torch.stack([sequences[:, k * BLOCK : k * BLOCK + BLOCK + 1] for k in range(per_unit)], dim=1)


def _flat(loss: torch.Tensor, model: GPT) -> np.ndarray:
    grads = torch.autograd.grad(loss, list(model.parameters()))
    return torch.cat([g.reshape(-1) for g in grads]).double().numpy()


def _brute_piece(model: GPT, piece: torch.Tensor) -> np.ndarray:
    """Gradient -log p liczony token po tokenie z log_softmax, inną drogą niż moduł."""
    inputs = torch.cat([torch.tensor([BOS_ID]), piece[:-1]]).unsqueeze(0)
    logp = torch.log_softmax(model(inputs)[0], dim=-1)
    total = sum(logp[t, int(piece[t])] for t in range(piece.shape[0]))
    return _flat(-total, model)


def _brute_unit(model: GPT, windows: torch.Tensor) -> np.ndarray:
    """Suma gradientów osobnych okien, każde ze swoją stratą CE."""
    grads = [
        _flat(functional.cross_entropy(model(w[None, :-1])[0], w[1:], reduction="sum"), model)
        for w in windows
    ]
    return np.sum(grads, axis=0)


def _scores(model: GPT, pieces: torch.Tensor, units: torch.Tensor) -> grad_core.GradientScores:
    piece_grads = grad_core.piece_gradients(model, pieces, bos_id=BOS_ID)
    return grad_core.score_units(model, (piece_grads,), units)[0]


def test_scores_match_brute_force_autograd() -> None:
    model = _model()
    pieces = _tokens((3, BLOCK), seed=1)
    units = _unit_windows(_tokens((5, 2 * BLOCK), seed=2))
    result = _scores(model, pieces, units)
    piece_vecs = np.stack([_brute_piece(model, p) for p in pieces])
    unit_vecs = np.stack([_brute_unit(model, u) for u in units])
    dot = piece_vecs @ unit_vecs.T
    cos = dot / np.outer(np.linalg.norm(piece_vecs, axis=1), np.linalg.norm(unit_vecs, axis=1))
    assert result.dot.shape == (3, 5) and result.cosine.shape == (3, 5)
    np.testing.assert_allclose(result.dot, dot, rtol=1e-4, atol=1e-6 * np.abs(dot).max())
    np.testing.assert_allclose(result.cosine, cos, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(result.unit_norms, np.linalg.norm(unit_vecs, axis=1), rtol=1e-5)
    np.testing.assert_allclose(result.piece_norms, np.linalg.norm(piece_vecs, axis=1), rtol=1e-5)


def test_piece_loss_is_minus_logp_from_evaluate() -> None:
    model = _model()
    pieces = _tokens((4, BLOCK), seed=3)
    expected = -logp_per_piece(model, pieces, BOS_ID, 2, pad_id=PAD_ID)
    actual = [float(grad_core.piece_loss(model, piece, BOS_ID).detach()) for piece in pieces]
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_unit_loss_is_summed_window_cross_entropy() -> None:
    model = _model()
    windows = _unit_windows(_tokens((1, 3 * BLOCK), seed=4))[0]
    expected = sum(
        float(functional.cross_entropy(model(w[None, :-1])[0], w[1:], reduction="sum").detach())
        for w in windows
    )
    assert float(grad_core.unit_loss(model, windows).detach()) == pytest.approx(expected, rel=1e-6)


def test_cosine_in_bounds_and_identical_sequence_gives_one() -> None:
    model = _model()
    unit_tokens = _tokens((6, BLOCK), seed=5)
    pieces = torch.stack([unit_tokens[2], _tokens((1, BLOCK), seed=6)[0]])
    result = _scores(model, pieces, _unit_windows(unit_tokens))
    assert np.all(np.abs(result.cosine) <= 1.0 + 1e-6)
    assert result.cosine[0, 2] == pytest.approx(1.0, abs=1e-5)
    assert int(np.argmax(result.cosine[0])) == 2


def test_scores_are_deterministic() -> None:
    pieces = _tokens((2, BLOCK), seed=7)
    units = _unit_windows(_tokens((4, 2 * BLOCK), seed=8))
    first = _scores(_model(), pieces, units)
    second = _scores(_model(), pieces, units)
    assert np.array_equal(first.cosine, second.cosine)
    assert np.array_equal(first.dot, second.dot)


def test_scoring_leaves_model_mode_and_grads_untouched() -> None:
    model = _model().train()
    _scores(model, _tokens((1, BLOCK), seed=9), _unit_windows(_tokens((2, BLOCK), seed=10)))
    assert model.training
    assert all(p.grad is None for p in model.parameters())


def test_two_query_sets_match_separate_scoring() -> None:
    model = _model()
    units = _unit_windows(_tokens((4, 2 * BLOCK), seed=12))
    first = grad_core.piece_gradients(model, _tokens((2, BLOCK), seed=13), bos_id=BOS_ID)
    second = grad_core.piece_gradients(model, _tokens((3, BLOCK), seed=14), bos_id=BOS_ID)
    both = grad_core.score_units(model, (first, second), units)
    alone = grad_core.score_units(model, (first,), units)[0]
    assert np.array_equal(both[0].dot, alone.dot)
    assert both[1].cosine.shape == (3, 4)
    with pytest.raises(ValueError, match="liczb"):
        grad_core.score_units(model, (first[:, :5],), units)


def _write_run(root: Path) -> tuple[Path, str]:
    run_dir = root / "runs" / "base"
    run_dir.mkdir(parents=True)
    sha = write_tiny_model(run_dir / "model.pt", vocab_size=VOCAB_SIZE)
    (run_dir / "manifest.json").write_text(json.dumps({"run_id": "base", "model_sha256": sha}))
    return run_dir, sha


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    monkeypatch.setenv("PARTB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PARTB_RUNS_DIR", str(tmp_path / "runs"))
    write_processed(tmp_path / "data" / "processed", n_tokens=2 * BLOCK, vocab_size=VOCAB_SIZE)
    run_dir, _ = _write_run(tmp_path)
    generated = tmp_path / "data" / "interim" / "generated.npy"
    generated.parent.mkdir(parents=True)
    np.save(generated, _tokens((5, BLOCK), seed=11).numpy().astype(np.uint16))
    config = write_tiny_config(tmp_path / "tiny.toml")
    return {"run": run_dir, "generated": generated, "config": config, "out": tmp_path / "results" / "b1"}


def _argv(files: dict[str, Path], *extra: str) -> list[str]:
    return [
        "--run",
        str(files["run"]),
        "--generated",
        str(files["generated"]),
        "--config",
        str(files["config"]),
        "--out-dir",
        str(files["out"]),
        "--device",
        "cpu",
        "--top-k",
        "3",
        *extra,
    ]


def _write_pieces_json(files: dict[str, Path], n_select: int, seed: int = 3) -> tuple[Path, tuple[int, ...]]:
    path = files["out"] / "pieces.json"
    return path, write_pieces_json(path, files["generated"], n_select, seed)


def test_main_requires_pieces_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _setup(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError, match="make pieces"):
        gradients.main(_argv(files, "--pieces-json", str(tmp_path / "none.json"), "--n-pieces", "3"))
    assert not (files["out"] / "gradcos").exists()


def test_main_writes_both_methods_and_sanity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _setup(tmp_path, monkeypatch)
    pieces_json, indices = _write_pieces_json(files, 3)
    argv = _argv(files, "--pieces-json", str(pieces_json), "--n-pieces", "3", "--sanity-crops", "8")
    assert gradients.main(argv) == 0
    for method in ("gradcos", "graddot"):
        scores = np.load(files["out"] / method / "scores.npy")
        assert scores.shape == (3, 8) and scores.dtype == np.float32
        top = json.loads((files["out"] / method / "top20.json").read_text())
        assert top["method"] == method and top["pieces_sha256"] == file_sha256(pieces_json)
        assert [entry["piece"] for entry in top["pieces"]] == list(indices)
        meta = json.loads((files["out"] / method / "meta.json").read_text())
        assert meta["model_sha256"] == file_sha256(files["run"] / "model.pt")
        assert meta["indices"] == list(indices) and meta["seconds_total"] > 0
        assert meta["summary"]["hubs"]["n_lists"] == 3
    sanity = meta["sanity"]["gradcos"]
    assert sanity["crop_rows"] == list(range(8))
    assert len(sanity["self_ranks"]) == 8
    assert sanity["self_top1"] >= 6
    cos = np.load(files["out"] / "gradcos" / "scores.npy")
    assert np.all(np.abs(cos) <= 1.0 + 1e-6)


def test_main_reads_pieces_json_and_maps_unit_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _setup(tmp_path, monkeypatch)
    pieces_json, indices = _write_pieces_json(files, 2)
    assert gradients.main(_argv(files, "--pieces-json", str(pieces_json), "--n-pieces", "2")) == 0
    top = json.loads((files["out"] / "gradcos" / "top20.json").read_text())
    scores = np.load(files["out"] / "gradcos" / "scores.npy")
    assert [entry["piece"] for entry in top["pieces"]] == list(indices)
    unit_ids = gradients.train_unit_ids(tmp_path / "data" / "processed")
    best = int(np.argmax(scores[0]))
    assert top["pieces"][0]["unit_ids"][0] == unit_ids[best]
    assert unit_ids[0] == "1000"


def test_main_rejects_pieces_json_with_other_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _setup(tmp_path, monkeypatch)
    pieces_json, _ = _write_pieces_json(files, 2)
    record = json.loads(pieces_json.read_text())
    pieces_json.write_text(json.dumps({**record, "source_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="source_sha256"):
        gradients.main(_argv(files, "--pieces-json", str(pieces_json), "--n-pieces", "2"))


def test_load_selection_rejects_wrong_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _setup(tmp_path, monkeypatch)
    pieces_json, _ = _write_pieces_json(files, 3)
    with pytest.raises(ValueError, match="oczekiwano 2"):
        gradients.load_selection(pieces_json, files["generated"], n_pieces=2)


def test_main_rejects_model_with_wrong_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = _setup(tmp_path, monkeypatch)
    pieces_json, _ = _write_pieces_json(files, 2)
    (files["run"] / "manifest.json").write_text(json.dumps({"run_id": "base", "model_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="model_sha256"):
        gradients.main(_argv(files, "--pieces-json", str(pieces_json), "--n-pieces", "2"))
