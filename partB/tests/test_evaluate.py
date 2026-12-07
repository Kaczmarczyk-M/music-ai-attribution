"""Testy log p utworów."""

from pathlib import Path

import numpy as np
import pytest
import torch

from partb import evaluate
from partb.config import ModelConfig
from partb.model import GPT

CFG = ModelConfig(d_model=16, n_layer=2, n_head=2, block_size=8, dropout=0.0, tie_embeddings=True)
VOCAB_SIZE = 30
PAD = 0
BOS = 1


def _model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(CFG, VOCAB_SIZE)


def _pieces(n: int = 5, length: int = 8, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(3, VOCAB_SIZE, (n, length), generator=generator)


def _manual_logp(model: GPT, piece: torch.Tensor) -> float:
    """Osobne przejście dla każdego prefiksu: nie polega na masce przyczynowej ani przesunięciu."""
    total = 0.0
    model.eval()
    with torch.no_grad():
        for t in range(piece.shape[0]):
            context = torch.cat([torch.tensor([BOS]), piece[:t]]).unsqueeze(0)
            logits = model(context)[0, -1].double()
            total += torch.log_softmax(logits, dim=-1)[piece[t]].item()
    return total


def test_logp_equals_manual_computation() -> None:
    model = _model()
    pieces = _pieces()
    got = evaluate.logp_per_piece(model, pieces, bos_id=BOS, pad_id=PAD, batch_size=2)
    assert got.dtype == np.float64
    assert got.shape == (5,)
    expected = [_manual_logp(model, piece) for piece in pieces]
    np.testing.assert_allclose(got, expected, rtol=1e-5)
    assert np.all(got < 0)


def test_logp_of_shorter_pieces_matches_manual() -> None:
    model = _model(3)
    pieces = _pieces(n=3, length=5)
    got = evaluate.logp_per_piece(model, pieces, bos_id=BOS, pad_id=PAD, batch_size=3)
    np.testing.assert_allclose(got, [_manual_logp(model, piece) for piece in pieces], rtol=1e-5)


def test_batch_size_does_not_change_the_result() -> None:
    model = _model()
    pieces = _pieces(n=7)
    single = evaluate.logp_per_piece(model, pieces, bos_id=BOS, pad_id=PAD, batch_size=1)
    batched = evaluate.logp_per_piece(model, pieces, bos_id=BOS, pad_id=PAD, batch_size=4)
    np.testing.assert_allclose(single, batched, rtol=1e-6)


def test_pieces_longer_than_block_size_raise() -> None:
    with pytest.raises(ValueError, match="block_size"):
        evaluate.logp_per_piece(_model(), _pieces(length=9), bos_id=BOS, pad_id=PAD, batch_size=2)


@pytest.mark.parametrize(
    ("pieces", "bos_id", "batch_size", "message"),
    [
        (torch.randint(3, 30, (8,)), BOS, 2, "N, L"),
        (torch.full((2, 4), VOCAB_SIZE), BOS, 2, "słownik"),
        (torch.full((2, 4), -1), BOS, 2, "słownik"),
        (torch.zeros((2, 4)), BOS, 2, "całkowit"),
        (torch.randint(3, 30, (2, 4)), VOCAB_SIZE, 2, "bos_id"),
        (torch.randint(3, 30, (2, 4)), BOS, 0, "batch_size"),
    ],
)
def test_invalid_input_raises(pieces: torch.Tensor, bos_id: int, batch_size: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate.logp_per_piece(_model(), pieces, bos_id=bos_id, pad_id=PAD, batch_size=batch_size)


@pytest.mark.parametrize(("token", "name"), [(BOS, "BOS"), (PAD, "PAD")])
def test_pieces_with_bos_or_pad_raise(token: int, name: str) -> None:
    pieces = _pieces(n=3, length=8)
    pieces[1, 0] = token
    with pytest.raises(ValueError, match=name):
        evaluate.logp_per_piece(_model(), pieces, bos_id=BOS, pad_id=PAD, batch_size=2)


def test_validate_pieces_checks_vocab_and_length() -> None:
    good = _pieces(n=2, length=8)
    evaluate.validate_pieces(good, vocab_size=VOCAB_SIZE, bos_id=BOS, pad_id=PAD, max_length=8)
    cases = [
        (good, 7, "max_length|przekracza"),
        (torch.full((2, 4), VOCAB_SIZE), 8, "słownik"),
        (torch.full((2, 4), BOS), 8, "BOS"),
        (torch.full((2, 4), PAD), 8, "PAD"),
    ]
    for pieces, max_length, message in cases:
        with pytest.raises(ValueError, match=message):
            evaluate.validate_pieces(
                pieces, vocab_size=VOCAB_SIZE, bos_id=BOS, pad_id=PAD, max_length=max_length
            )


def test_logp_runs_in_eval_mode_without_grad_and_restores_mode() -> None:
    model = _model()
    model.train()
    seen: list[tuple[bool, bool]] = []
    model.register_forward_hook(lambda module, args, out: seen.append((module.training, out.requires_grad)))
    evaluate.logp_per_piece(model, _pieces(n=2), bos_id=BOS, pad_id=PAD, batch_size=2)
    assert seen == [(False, False)]
    assert model.training


def test_logp_stays_fp32_inside_autocast() -> None:
    model = _model()
    pieces = _pieces()
    plain = evaluate.logp_per_piece(model, pieces, bos_id=BOS, pad_id=PAD, batch_size=5)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        inside = evaluate.logp_per_piece(model, pieces, bos_id=BOS, pad_id=PAD, batch_size=5)
    np.testing.assert_array_equal(plain, inside)


def test_non_fp32_model_raises() -> None:
    with pytest.raises(ValueError, match="fp32"):
        evaluate.logp_per_piece(_model().to(torch.bfloat16), _pieces(), bos_id=BOS, pad_id=PAD, batch_size=2)


def test_load_pieces(tmp_path: Path) -> None:
    path = tmp_path / "pieces.npy"
    np.save(path, np.arange(3, 27, dtype=np.uint16).reshape(3, 8))
    pieces = evaluate.load_pieces(path)
    assert pieces.dtype == torch.int64
    assert pieces.shape == (3, 8)
    np.save(path, np.arange(8, dtype=np.uint16))
    with pytest.raises(ValueError, match="pieces.npy"):
        evaluate.load_pieces(path)
    np.save(path, np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="pieces.npy"):
        evaluate.load_pieces(path)
    np.save(path, np.zeros((0, 8), dtype=np.uint16))
    with pytest.raises(ValueError, match="pusty"):
        evaluate.load_pieces(path)


def test_logp_for_run_writes_npy(tmp_path: Path) -> None:
    model = _model(5)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    torch.save(model.state_dict(), run_dir / "model.pt")
    pieces = _pieces(n=4).numpy().astype(np.uint16)
    np.save(tmp_path / "gen.npy", pieces)
    out = tmp_path / "out" / "logp.npy"
    values = evaluate.logp_for_run(
        run_dir,
        CFG,
        tmp_path / "gen.npy",
        out,
        bos_id=BOS,
        pad_id=PAD,
        batch_size=2,
        device=torch.device("cpu"),
    )
    np.testing.assert_array_equal(np.load(out), values)
    expected = evaluate.logp_per_piece(
        model, torch.from_numpy(pieces.astype(np.int64)), bos_id=BOS, pad_id=PAD, batch_size=2
    )
    np.testing.assert_array_equal(values, expected)
    with pytest.raises(ValueError, match=".npy"):
        evaluate.logp_for_run(
            run_dir,
            CFG,
            tmp_path / "gen.npy",
            tmp_path / "x.txt",
            bos_id=BOS,
            pad_id=PAD,
            batch_size=2,
            device=torch.device("cpu"),
        )
