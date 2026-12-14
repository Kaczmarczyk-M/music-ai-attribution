"""GradDot i GradCos z dattri na małym MusicTransformer porównane z gradientami liczonymi ręcznie."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from dattri.benchmark.models.MusicTransformer.music_transformer import MusicTransformer
from dattri.benchmark.models.MusicTransformer.utilities.constants import TOKEN_PAD, VOCAB_SIZE
from torch.utils.data import DataLoader, TensorDataset

from b0 import attribution
from b0.settings import CHECKPOINT_WEIGHT, DEFAULT, IDENTITY, METHODS

SEQ = 12


def _tiny_model() -> MusicTransformer:
    torch.manual_seed(0)
    model = MusicTransformer(
        n_layers=1,
        num_heads=2,
        d_model=16,
        dim_feedforward=32,
        dropout=0.1,
        max_sequence=SEQ,
        rpr=True,
        device="cpu",
    )
    return model.eval()


def _loader(n: int, seed: int, batch_size: int) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    data = torch.randint(0, TOKEN_PAD, (n, SEQ + 1), generator=gen)
    return DataLoader(TensorDataset(data[:, :-1], data[:, 1:]), batch_size=batch_size, shuffle=False)


def _manual_grads(model: MusicTransformer, loader: DataLoader) -> torch.Tensor:
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=TOKEN_PAD)
    rows = []
    for x, y in loader:
        for i in range(x.shape[0]):
            model.zero_grad()
            out = model(x[i : i + 1])
            loss_fn(out[:, -1, :], y[i : i + 1, -1]).backward()
            rows.append(torch.cat([p.grad.reshape(-1) for p in model.parameters()]))
    return torch.stack(rows)


@pytest.fixture
def setup(tmp_path: Path) -> tuple[MusicTransformer, Path, DataLoader, DataLoader]:
    model = _tiny_model()
    ckpt = tmp_path / "model.pt"
    torch.save(model.state_dict(), ckpt)
    return model, ckpt, _loader(7, 1, 3), _loader(5, 2, 2)


def test_graddot_identity_matches_manual_gradients(setup: tuple) -> None:
    model, ckpt, train, test = setup
    score = attribution.compute_scores(
        model, ckpt, train, test, METHODS["GradDot"], IDENTITY.as_kwargs("cpu"), "cpu"
    )
    g_train, g_test = _manual_grads(model, train), _manual_grads(model, test)
    expected = g_train @ g_test.T * CHECKPOINT_WEIGHT
    assert score.shape == (7, 5)
    torch.testing.assert_close(score, expected, rtol=1e-4, atol=1e-7)


def test_gradcos_identity_matches_cosine(setup: tuple) -> None:
    model, ckpt, train, test = setup
    score = attribution.compute_scores(
        model, ckpt, train, test, METHODS["GradCos"], IDENTITY.as_kwargs("cpu"), "cpu"
    )
    g_train = torch.nn.functional.normalize(_manual_grads(model, train))
    g_test = torch.nn.functional.normalize(_manual_grads(model, test))
    torch.testing.assert_close(score, g_train @ g_test.T * CHECKPOINT_WEIGHT, rtol=1e-4, atol=1e-7)


def test_default_projection_differs_from_identity(setup: tuple) -> None:
    model, ckpt, train, test = setup
    ident = attribution.compute_scores(
        model, ckpt, train, test, METHODS["GradCos"], IDENTITY.as_kwargs("cpu"), "cpu"
    )
    proj = attribution.compute_scores(
        model, ckpt, train, test, METHODS["GradCos"], DEFAULT.as_kwargs("cpu"), "cpu"
    )
    assert proj.shape == ident.shape
    assert not torch.allclose(proj, ident)
    again = attribution.compute_scores(
        model, ckpt, train, test, METHODS["GradCos"], IDENTITY.as_kwargs("cpu"), "cpu"
    )
    torch.testing.assert_close(again, ident)


def test_loss_is_last_token_cross_entropy(setup: tuple) -> None:
    model, _, train, _ = setup
    x, y = next(iter(train))
    params = {k: v.detach() for k, v in model.named_parameters()}
    loss = attribution.make_last_token_loss(model)(params, (x[0], y[0]))
    logits = model(x[:1])[:, -1, :]
    expected = torch.nn.functional.cross_entropy(logits, y[:1, -1])
    torch.testing.assert_close(loss, expected)
    assert logits.shape[-1] == VOCAB_SIZE


def test_summarize_lds_perfect_scores() -> None:
    rng = np.random.default_rng(0)
    score = torch.tensor(rng.normal(size=(20, 4)), dtype=torch.float32)
    indices = torch.tensor(np.stack([rng.choice(20, 10, replace=False) for _ in range(30)]))
    gt = torch.stack([score[idx].sum(dim=0) for idx in indices])
    summary = attribution.summarize_lds(score, (gt, indices))
    assert summary["lds_mean"] == pytest.approx(1.0)
    assert summary["n_test"] == 4 and summary["n_nan"] == 0
    assert len(summary["lds_per_test"]) == 4


def test_summarize_lds_skips_nan_columns() -> None:
    score = torch.zeros(6, 2)
    score[:, 1] = torch.arange(6, dtype=torch.float32)
    indices = torch.tensor([[0, 1], [2, 3], [4, 5], [0, 5]])
    gt = torch.stack([score[idx].sum(dim=0) for idx in indices])
    summary = attribution.summarize_lds(score, (gt, indices))
    assert summary["n_nan"] == 1
    assert summary["lds_mean"] == pytest.approx(1.0)


@pytest.mark.parametrize("projection", [DEFAULT, IDENTITY])
def test_single_pass_matches_tracin_attributor(setup: tuple, projection) -> None:
    """Jedno przejście z random_project daje to samo co pętla TracInAttributor dla obu metod."""
    model, ckpt, train, test = setup
    kwargs = projection.as_kwargs("cpu")
    both = attribution.single_pass_scores(model, ckpt, train, test, kwargs, "cpu")
    assert set(both) == set(METHODS)
    for name, method in METHODS.items():
        expected = attribution.compute_scores(model, ckpt, train, test, method, kwargs, "cpu")
        torch.testing.assert_close(both[name], expected, rtol=1e-4, atol=1e-7)
