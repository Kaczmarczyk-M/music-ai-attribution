"""Testy na CUDA. Bez GPU są pomijane. Na serwerze: uv run pytest -m gpu.

Batch ma 64 okna po 64 tokeny, czyli 4096 indeksów. Powyżej 3072 indeksów backward embeddingów
na CUDA sortuje indeksy i sumuje je w grupach, więc ta ścieżka też jest sprawdzana.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from partb import dataset, train
from partb.config import Config, with_overrides
from tests.helpers import tiny_config

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="wymaga CUDA"),
]

DEVICE = "cuda"
VOCAB = dataset.Vocab(vocab_size=64, pad_id=0, bos_id=1, eos_id=2)
BLOCK = 64
BATCH = 64
TRAIN_IDS = tuple(range(500, 516))
VAL_IDS = (900, 901)


@pytest.fixture(autouse=True)
def _cublas_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _config() -> Config:
    return with_overrides(
        tiny_config(epochs=2),
        model={"block_size": BLOCK},
        train={"batch_size": BATCH, "precision": "bf16", "sdpa_backend": "math"},
    )


def _tokens(seed: int, n_units: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(3, VOCAB.vocab_size, size=(n_units, 8 * BLOCK), dtype=np.uint16)


def _data(train_tokens: np.ndarray) -> dataset.ProcessedData:
    return dataset.ProcessedData(
        VOCAB,
        dataset.make_split("train", train_tokens, TRAIN_IDS, VOCAB, BLOCK),
        dataset.make_split("val", _tokens(seed=99, n_units=len(VAL_IDS)), VAL_IDS, VOCAB, BLOCK),
        None,
    )


def test_cuda_training_is_bitwise_repeatable(tmp_path: Path) -> None:
    data = _data(_tokens(seed=1, n_units=len(TRAIN_IDS)))
    removed = frozenset(TRAIN_IDS[:3])
    first = train.train(_config(), data, removed, tmp_path / "a", device=DEVICE)
    second = train.train(_config(), data, removed, tmp_path / "b", device=DEVICE)
    assert first.steps == second.steps == 4
    assert first.params_sha256 == second.params_sha256
    assert first.val_loss == second.val_loss


def test_cuda_removed_content_has_no_influence(tmp_path: Path) -> None:
    base = _tokens(seed=2, n_units=len(TRAIN_IDS))
    removed = frozenset(TRAIN_IDS[:4])
    rows = [TRAIN_IDS.index(unit_id) for unit_id in sorted(removed)]
    replaced = base.copy()
    replaced[rows] = (3 + (base[rows].astype(np.int64) - 3 + 7) % (VOCAB.vocab_size - 3)).astype(np.uint16)
    assert (replaced[rows] != base[rows]).all()
    first = train.train(_config(), _data(base), removed, tmp_path / "a", device=DEVICE)
    second = train.train(_config(), _data(replaced), removed, tmp_path / "b", device=DEVICE)
    assert first.params_sha256 == second.params_sha256
