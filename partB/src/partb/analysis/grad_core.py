"""Rdzeń GradCos i GradDot: dokładne gradienty utworów i ich iloczyny, bez projekcji.

Gradient utworu wygenerowanego to gradient -log p liczonego tak jak w partb.evaluate: BOS na początku,
jedno okno o długości utworu, fp32 bez autocast, model w trybie eval, backend SDPA math.
Gradient utworu treningowego to gradient sumy CE po tokenach jego okien. Okna są te same co w treningu,
przy E=4096 i T=1024 to 4 okna. Wynik GradCos to cosinus obu gradientów, GradDot to ich iloczyn skalarny.

Gradienty zapytań leżą na urządzeniu jako float64. Zapytań może być kilka zbiorów, np. utwory
wygenerowane i początki utworów train do kontroli sensu. Każdy zbiór ma osobne mnożenie macierz
razy wektor, więc dołożenie kontroli nie zmienia bitów wyniku utworów. Gradient utworu treningowego
liczony jest raz, od razu z iloczynami i normą, i nie jest zapisywany.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional

from partb import determinism
from partb.model import GPT, count_parameters

logger = logging.getLogger(__name__)

SDPA_BACKEND = "math"
LOG_EVERY = 100


@dataclass(frozen=True)
class GradientScores:
    """Wyniki float64: cosine i dot [N zapytań, U utworów treningowych] oraz normy gradientów."""

    cosine: np.ndarray
    dot: np.ndarray
    piece_norms: np.ndarray
    unit_norms: np.ndarray


@contextmanager
def _eval_mode(model: GPT) -> Iterator[None]:
    """Tryb eval na czas liczenia. Po wyjściu model wraca do poprzedniego trybu."""
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


def _flat_grad(loss: torch.Tensor, params: Sequence[torch.nn.Parameter]) -> torch.Tensor:
    """Gradient straty po parametrach jako jeden wektor. Pola grad parametrów zostają nietknięte."""
    grads = torch.autograd.grad(loss, list(params))
    return torch.cat([grad.reshape(-1) for grad in grads])


def piece_loss(model: GPT, piece: torch.Tensor, bos_id: int) -> torch.Tensor:
    """-log p utworu [L] bez BOS, liczone jak w partb.evaluate, z grafem do gradientu."""
    device = next(model.parameters()).device
    tokens = piece.to(device=device, dtype=torch.long).unsqueeze(0)
    bos = torch.full((1, 1), bos_id, dtype=torch.long, device=device)
    inputs = torch.cat([bos, tokens[:, :-1]], dim=1)
    with torch.autocast(device_type=device.type, enabled=False), determinism.sdpa_context(SDPA_BACKEND):
        logits = model(inputs).float()
    token_logp = torch.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return -token_logp.double().sum()


def unit_loss(model: GPT, windows: torch.Tensor) -> torch.Tensor:
    """Suma CE po tokenach okien [K, T+1] jednego utworu treningowego, bez dzielenia przez liczbę tokenów."""
    device = next(model.parameters()).device
    batch = windows.to(device=device, dtype=torch.long)
    inputs, targets = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
    with torch.autocast(device_type=device.type, enabled=False), determinism.sdpa_context(SDPA_BACKEND):
        logits = model(inputs).float()
    flat = functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none")
    return flat.double().sum()


def piece_gradients(model: GPT, pieces: torch.Tensor, *, bos_id: int) -> torch.Tensor:
    """Gradienty -log p utworów [N, L] jako float64 [N, P] na urządzeniu modelu."""
    params = list(model.parameters())
    out = torch.empty(
        (pieces.shape[0], count_parameters(model)), dtype=torch.float64, device=params[0].device
    )
    with _eval_mode(model):
        for index, piece in enumerate(pieces):
            out[index] = _flat_grad(piece_loss(model, piece, bos_id), params).double()
    return out


def _unit_products(
    model: GPT, queries: Sequence[torch.Tensor], unit_windows: torch.Tensor
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Iloczyny [U, N_i] gradientów utworów treningowych z każdym zbiorem zapytań i normy [U]."""
    params = list(model.parameters())
    n_units = unit_windows.shape[0]
    device = queries[0].device
    dots = tuple(torch.empty((n_units, q.shape[0]), dtype=torch.float64, device=device) for q in queries)
    norms = torch.empty(n_units, dtype=torch.float64, device=device)
    start = time.perf_counter()
    for unit in range(n_units):
        grad = _flat_grad(unit_loss(model, unit_windows[unit]), params).double()
        for target, query in zip(dots, queries, strict=True):
            target[unit] = query @ grad
        norms[unit] = torch.linalg.vector_norm(grad)
        if (unit + 1) % LOG_EVERY == 0:
            logger.info("utwory treningowe %d/%d, %.1f s", unit + 1, n_units, time.perf_counter() - start)
    return dots, norms


def _scores(dots: torch.Tensor, query: torch.Tensor, unit_norms: np.ndarray) -> GradientScores:
    dot = dots.T.cpu().numpy()
    piece_norms = torch.linalg.vector_norm(query, dim=1).cpu().numpy()
    if not (np.all(np.isfinite(dot)) and np.all(unit_norms > 0) and np.all(piece_norms > 0)):
        raise ValueError("gradient ma zerową normę albo wartość nieskończoną, cosinus jest nieokreślony")
    cosine = dot / np.outer(piece_norms, unit_norms)
    return GradientScores(cosine=cosine, dot=dot, piece_norms=piece_norms, unit_norms=unit_norms)


def score_units(
    model: GPT, queries: Sequence[torch.Tensor], unit_windows: torch.Tensor
) -> tuple[GradientScores, ...]:
    """GradCos i GradDot każdego zbioru gradientów [N_i, P] z utworami treningowymi o oknach [U, K, T+1]."""
    n_params = count_parameters(model)
    if not queries or any(query.shape[1] != n_params for query in queries):
        raise ValueError(f"każdy zbiór gradientów zapytań musi mieć {n_params} liczb w wierszu")
    with _eval_mode(model):
        dots, norms = _unit_products(model, queries, unit_windows)
    unit_norms = norms.cpu().numpy()
    return tuple(_scores(dot, query, unit_norms) for dot, query in zip(dots, queries, strict=True))
