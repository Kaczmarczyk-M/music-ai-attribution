"""GradDot i GradCos przez TracInAttributor z dattri i LDS przez dattri.metric.lds.

Funkcja straty jest kopią loss_tracin z experiments/benchmark_result_mt.py w dattri 0.3.0:
entropia krzyżowa ostatniego tokenu okna, z ignore_index równym TOKEN_PAD. Cel benchmarku,
loss_maestro_musictransformer, to minus ta sama wielkość, więc gradient różni się tylko znakiem
po obu stronach iloczynu i ranking się nie zmienia.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from dattri.algorithm.tracin import TracInAttributor
from dattri.benchmark.models.MusicTransformer.utilities.constants import TOKEN_PAD
from dattri.func.projection import random_project
from dattri.metric import lds
from dattri.task import AttributionTask
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from b0.settings import CHECKPOINT_WEIGHT, MethodSpec

LOG = logging.getLogger(__name__)


def make_last_token_loss(model: torch.nn.Module) -> Callable[[dict, tuple], torch.Tensor]:
    """Strata jednego okna w stylu torch.func: CE ostatniego tokenu, jak loss_tracin w dattri."""
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=TOKEN_PAD, reduction="none")

    def loss_tracin(params: dict, data_target_pair: tuple) -> torch.Tensor:
        x, y = data_target_pair
        output = torch.func.functional_call(model, params, x.unsqueeze(0))
        return loss_fn(output[:, -1, :], y.unsqueeze(0)[:, -1]).squeeze(0)

    return loss_tracin


def compute_scores(
    model: torch.nn.Module,
    checkpoint: Path,
    train_loader: DataLoader,
    test_loader: DataLoader,
    method: MethodSpec,
    projector_kwargs: dict[str, Any],
    device: str,
) -> torch.Tensor:
    """Macierz wpływu [liczba treningowych, liczba testowych] z TracInAttributor dattri.

    Jeden checkpoint i waga CHECKPOINT_WEIGHT, czyli GradDot albo GradCos. Atrybut device modelu
    ustawiam na urządzenie przebiegu. MusicTransformer tworzy na nim maskę przyczynową, a dattri
    tworzy model z device='cpu', więc bez tego maska zostaje na CPU przy wagach na GPU.
    Liczbowo nic to nie zmienia.
    """
    model.device = device
    task = AttributionTask(
        model=model.to(device),
        loss_func=make_last_token_loss(model),
        checkpoints=Path(checkpoint),
    )
    attributor = TracInAttributor(
        task=task,
        weight_list=torch.ones(1) * CHECKPOINT_WEIGHT,
        normalized_grad=method.normalized_grad,
        device=device,
        projector_kwargs=dict(projector_kwargs),
    )
    with torch.no_grad():
        return attributor.attribute(train_loader, test_loader)


def summarize_lds(score: torch.Tensor, groundtruth: tuple[torch.Tensor, torch.Tensor]) -> dict[str, Any]:
    """LDS z dattri.metric.lds: średnia po utworach testowych bez NaN, jak w skrypcie dattri."""
    per_test, _ = lds(score, groundtruth)
    valid = per_test[~torch.isnan(per_test)]
    if valid.numel() == 0:
        raise ValueError("LDS ma same NaN, macierz wpływu jest stała dla każdego utworu testowego")
    return {
        "lds_mean": float(valid.mean()),
        "lds_median": float(valid.median()),
        "lds_std": float(valid.std()) if valid.numel() > 1 else 0.0,
        "lds_sem": float(valid.std() / math.sqrt(valid.numel())) if valid.numel() > 1 else 0.0,
        "n_test": int(per_test.numel()),
        "n_nan": int(per_test.numel() - valid.numel()),
        "lds_per_test": [None if math.isnan(v) else round(v, 6) for v in per_test.tolist()],
    }


def _projected_grads(
    grad_fn: Callable, params: torch.Tensor, loader: DataLoader, kwargs: dict[str, Any], device: str
) -> torch.Tensor:
    """Gradienty kolejnych batchy po random_project z dattri, sklejone na CPU."""
    rows = []
    for batch in loader:
        data = tuple(x.to(device) for x in batch)
        grads = grad_fn(params, data)
        project = random_project(grads, data[0].shape[0], **kwargs)
        rows.append(project(torch.nan_to_num(grads), ensemble_id=0).detach().cpu())
        LOG.info("projekcja: %d wierszy", sum(r.shape[0] for r in rows))
    return torch.cat(rows)


def single_pass_scores(
    model: torch.nn.Module,
    checkpoint: Path,
    train_loader: DataLoader,
    test_loader: DataLoader,
    projector_kwargs: dict[str, Any],
    device: str,
) -> dict[str, torch.Tensor]:
    """GradDot i GradCos z jednego przejścia: każdy gradient liczony i rzutowany raz.

    TracInAttributor liczy gradienty testowe od nowa dla każdego batcha treningowego i za każdym
    razem buduje nowy projektor. Przy projekcji na CPU to 316 losowań macierzy 13,1 mln na 512
    przy batchu 64, ok. 6 h na metodę. Ziarna bloków BasicProjector zależą tylko od proj_seed,
    numeru bloku i ensemble_id, więc macierz jest ta sama w każdym wywołaniu. Te same funkcje
    gradientu i projekcji z dattri wywołane raz na próbkę dają więc tę samą macierz wpływu.
    Zgodność z TracInAttributor sprawdza test na małym modelu.
    """
    model.device = device
    task = AttributionTask(
        model=model.to(device), loss_func=make_last_token_loss(model), checkpoints=Path(checkpoint)
    )
    params, _ = task.get_param(ckpt_idx=0)
    with torch.no_grad():
        train = _projected_grads(
            task.get_grad_loss_func(in_dims=(None, 0)), params, train_loader, projector_kwargs, device
        )
        test = _projected_grads(
            task.get_grad_target_func(in_dims=(None, 0)), params, test_loader, projector_kwargs, device
        )
    dot = train @ test.T * CHECKPOINT_WEIGHT
    cos = normalize(train) @ normalize(test).T * CHECKPOINT_WEIGHT
    return {"GradDot": dot, "GradCos": cos}
