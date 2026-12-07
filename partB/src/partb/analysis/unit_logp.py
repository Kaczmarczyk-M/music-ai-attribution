"""Średni log p tokenu każdego utworu treningowego pod gotowym przebiegiem, z pamięcią na dysku.

Liczę na oknach z treningu, przy E=4096 i T=1024 to 4 okna na utwór. Liczę w fp32 bez autocast,
z backendem SDPA math, w trybie eval. Wynik na przebieg trafia do <cache>/<run_id>.npy, float64
w kolejności wierszy train.npy. Obok leży <run_id>.json z sha256 modelu, danych i wyniku.
Katalogu przebiegu nie ruszam.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from partb.analysis.gate_runs import RunInfo, read_run
from partb.config import ModelConfig
from partb.dataset import ProcessedData, SplitWindows
from partb.determinism import sdpa_context
from partb.fileio import file_sha256, read_json_object, save_npy_atomic, write_json_atomic
from partb.model import GPT, load_gpt

logger = logging.getLogger(__name__)


@torch.no_grad()
def _window_sums(model: GPT, windows: torch.Tensor, batch_size: int) -> np.ndarray:
    device = next(model.parameters()).device
    sums = []
    for start in range(0, windows.shape[0], batch_size):
        chunk = windows[start : start + batch_size].to(device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, enabled=False), sdpa_context("math"):
            logits = model(chunk[:, :-1]).float()
        token_logp = torch.log_softmax(logits, dim=-1).gather(-1, chunk[:, 1:].unsqueeze(-1)).squeeze(-1)
        sums.append(token_logp.double().sum(dim=1).cpu().numpy())
    return np.concatenate(sums)


def unit_mean_logp(model: GPT, train: SplitWindows, batch_size: int) -> np.ndarray:
    """Średni log p tokenu każdego utworu na jego oknach treningowych, float64 w kolejności wierszy."""
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("log p utworów treningowych liczę na modelu fp32")
    n_units = len(train.row_unit_ids)
    per_unit, rest = divmod(train.n_windows, n_units)
    if rest:
        raise ValueError(f"{train.n_windows} okien nie dzieli się na {n_units} utworów")
    was_training = model.training
    model.eval()
    try:
        sums = _window_sums(model, train.windows, batch_size)
    finally:
        model.train(was_training)
    n_tokens = per_unit * (train.windows.shape[1] - 1)
    return sums.reshape(n_units, per_unit).sum(axis=1) / n_tokens


def _cache_key(run: RunInfo, data: ProcessedData, batch_size: int, device: torch.device) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "model_sha256": run.model_sha256,
        "data_manifest_sha256": data.manifest_sha256,
        "train_unit_ids": list(data.train.row_unit_ids),
        "block_size": int(data.train.windows.shape[1] - 1),
        "batch_size": batch_size,
        "device": str(device),
    }


def _read_cache(npy: Path, key: Mapping[str, Any]) -> np.ndarray | None:
    record_path = npy.with_suffix(".json")
    if not (npy.is_file() and record_path.is_file()):
        return None
    record = read_json_object(record_path)
    if {name: record.get(name) for name in key} != dict(key):
        logger.info("%s: inny model, dane albo ustawienia, liczę od nowa", record_path)
        return None
    if record.get("logp_sha256") != file_sha256(npy):
        logger.warning("%s: plik wyniku zmieniony, liczę od nowa", npy)
        return None
    return np.load(npy, allow_pickle=False)


def cached_unit_logp(
    run_dir: Path,
    cache_dir: Path,
    *,
    model_cfg: ModelConfig,
    data: ProcessedData,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """unit_mean_logp przebiegu z pamięci w cache_dir albo policzone teraz i zapisane."""
    run = read_run(run_dir)
    key = _cache_key(run, data, batch_size, device)
    npy = Path(cache_dir) / f"{run.run_id}.npy"
    cached = _read_cache(npy, key)
    if cached is not None:
        return cached
    model = load_gpt(Path(run_dir) / "model.pt", model_cfg, device)
    values = unit_mean_logp(model, data.train, batch_size)
    npy.parent.mkdir(parents=True, exist_ok=True)
    save_npy_atomic(npy, values)
    write_json_atomic(npy.with_suffix(".json"), {**key, "logp_sha256": file_sha256(npy)})
    logger.info("log p utworów treningowych dla %s zapisane w %s", run.run_id, npy)
    return values
