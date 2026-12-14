"""Jeden przebieg B0: load_benchmark z dattri, GradDot albo GradCos, LDS, czas i pamięć.

Każdą parę metoda i projekcja liczę w osobnym procesie. dattri trzyma stan w module,
DEFAULT_PROJECTOR_KWARGS, a pamięć GPU po pełnych gradientach najprościej oddać, kończąc proces.
"""

from __future__ import annotations

import json
import logging
import pickle
import platform
import random
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from b0 import attribution, layout
from b0.settings import (
    ARIA_TABLE1,
    BENCH_DATASET,
    BENCH_METRIC,
    BENCH_MODEL,
    CHECKPOINT_WEIGHT,
    method_by_name,
    projection_by_name,
)

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunConfig:
    """Ustawienia jednego przebiegu.

    single_pass liczy obie metody z jednego przejścia attribution.single_pass_scores zamiast
    pętli TracInAttributor. Wtedy pole method nie ma znaczenia.
    """

    bench: Path
    out_dir: Path
    method: str
    projection: str
    device: str
    train_batch_size: int
    test_batch_size: int
    seed: int
    fixed_windows: bool
    single_pass: bool = False

    def run_name(self, method: str) -> str:
        """Nazwa plików wyniku, np. GradCos_identity albo GradDot_default_singlepass."""
        suffix = ("_singlepass" if self.single_pass else "") + ("_fixedwin" if self.fixed_windows else "")
        return f"{method}_{self.projection}{suffix}"


def _token_count(path: str) -> int:
    with open(path, "rb") as handle:
        return len(pickle.load(handle))


def random_window_count(dataset: Dataset, n_items: int) -> int:
    """Ile z pierwszych n_items fragmentów EPianoDataset dostaje losowe okno przy każdym odczycie.

    process_midi w dattri sprawdza "if offset:", więc fragment z przesunięciem 0 bierze losowy
    początek, gdy random_seq jest prawdą. Losowanie coś zmienia tylko w pliku dłuższym niż
    max_seq + 1 tokenów. Przy dokładnie max_seq + 1 jedyny możliwy początek to 0.
    """
    if not getattr(dataset, "random_seq", False):
        return 0
    first = [dataset.length_dict[idx][0] for idx in range(n_items) if dataset.length_dict[idx][1] == 0]
    return sum(1 for path in first if _token_count(path) > dataset.max_seq + 1)


def versions() -> dict[str, str]:
    """Wersje bibliotek i środowiska do wyniku."""
    names = ("dattri", "torch", "numpy", "scipy", "pretty_midi")
    info = {name: version(name) for name in names}
    info["python"] = platform.python_version()
    info["cuda"] = str(torch.version.cuda)
    info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "brak"
    return info


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)


def _loaders(details: dict[str, Any], cfg: RunConfig) -> tuple[DataLoader, DataLoader]:
    """Loadery jak w experiments/benchmark_result_mt.py: train z samplerem 5000, test bez samplera."""
    train_set, test_set = details["train_dataset"], details["test_dataset"]
    if cfg.fixed_windows:
        train_set.random_seq = False
        test_set.random_seq = False
    train = DataLoader(
        train_set, batch_size=cfg.train_batch_size, shuffle=False, sampler=details["train_sampler"]
    )
    test = DataLoader(test_set, batch_size=cfg.test_batch_size, shuffle=False)
    return train, test


def _timed_scores(details: dict[str, Any], cfg: RunConfig) -> tuple[dict[str, torch.Tensor], float, float]:
    """Macierze wpływu dla metod przebiegu, czas atrybucji w sekundach i szczyt pamięci GPU w GiB."""
    kwargs = projection_by_name(cfg.projection).as_kwargs(cfg.device)
    model, ckpt = details["model"], details["models_full"][0]
    train, test = _loaders(details, cfg)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if cfg.single_pass:
        scores = attribution.single_pass_scores(model, ckpt, train, test, kwargs, cfg.device)
    else:
        method = method_by_name(cfg.method)
        scores = {
            method.name: attribution.compute_scores(model, ckpt, train, test, method, kwargs, cfg.device)
        }
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    return scores, seconds, peak


def _settings(details: dict[str, Any], cfg: RunConfig, method: str) -> dict[str, Any]:
    n_train = len(details["train_sampler"])
    return {
        "checkpoint": str(details["models_full"][0]),
        "n_train": n_train,
        "n_test": len(details["test_dataset"]),
        "train_batch_size": cfg.train_batch_size,
        "test_batch_size": cfg.test_batch_size,
        "checkpoint_weight": CHECKPOINT_WEIGHT,
        "projector_kwargs": projection_by_name(cfg.projection).as_kwargs(cfg.device),
        "normalized_grad": method_by_name(method).normalized_grad,
        "single_pass": cfg.single_pass,
        "seed": cfg.seed,
        "fixed_windows": cfg.fixed_windows,
        "random_windows_train": random_window_count(details["train_dataset"], n_train),
        "random_windows_test": random_window_count(details["test_dataset"], len(details["test_dataset"])),
        "device": cfg.device,
    }


def _save(cfg: RunConfig, result: dict[str, Any], score: torch.Tensor) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(cfg.out_dir / f"{result['run']}_scores.npy", score.numpy().astype(np.float32))
    out = cfg.out_dir / f"{result['run']}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(cfg: RunConfig) -> list[dict[str, Any]]:
    """Liczy przebieg i zapisuje <run>.json oraz macierz wpływu <run>_scores.npy dla każdej metody."""
    from dattri.benchmark.load import load_benchmark

    layout.check_ready(cfg.bench)
    _seed_all(cfg.seed)
    details, groundtruth = load_benchmark(
        model=BENCH_MODEL, dataset=BENCH_DATASET, metric=BENCH_METRIC, download_path=str(cfg.bench)
    )
    LOG.info("start %s", cfg)
    scores, seconds, peak = _timed_scores(details, cfg)
    results = []
    for method, score in scores.items():
        result = {
            "run": cfg.run_name(method),
            "method": method,
            "projection": cfg.projection,
            "projection_description": projection_by_name(cfg.projection).description,
            "aria_table1": ARIA_TABLE1.get(method),
            **attribution.summarize_lds(score, groundtruth),
            "seconds_attribute": round(seconds, 1),
            "seconds_cover_methods": sorted(scores),
            "peak_gpu_mem_gib": round(peak, 2),
            "settings": _settings(details, cfg, method),
            "versions": versions(),
            "config": {key: str(value) for key, value in asdict(cfg).items()},
        }
        _save(cfg, result, score)
        LOG.info("%s: LDS %.4f, %.1f s, %.2f GiB", result["run"], result["lds_mean"], seconds, peak)
        results.append(result)
    return results
