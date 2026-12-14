"""Pomocnicze funkcje przebiegu bez load_benchmark."""

from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace

from b0.benchmark import RunConfig, random_window_count, versions


def test_random_window_count_counts_only_long_files(tmp_path: Path) -> None:
    paths = {}
    for name, length in (("a", 300), ("b", 257), ("c", 400)):
        paths[name] = tmp_path / name
        paths[name].write_bytes(pickle.dumps(list(range(length))))
    lengths = {
        0: [str(paths["a"]), 0],
        1: [str(paths["a"]), 256],
        2: [str(paths["b"]), 0],
        3: [str(paths["c"]), 0],
    }
    dataset = SimpleNamespace(random_seq=True, max_seq=256, length_dict=lengths)
    assert random_window_count(dataset, 3) == 1
    assert random_window_count(dataset, 4) == 2
    fixed = SimpleNamespace(random_seq=False, max_seq=256, length_dict=lengths)
    assert random_window_count(fixed, 4) == 0


def test_run_name() -> None:
    cfg = RunConfig(Path("b"), Path("o"), "GradCos", "identity", "cuda", 32, 32, 0, True)
    assert cfg.run_name("GradCos") == "GradCos_identity_fixedwin"
    single = RunConfig(Path("b"), Path("o"), "GradCos", "default", "cpu", 64, 64, 0, False, True)
    assert single.run_name("GradDot") == "GradDot_default_singlepass"


def test_versions_lists_dattri() -> None:
    info = versions()
    assert info["dattri"] == "0.3.0"
    assert {"torch", "python", "cuda", "gpu"} <= set(info)
