"""Fixtures testów core.

torch importowany jest leniwie. Testy w tests/data/ mogą działać bez niego.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.helpers import PartbEnv, SyntheticProcessed, write_processed


@pytest.fixture
def partb_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PartbEnv:
    """Kieruje PARTB_DATA_DIR i PARTB_RUNS_DIR do katalogów tymczasowych."""
    env = PartbEnv(tmp_path / "data", tmp_path / "runs")
    monkeypatch.setenv("PARTB_DATA_DIR", str(env.data_dir))
    monkeypatch.setenv("PARTB_RUNS_DIR", str(env.runs_dir))
    return env


@pytest.fixture
def processed(partb_env: PartbEnv) -> SyntheticProcessed:
    """Syntetyczne dane processed w katalogu z partb_env."""
    return write_processed(partb_env.processed_dir)


@pytest.fixture(autouse=True)
def restore_torch_globals() -> Iterator[None]:
    """Przywraca globalne flagi torch po teście, jeśli torch jest już załadowany."""
    torch = sys.modules.get("torch")
    if torch is None:
        yield
        return
    saved = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.get_float32_matmul_precision(),
        torch.get_rng_state(),
    )
    yield
    torch.use_deterministic_algorithms(saved[0])
    torch.backends.cudnn.deterministic = saved[1]
    torch.backends.cudnn.benchmark = saved[2]
    torch.set_float32_matmul_precision(saved[3])
    torch.set_rng_state(saved[4])
