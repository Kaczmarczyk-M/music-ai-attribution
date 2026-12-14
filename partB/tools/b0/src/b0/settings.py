"""Stałe B0: metody, ustawienia projekcji i liczby z tabeli 1 w ARIA.

Ustawienia projekcji podaję w całości, każdy klucz jawnie. TracInAttributor w dattri 0.3.0 robi
update na słowniku DEFAULT_PROJECTOR_KWARGS na poziomie modułu. Klucz pominięty w jednym przebiegu
dziedziczyłby więc wartość z poprzedniego przebiegu w tym samym procesie.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

BENCH_MODEL = "musictransformer"
BENCH_DATASET = "maestro"
BENCH_METRIC = "lds"
BENCH_IDENTIFIER = f"{BENCH_DATASET}_{BENCH_MODEL}"

# Tabela 1 w ARIA, LDS na benchmarku MAESTRO z dattri.
ARIA_TABLE1 = MappingProxyType({"GradDot": 0.089, "GradCos": 0.112})

# Waga checkpointu taka jak w experiments/benchmark_result_mt.py z dattri. Na LDS nie wpływa,
# bo Spearman nie zależy od skali.
CHECKPOINT_WEIGHT = 1e-3


@dataclass(frozen=True)
class MethodSpec:
    """Metoda gradientowa w dattri: GradDot albo GradCos z normalizacją gradientów."""

    name: str
    normalized_grad: bool


METHODS = MappingProxyType(
    {
        "GradDot": MethodSpec(name="GradDot", normalized_grad=False),
        "GradCos": MethodSpec(name="GradCos", normalized_grad=True),
    }
)


@dataclass(frozen=True)
class ProjectionSpec:
    """Pełny zestaw projector_kwargs dla TracInAttributor.

    device_from_run oznacza, że urządzenie projektora bierzemy z przebiegu, a nie ze stałej.
    """

    name: str
    proj_type: str
    proj_dim: int
    proj_max_batch_size: int
    proj_seed: int
    device: str
    device_from_run: bool
    description: str

    def as_kwargs(self, run_device: str) -> dict[str, Any]:
        """Słownik projector_kwargs przekazywany do dattri, nowy przy każdym wywołaniu."""
        return {
            "proj_type": self.proj_type,
            "proj_dim": self.proj_dim,
            "proj_max_batch_size": self.proj_max_batch_size,
            "proj_seed": self.proj_seed,
            "device": run_device if self.device_from_run else self.device,
        }


IDENTITY = ProjectionSpec(
    name="identity",
    proj_type="identity",
    proj_dim=512,
    proj_max_batch_size=32,
    proj_seed=0,
    device="cuda",
    device_from_run=True,
    description="bez projekcji, pełne gradienty 13,25 mln wymiarów, proj_dim nieużywane",
)

# Domyślne ustawienia dattri 0.3.0: DEFAULT_PROJECTOR_KWARGS z tracin.py i proj_type='normal',
# czyli domyślna wartość argumentu w random_project. Tak liczy experiments/benchmark_result_mt.py.
DEFAULT = ProjectionSpec(
    name="default",
    proj_type="normal",
    proj_dim=512,
    proj_max_batch_size=32,
    proj_seed=0,
    device="cpu",
    device_from_run=False,
    description="domyślna projekcja dattri: gaussowska do 512 wymiarów, macierz losowana na CPU",
)

PROJECTIONS = MappingProxyType({IDENTITY.name: IDENTITY, DEFAULT.name: DEFAULT})


def method_by_name(name: str) -> MethodSpec:
    """Metoda o podanej nazwie. Nieznana nazwa kończy się błędem z listą dozwolonych."""
    if name not in METHODS:
        raise ValueError(f"nieznana metoda {name!r}, dozwolone: {sorted(METHODS)}")
    return METHODS[name]


def projection_by_name(name: str) -> ProjectionSpec:
    """Ustawienia projekcji o podanej nazwie."""
    if name not in PROJECTIONS:
        raise ValueError(f"nieznana projekcja {name!r}, dozwolone: {sorted(PROJECTIONS)}")
    return PROJECTIONS[name]
