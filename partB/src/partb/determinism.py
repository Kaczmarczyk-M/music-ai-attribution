"""Ziarna, deterministyczne kernele i wybór backendu SDPA.

Retrening ma powtórzyć przebieg bazowy co do bitu. Dlatego każdy trening ustawia ziarna
Pythona, numpy i torch, włącza torch.use_deterministic_algorithms i wyłącza TF32.
Na CUDA cuBLAS potrzebuje do tego zmiennej CUBLAS_WORKSPACE_CONFIG ustawionej przed pierwszym
mnożeniem macierzy. CLI ustawia ją na :4096:8, gdy jej brak.
Przy torch.compile Inductor dostaje też deterministic i fallback_random. Pomiar na RTX 5080
z torch 2.15.0+cu134 pokazał, że z tymi flagami compile z flash SDPA daje te same bity w osobnych procesach.
"""

from __future__ import annotations

import os
import random
from contextlib import AbstractContextManager
from types import MappingProxyType

import numpy as np
import torch
from torch._inductor import config as inductor_config
from torch.nn.attention import SDPBackend, sdpa_kernel

CUBLAS_ENV = "CUBLAS_WORKSPACE_CONFIG"
CUBLAS_DEFAULT = ":4096:8"
CUBLAS_DETERMINISTIC_VALUES = (":4096:8", ":16:8")

SDPA_BACKENDS = MappingProxyType(
    {
        "math": SDPBackend.MATH,
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
    }
)


def ensure_cublas_workspace_env() -> str:
    """Ustawia CUBLAS_WORKSPACE_CONFIG=:4096:8, gdy zmienna nie istnieje. Zwraca obowiązującą wartość."""
    return os.environ.setdefault(CUBLAS_ENV, CUBLAS_DEFAULT)


def require_cublas_workspace(device_type: str, deterministic: bool) -> None:
    """Przerywa, gdy deterministyczny trening na CUDA nie ma poprawnej zmiennej cuBLAS."""
    if not deterministic or device_type != "cuda":
        return
    value = os.environ.get(CUBLAS_ENV)
    if value not in CUBLAS_DETERMINISTIC_VALUES:
        raise RuntimeError(
            f"Deterministyczny trening na CUDA wymaga CUBLAS_WORKSPACE_CONFIG=:4096:8 albo :16:8, "
            f"a jest {value!r}. Ustaw zmienną przed startem procesu, np. "
            f"export CUBLAS_WORKSPACE_CONFIG=:4096:8, albo uruchom przez python -m partb."
        )


INDUCTOR_FLAGS = ("deterministic", "fallback_random")


def _configure_inductor(deterministic: bool) -> None:
    """Ustawia deterministic i fallback_random Inductora. Brak flagi przy włączonym determinizmie to błąd."""
    for name in INDUCTOR_FLAGS:
        if hasattr(inductor_config, name):
            setattr(inductor_config, name, deterministic)
        elif deterministic:
            raise RuntimeError(
                f"torch {torch.__version__} nie ma torch._inductor.config.{name}, "
                f"a deterministyczny trening z torch.compile go wymaga"
            )


def configure(seed: int, deterministic: bool) -> None:
    """Ustawia ziarna i flagi determinizmu dla całego procesu."""
    _configure_inductor(deterministic)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def sdpa_backend(name: str) -> SDPBackend:
    """Nazwa z konfiguracji na backend torch: math, flash, efficient albo cudnn."""
    try:
        return SDPA_BACKENDS[name]
    except KeyError as err:
        allowed = ", ".join(SDPA_BACKENDS)
        raise ValueError(f"nieznany backend SDPA {name!r}. Dozwolone: {allowed}") from err


def sdpa_context(name: str) -> AbstractContextManager[None]:
    """Kontekst, w którym scaled_dot_product_attention używa tylko wskazanego backendu."""
    return sdpa_kernel(sdpa_backend(name))


def settings() -> dict[str, object]:
    """Bieżące ustawienia determinizmu do manifestu przebiegu."""
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "inductor_deterministic": bool(getattr(inductor_config, "deterministic", False)),
        "inductor_fallback_random": bool(getattr(inductor_config, "fallback_random", False)),
        "cublas_workspace_config": os.environ.get(CUBLAS_ENV),
        "num_threads": torch.get_num_threads(),
    }
