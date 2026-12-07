"""Testy ustawień determinizmu."""

import os
import random

import numpy as np
import pytest
import torch
from torch.nn import functional
from torch.nn.attention import SDPBackend

from partb import determinism


def _draws() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), float(torch.rand(1).item())


def test_configure_seeds_python_numpy_and_torch() -> None:
    determinism.configure(123, deterministic=False)
    first = _draws()
    determinism.configure(123, deterministic=False)
    assert _draws() == first
    determinism.configure(124, deterministic=False)
    assert _draws() != first


def test_configure_sets_deterministic_flags() -> None:
    determinism.configure(0, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    assert torch.get_float32_matmul_precision() == "highest"
    determinism.configure(0, deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cuda.matmul.allow_tf32


def test_require_cublas_workspace_missing_on_cuda_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(determinism.CUBLAS_ENV, raising=False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG=:4096:8"):
        determinism.require_cublas_workspace("cuda", deterministic=True)


def test_require_cublas_workspace_wrong_value_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(determinism.CUBLAS_ENV, ":1:1")
    with pytest.raises(RuntimeError, match=":1:1"):
        determinism.require_cublas_workspace("cuda", deterministic=True)


@pytest.mark.parametrize(
    ("device_type", "deterministic", "value"),
    [("cpu", True, None), ("cuda", False, None), ("cuda", True, ":4096:8"), ("cpu", True, ":16:8")],
)
def test_require_cublas_workspace_ok(
    monkeypatch: pytest.MonkeyPatch, device_type: str, deterministic: bool, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(determinism.CUBLAS_ENV, raising=False)
    else:
        monkeypatch.setenv(determinism.CUBLAS_ENV, value)
    determinism.require_cublas_workspace(device_type, deterministic)


def test_require_cublas_workspace_refuses_small_workspace_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tylko :4096:8. Inny rozmiar przestrzeni roboczej może zmienić wybór algorytmów cuBLAS."""
    monkeypatch.setenv(determinism.CUBLAS_ENV, ":16:8")
    with pytest.raises(RuntimeError, match=":16:8"):
        determinism.require_cublas_workspace("cuda", deterministic=True)


def test_ensure_triton_fp_fusion_env_sets_default_only_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(determinism.TRITON_FP_FUSION_ENV, raising=False)
    assert determinism.ensure_triton_fp_fusion_env() == "1"
    assert os.environ[determinism.TRITON_FP_FUSION_ENV] == "1"
    monkeypatch.setenv(determinism.TRITON_FP_FUSION_ENV, "0")
    assert determinism.ensure_triton_fp_fusion_env() == "0"


@pytest.mark.parametrize(
    ("device_type", "deterministic", "value", "ok"),
    [
        ("cuda", True, None, True),
        ("cuda", True, "1", True),
        ("cuda", True, "0", False),
        ("cuda", False, "0", True),
        ("cpu", True, "0", True),
    ],
)
def test_require_triton_fp_fusion(
    monkeypatch: pytest.MonkeyPatch, device_type: str, deterministic: bool, value: str | None, ok: bool
) -> None:
    if value is None:
        monkeypatch.delenv(determinism.TRITON_FP_FUSION_ENV, raising=False)
    else:
        monkeypatch.setenv(determinism.TRITON_FP_FUSION_ENV, value)
    if ok:
        determinism.require_triton_fp_fusion(device_type, deterministic)
    else:
        with pytest.raises(RuntimeError, match="TRITON_DEFAULT_FP_FUSION"):
            determinism.require_triton_fp_fusion(device_type, deterministic)


def test_configure_sets_triton_fp_fusion_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trening spoza CLI, np. pytest albo własny skrypt, też nie dostaje ostrzeżenia Tritona."""
    monkeypatch.delenv(determinism.TRITON_FP_FUSION_ENV, raising=False)
    determinism.configure(0, deterministic=True)
    assert os.environ[determinism.TRITON_FP_FUSION_ENV] == "1"


def test_ensure_cublas_env_sets_default_only_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(determinism.CUBLAS_ENV, raising=False)
    assert determinism.ensure_cublas_workspace_env() == ":4096:8"
    assert os.environ[determinism.CUBLAS_ENV] == ":4096:8"
    monkeypatch.setenv(determinism.CUBLAS_ENV, ":16:8")
    assert determinism.ensure_cublas_workspace_env() == ":16:8"
    assert os.environ[determinism.CUBLAS_ENV] == ":16:8"


@pytest.mark.parametrize(
    ("name", "backend"),
    [
        ("math", SDPBackend.MATH),
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("cudnn", SDPBackend.CUDNN_ATTENTION),
    ],
)
def test_sdpa_backend_mapping(name: str, backend: SDPBackend) -> None:
    assert determinism.sdpa_backend(name) == backend


def test_sdpa_backend_unknown_raises() -> None:
    with pytest.raises(ValueError, match="xformers"):
        determinism.sdpa_backend("xformers")
    with pytest.raises(ValueError, match="xformers"):
        determinism.sdpa_context("xformers")


def test_sdpa_context_math_matches_manual_attention() -> None:
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 5, 4) for _ in range(3))
    with determinism.sdpa_context("math"):
        got = functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    scores = (q @ k.transpose(-2, -1)) / 2.0
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    expected = scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_settings_snapshot_describes_current_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(determinism.CUBLAS_ENV, ":4096:8")
    monkeypatch.setenv(determinism.TRITON_FP_FUSION_ENV, "1")
    determinism.configure(0, deterministic=True)
    snapshot = determinism.settings()
    assert snapshot["triton_default_fp_fusion"] == "1"
    assert snapshot["deterministic_algorithms"] is True
    assert snapshot["cudnn_deterministic"] is True
    assert snapshot["cudnn_benchmark"] is False
    assert snapshot["cuda_matmul_allow_tf32"] is False
    assert snapshot["cublas_workspace_config"] == ":4096:8"
    assert snapshot["float32_matmul_precision"] == "highest"
    assert snapshot["num_threads"] == torch.get_num_threads()


def test_configure_sets_inductor_flags_when_deterministic() -> None:
    from torch._inductor import config as inductor_config

    determinism.configure(0, deterministic=True)
    assert inductor_config.deterministic is True
    assert inductor_config.fallback_random is True
    snapshot = determinism.settings()
    assert snapshot["inductor_deterministic"] is True
    assert snapshot["inductor_fallback_random"] is True
    determinism.configure(0, deterministic=False)
    assert inductor_config.deterministic is False
    assert inductor_config.fallback_random is False
    assert determinism.settings()["inductor_deterministic"] is False


def test_configure_fails_loudly_when_inductor_flag_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from torch._inductor import config as inductor_config

    monkeypatch.delattr(inductor_config, "deterministic")
    with pytest.raises(RuntimeError, match="torch._inductor.config.deterministic"):
        determinism.configure(0, deterministic=True)
    determinism.configure(0, deterministic=False)
