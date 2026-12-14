"""Testy komendy check-determinism."""

import json
from pathlib import Path

import numpy as np
import pytest

from partb import determinism_check
from partb.config import load_config
from tests.helpers import write_tiny_config


def _result(
    sha: str, logp: tuple[float, ...], sdpa_backend: str = "math", compile: bool = False
) -> determinism_check.WorkerResult:
    return determinism_check.WorkerResult(
        params_sha256=sha,
        model_sha256=sha,
        logp=logp,
        device="cpu",
        steps=4,
        sdpa_backend=sdpa_backend,
        compile=compile,
    )


def test_check_config_uses_tiny_model_by_default() -> None:
    cfg = determinism_check.check_config(determinism_check.CheckSettings(steps=10))
    assert cfg.model.d_model == determinism_check.TINY_MODEL["d_model"]
    assert cfg.model.block_size == determinism_check.TINY_MODEL["block_size"]
    assert cfg.train.batch_size == determinism_check.TINY_BATCH
    assert 1 <= cfg.train.warmup_steps <= 10
    assert cfg.train.sdpa_backend == load_config().train.sdpa_backend == "flash"


def test_check_config_real_model_and_overrides(tmp_path: Path) -> None:
    cfg = determinism_check.check_config(
        determinism_check.CheckSettings(real_model=True, sdpa_backend="flash", compile=True)
    )
    assert cfg.model.d_model == 256 and cfg.model.block_size == 1024
    assert cfg.train.sdpa_backend == "flash"
    assert cfg.train.compile is True
    custom = determinism_check.check_config(
        determinism_check.CheckSettings(config_path=write_tiny_config(tmp_path / "t.toml", lr=0.002))
    )
    assert custom.train.lr == 0.002
    assert custom.model.d_model == determinism_check.TINY_MODEL["d_model"]


def test_check_inputs_are_fixed() -> None:
    cfg = determinism_check.check_config(determinism_check.CheckSettings())
    first, second = (
        determinism_check.check_data(cfg, determinism_check.TINY_VOCAB),
        determinism_check.check_data(cfg, determinism_check.TINY_VOCAB),
    )
    assert np.array_equal(first.train.windows.numpy(), second.train.windows.numpy())
    sequences = determinism_check.check_sequences(cfg, determinism_check.TINY_VOCAB)
    assert tuple(sequences.shape) == (determinism_check.N_SEQUENCES, cfg.model.block_size)
    assert np.array_equal(
        sequences.numpy(), determinism_check.check_sequences(cfg, determinism_check.TINY_VOCAB).numpy()
    )


def test_worker_writes_result_files(tmp_path: Path) -> None:
    out = tmp_path / "worker"
    result = determinism_check.run_worker(determinism_check.CheckSettings(device="cpu", steps=3), out)
    assert result.steps == 3
    assert (result.sdpa_backend, result.compile) == ("math", False)
    assert len(result.logp) == determinism_check.N_SEQUENCES
    assert determinism_check.read_worker_result(out) == result
    assert (
        json.loads((out / "result.json").read_text(encoding="utf-8"))["params_sha256"] == result.params_sha256
    )


def test_report_identical_and_different() -> None:
    same = determinism_check.CheckReport(_result("a" * 64, (-1.0, -2.0)), _result("a" * 64, (-1.0, -2.0)))
    assert same.identical
    assert same.max_abs_logp_diff == 0.0
    assert "IDENTYCZNE" in determinism_check.format_report(same, determinism_check.CheckSettings())
    params_differ = determinism_check.CheckReport(_result("a" * 64, (-1.0,)), _result("b" * 64, (-1.0,)))
    assert not params_differ.identical
    logp_differ = determinism_check.CheckReport(
        _result("a" * 64, (-1.0, -2.0)), _result("a" * 64, (-1.0, -2.5))
    )
    assert not logp_differ.identical
    assert logp_differ.max_abs_logp_diff == pytest.approx(0.5)
    assert "RÓŻNE" in determinism_check.format_report(logp_differ, determinism_check.CheckSettings())


def test_report_shows_backend_and_compile_that_actually_ran() -> None:
    cpu = determinism_check.CheckReport(_result("a" * 64, (-1.0,)), _result("a" * 64, (-1.0,)))
    text = determinism_check.format_report(cpu, determinism_check.CheckSettings())
    assert "backend SDPA math, compile False" in text
    assert "z konfiguracji" not in text
    cuda = determinism_check.CheckReport(
        _result("a" * 64, (-1.0,), "flash", True), _result("a" * 64, (-1.0,), "flash", True)
    )
    assert "backend SDPA flash, compile True" in determinism_check.format_report(
        cuda, determinism_check.CheckSettings(sdpa_backend="flash")
    )


def test_run_check_reports_spawn_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class Completed:
        returncode = 2

    monkeypatch.setattr(determinism_check.subprocess, "run", lambda *args, **kwargs: Completed())
    with pytest.raises(RuntimeError, match="kodem 2"):
        determinism_check.run_check(determinism_check.CheckSettings(device="cpu", steps=2))


def test_worker_command_forwards_options(tmp_path: Path) -> None:
    settings = determinism_check.CheckSettings(
        device="cuda",
        steps=7,
        real_model=True,
        sdpa_backend="cudnn",
        compile=False,
        config_path=tmp_path / "c.toml",
    )
    command = determinism_check.worker_command(settings, tmp_path / "out")
    assert command[1:4] == ["-m", "partb", "check-determinism"]
    joined = " ".join(command)
    for part in (
        "--worker-out",
        "--device cuda",
        "--steps 7",
        "--real-model",
        "--sdpa-backend cudnn",
        "--no-compile",
        "--config",
    ):
        assert part in joined
