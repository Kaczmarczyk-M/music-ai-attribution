"""Testy komend analizy w python -m partb: przekazanie argumentów do modułów partb.analysis."""

from __future__ import annotations

import logging
import os
import runpy
import shutil
import subprocess
import sys
import textwrap
import types
import warnings
from pathlib import Path

import pytest

from partb.__main__ import ANALYSIS_COMMANDS, build_parser, main

PARTB_ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "pieces": "partb.analysis.pieces",
    "queues": "partb.analysis.queues",
    "gate": "partb.analysis.gate",
    "b3": "partb.analysis.copies",
    "ngram": "partb.analysis.ngrams",
    "gradcos": "partb.analysis.gradients",
    "clamp3": "partb.analysis.clamp3_embed",
    "audit": "partb.analysis.audit",
    "collapse": "partb.analysis.collapse",
    "verdict": "partb.analysis.verdict",
}


def _fake(monkeypatch: pytest.MonkeyPatch, module: str, code: int = 0) -> list[list[str] | None]:
    calls: list[list[str] | None] = []
    fake = types.ModuleType(module)

    def fake_main(argv: list[str] | None = None) -> int:
        calls.append(None if argv is None else list(argv))
        return code

    fake.main = fake_main  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module, fake)
    return calls


def test_analysis_commands_map_to_modules() -> None:
    assert {name: module for name, (module, _) in ANALYSIS_COMMANDS.items()} == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_command_forwards_arguments_without_its_name(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    calls = _fake(monkeypatch, EXPECTED[name], code=3)
    assert main([name, "--out", "x.json", "extra"]) == 3
    assert calls == [["--out", "x.json", "extra"]]


def test_queues_subcommands_pass_through(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake(monkeypatch, "partb.analysis.queues")
    assert main(["queues", "top20", "--method", "gradcos"]) == 0
    assert main(["queues", "baseline"]) == 0
    assert calls == [["top20", "--method", "gradcos"], ["baseline"]]


def test_verbose_flag_sets_debug_and_does_not_reach_module(monkeypatch: pytest.MonkeyPatch) -> None:
    b3 = _fake(monkeypatch, "partb.analysis.copies")
    gate = _fake(monkeypatch, "partb.analysis.gate")
    levels: list[int] = []
    monkeypatch.setattr("logging.basicConfig", lambda **kwargs: levels.append(kwargs["level"]))
    assert main(["-v", "b3", "--percentile", "90"]) == 0
    assert main(["gate", "--pieces", "g.npy", "--verbose"]) == 0
    assert main(["gate"]) == 0
    assert b3 == [["--percentile", "90"]]
    assert gate == [["--pieces", "g.npy"], []]
    assert levels == [logging.DEBUG, logging.DEBUG, logging.INFO]


@pytest.mark.parametrize("error", [ValueError, OSError, RuntimeError, KeyError])
def test_module_error_becomes_exit_code_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: type[Exception]
) -> None:
    fake = types.ModuleType("partb.analysis.gradients")

    def failing(argv: list[str] | None = None) -> int:
        raise error("brak pieces.json")

    fake.main = failing  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "partb.analysis.gradients", fake)
    assert main(["gradcos"]) == 1
    assert "brak pieces.json" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["gradcos", "gate"])
def test_torch_commands_set_cuda_environment(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.delenv("TRITON_DEFAULT_FP_FUSION", raising=False)
    _fake(monkeypatch, EXPECTED[name])
    assert main([name]) == 0
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "1"


def test_clamp3_keeps_environment_of_its_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Podproces CLaMP 3 dziedziczy środowisko, a jego wyniki powstały bez tych zmiennych."""
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.delenv("TRITON_DEFAULT_FP_FUSION", raising=False)
    _fake(monkeypatch, EXPECTED["clamp3"])
    assert main(["clamp3"]) == 0
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    assert "TRITON_DEFAULT_FP_FUSION" not in os.environ


def test_light_commands_do_not_import_torch() -> None:
    script = textwrap.dedent(
        """
        import sys, types
        for name in ("pieces", "copies", "ngrams", "clamp3_embed"):
            fake = types.ModuleType("partb.analysis." + name)
            fake.main = lambda argv=None: 0
            sys.modules["partb.analysis." + name] = fake
        from partb.__main__ import main
        for command in ("pieces", "b3", "ngram", "clamp3"):
            assert main([command]) == 0
        assert "torch" not in sys.modules, "torch zaladowany"
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_help_lists_analysis_commands() -> None:
    text = build_parser().format_help()
    for name in EXPECTED:
        assert name in text


@pytest.mark.skipif(shutil.which("make") is None, reason="brak make")
@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("pieces", "python -m partb pieces"),
        ("queues-baseline", "python -m partb queues baseline"),
        ("queues-top20", "python -m partb queues top20"),
        ("gate", "python -m partb gate --pieces data/interim/generated.npy"),
        ("b3", "python -m partb b3"),
        ("ngram", "python -m partb ngram"),
        ("gradcos", "python -m partb gradcos"),
        ("clamp3", "python -m partb clamp3"),
        ("audit", "python -m partb audit"),
        ("collapse", "python -m partb collapse"),
        ("verdict", "python -m partb verdict"),
    ],
)
def test_make_targets_call_cli(target: str, expected: str) -> None:
    result = subprocess.run(
        ["make", "-n", *target.split()], cwd=PARTB_ROOT, capture_output=True, text=True, check=True
    )
    assert expected in result.stdout


@pytest.mark.parametrize(("command", "module"), sorted(EXPECTED.items()))
def test_module_run_directly_fails_with_hint(command: str, module: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(SystemExit) as exc:
            runpy.run_module(module, run_name="__main__")
    assert exc.value.code == f"Uruchom przez: python -m partb {command}"
