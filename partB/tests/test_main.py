"""Testy CLI python -m partb."""

import json
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from partb import determinism_check, harness, logp_store
from partb.__main__ import build_parser, main
from partb.config import load_config
from partb.evaluate import logp_per_piece
from partb.model import load_gpt
from tests.helpers import BOS_ID, PAD_ID, PartbEnv, SyntheticProcessed, sha256_of, write_tiny_config


def _spec_file(path: Path, run_id: str, **fields: object) -> Path:
    path.write_text(json.dumps({"run_id": run_id, "seed": 0, **fields}), encoding="utf-8")
    return path


def test_data_commands_are_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    fake = types.ModuleType("partb.data.cli")

    def fake_main(argv: list[str] | None = None) -> int:
        calls.append(list(argv or []))
        return 0 if argv and argv[0] != "stats" else 3

    fake.main = fake_main  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "partb.data.cli", fake)
    assert main(["prepare", "--limit", "5"]) == 0
    assert main(["download"]) == 0
    assert main(["stats", "--json"]) == 3
    assert calls == [["prepare", "--limit", "5"], ["download"], ["stats", "--json"]]


def test_data_command_without_data_module_reports_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "partb.data.cli", None)
    assert main(["prepare"]) == 1
    assert "partb.data.cli" in capsys.readouterr().err


def test_data_commands_do_not_import_torch() -> None:
    script = textwrap.dedent(
        """
        import sys, types
        fake = types.ModuleType("partb.data.cli")
        fake.main = lambda argv=None: 0
        sys.modules["partb.data.cli"] = fake
        from partb.__main__ import main
        assert main(["stats"]) == 0
        assert "torch" not in sys.modules, "torch zaladowany"
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_parser_knows_all_commands() -> None:
    parser = build_parser()
    for argv in (
        ["train", "--spec", "s.json"],
        ["queue", "q.json", "--device", "cpu"],
        ["check-determinism", "--steps", "3", "--real-model", "--sdpa-backend", "flash", "--compile"],
        ["logp", "--run", "base", "--pieces", "p.npy"],
        ["check-config", "configs/runs/base.json"],
    ):
        assert parser.parse_args(argv).command == argv[0]
    with pytest.raises(SystemExit):
        parser.parse_args(["check-determinism", "--sdpa-backend", "xformers"])
    with pytest.raises(SystemExit):
        main(["unknown-command"])


def test_main_sets_cublas_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.delenv("TRITON_DEFAULT_FP_FUSION", raising=False)
    with pytest.raises(SystemExit):
        main(["--help"])
    import os

    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "1"


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "-v", "--spec", "s.json"],
        ["queue", "-v", "q.json"],
        ["queue", "q.json", "--verbose"],
        ["check-determinism", "-v"],
        ["logp", "-v", "--run", "base", "--pieces", "p.npy"],
        ["check-config", "-v"],
    ],
)
def test_verbose_flag_after_core_command(argv: list[str]) -> None:
    assert build_parser().parse_args(argv).verbose is True


def test_verbose_is_off_by_default_for_core_commands() -> None:
    assert build_parser().parse_args(["queue", "q.json"]).verbose is False
    assert build_parser().parse_args(["-v", "queue", "q.json"]).verbose is True


def test_check_determinism_help_describes_every_option(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["check-determinism", "--help"])
    out = capsys.readouterr().out
    assert "domyślnie 30" in out
    assert out.count("experiment.toml") >= 4


def test_train_command_runs_and_then_skips(
    processed: SyntheticProcessed, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_tiny_config(tmp_path / "tiny.toml")
    spec = _spec_file(tmp_path / "spec.json", "cli", removed=[processed.unit_ids["train"][2]])
    argv = ["train", "--spec", str(spec), "--config", str(config), "--device", "cpu"]
    assert main(argv) == 0
    assert (harness.paths.runs_dir() / "cli" / "manifest.json").exists()
    assert "cli" in capsys.readouterr().out
    assert main(argv) == 0


def test_train_command_reports_errors(
    partb_env: PartbEnv, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["train", "--spec", str(tmp_path / "missing.json")]) == 1
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"run_id": "../x", "seed": 0}), encoding="utf-8")
    assert main(["train", "--spec", str(bad)]) == 1
    err = capsys.readouterr().err
    assert "missing.json" in err and "run_id" in err


def test_queue_command(
    processed: SyntheticProcessed,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = write_tiny_config(tmp_path / "tiny.toml")
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps([{"run_id": "q1", "seed": 0}]), encoding="utf-8")
    seen: list[str] = []

    def fake_runner_factory(**kwargs: object) -> harness.Runner:
        def run(spec: harness.RunSpec, spec_file: Path) -> int:
            seen.append(spec.run_id)
            return 5

        return run

    monkeypatch.setattr(harness, "subprocess_runner", fake_runner_factory)
    assert main(["queue", str(queue), "--config", str(config)]) == 1
    assert seen == ["q1"]
    assert "q1" in capsys.readouterr().out


def test_logp_command(
    processed: SyntheticProcessed, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_tiny_config(tmp_path / "tiny.toml")
    common = ["--config", str(config), "--device", "cpu"]
    assert main(["train", "--spec", str(_spec_file(tmp_path / "s.json", "lp")), *common]) == 0
    pieces = tmp_path / "gen.npy"
    np.save(pieces, processed.tokens["heldout"][:, :16])
    assert main(["logp", "--run", "lp", "--pieces", str(pieces), *common]) == 0
    run_dir = harness.paths.runs_dir() / "lp"
    values = logp_store.load_logp(run_dir, pieces)
    cfg = load_config(config)
    model = load_gpt(run_dir / "model.pt", cfg.model, torch.device("cpu"))
    heldout = torch.from_numpy(processed.tokens["heldout"][:, :16].astype(np.int64))
    expected = logp_per_piece(
        model, heldout, bos_id=BOS_ID, pad_id=PAD_ID, batch_size=cfg.eval.logp_batch_size
    )
    np.testing.assert_array_equal(values, expected)
    out = tmp_path / "custom.npy"
    argv = ["logp", "--run", str(run_dir), "--pieces", str(pieces), "--out", str(out), "--batch-size", "1"]
    assert main([*argv, *common]) == 0
    np.testing.assert_allclose(np.load(out), values, rtol=1e-6)
    record = logp_store.read_record(out)
    assert record is not None and record.batch_size == 1
    assert record.pieces_sha256 == sha256_of(pieces)
    printed = capsys.readouterr().out
    assert f"log p {len(values)} utworów" in printed
    assert str(out) in printed


def test_logp_command_keeps_default_file_for_queue_settings(
    processed: SyntheticProcessed, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Inny batch bez --out nie nadpisuje domyślnego logp_<hash>.npy, który czyta kolejka."""
    config = write_tiny_config(tmp_path / "tiny.toml")
    common = ["--config", str(config), "--device", "cpu"]
    assert main(["train", "--spec", str(_spec_file(tmp_path / "s.json", "lpb")), *common]) == 0
    pieces = tmp_path / "gen.npy"
    np.save(pieces, processed.tokens["heldout"][:, :16])
    assert main(["logp", "--run", "lpb", "--pieces", str(pieces), "--batch-size", "1", *common]) == 1
    assert "--out" in capsys.readouterr().err
    assert not list((harness.paths.runs_dir() / "lpb").glob("logp_*.npy"))


def test_train_command_with_pieces_on_finished_run_writes_logp(
    processed: SyntheticProcessed, tmp_path: Path
) -> None:
    config = write_tiny_config(tmp_path / "tiny.toml")
    common = ["--config", str(config), "--device", "cpu"]
    spec = str(_spec_file(tmp_path / "s.json", "done"))
    assert main(["train", "--spec", spec, *common]) == 0
    pieces = tmp_path / "gen.npy"
    np.save(pieces, processed.tokens["heldout"][:, :16])
    assert main(["train", "--spec", spec, "--pieces", str(pieces), *common]) == 0
    values = logp_store.load_logp(harness.paths.runs_dir() / "done", pieces)
    assert values.shape == (processed.tokens["heldout"].shape[0],)


@pytest.mark.parametrize("command", ["train", "queue"])
def test_training_before_prepare_gives_short_error(
    partb_env: PartbEnv, tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    config = write_tiny_config(tmp_path / "tiny.toml")
    if command == "train":
        argv = ["train", "--spec", str(_spec_file(tmp_path / "s.json", "early"))]
    else:
        queue = tmp_path / "q.json"
        queue.write_text(json.dumps([{"run_id": "early", "seed": 0}]), encoding="utf-8")
        argv = ["queue", str(queue)]
    assert main([*argv, "--config", str(config), "--device", "cpu"]) == 1
    captured = capsys.readouterr()
    assert "make prepare" in captured.err + captured.out
    assert "Traceback" not in captured.err + captured.out
    assert not (harness.paths.runs_dir() / "early").exists()


def test_logp_command_refuses_model_that_differs_from_manifest(
    processed: SyntheticProcessed, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_tiny_config(tmp_path / "tiny.toml")
    common = ["--config", str(config), "--device", "cpu"]
    assert main(["train", "--spec", str(_spec_file(tmp_path / "s.json", "cut")), *common]) == 0
    (harness.paths.runs_dir() / "cut" / "model.pt").write_bytes(b"")
    pieces = tmp_path / "gen.npy"
    np.save(pieces, processed.tokens["heldout"][:, :16])
    assert main(["logp", "--run", "cut", "--pieces", str(pieces), *common]) == 1
    assert "model_sha256" in capsys.readouterr().err


def test_logp_command_requires_complete_run(
    processed: SyntheticProcessed, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (harness.paths.runs_dir() / "half").mkdir(parents=True)
    pieces = tmp_path / "gen.npy"
    np.save(pieces, processed.tokens["heldout"][:, :16])
    assert main(["logp", "--run", "half", "--pieces", str(pieces), "--device", "cpu"]) == 1
    assert "manifest" in capsys.readouterr().err


def test_check_determinism_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-determinism", "--device", "cpu", "--steps", "4"]) == 0
    out = capsys.readouterr().out
    assert "IDENTYCZNE" in out
    assert "sha256" in out


def test_check_determinism_exits_1_when_runs_differ(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = iter(
        [
            determinism_check.WorkerResult("a" * 64, "a" * 64, (-1.0,), "cpu", 2, "math", False),
            determinism_check.WorkerResult("b" * 64, "b" * 64, (-1.5,), "cpu", 2, "math", False),
        ]
    )
    monkeypatch.setattr(determinism_check, "spawn_worker", lambda settings, out_dir: next(results))
    assert main(["check-determinism", "--device", "cpu", "--steps", "2"]) == 1
    assert "RÓŻNE" in capsys.readouterr().out


def test_check_config_validates_experiment_and_queue_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check-config"]) == 0
    out = capsys.readouterr().out
    assert "experiment.toml" in out and "base.json" in out
    bad_queue = tmp_path / "bad.json"
    bad_queue.write_text(json.dumps([{"run_id": "a"}]), encoding="utf-8")
    assert main(["check-config", str(bad_queue)]) == 1
    assert "bad.json" in capsys.readouterr().err
    broken = tmp_path / "broken.toml"
    broken.write_text("[train]\nlr = 1e-3\n", encoding="utf-8")
    assert main(["check-config", "--config", str(broken)]) == 1
    assert "brak" in capsys.readouterr().err


def test_leading_verbose_flags_before_data_command_are_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    fake = types.ModuleType("partb.data.cli")
    fake.main = lambda argv=None: calls.append(list(argv or [])) or 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "partb.data.cli", fake)
    assert main(["-v", "download", "--list"]) == 0
    assert main(["-v", "--verbose", "stats"]) == 0
    assert calls == [["-v", "download", "--list"], ["-v", "--verbose", "stats"]]


def test_verbose_flag_before_core_command_still_reaches_core_parser() -> None:
    assert main(["-v", "check-config"]) == 0


def test_missing_data_module_error_names_the_command_not_the_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "partb.data.cli", None)
    assert main(["-v", "prepare"]) == 1
    assert "komendę prepare" in capsys.readouterr().err


def test_real_data_cli_accepts_leading_verbose() -> None:
    assert main(["-v", "download", "--list"]) == 0
