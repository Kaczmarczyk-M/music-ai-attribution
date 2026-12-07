"""Testy przebiegów, manifestu i kolejki z wznawianiem."""

import io
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from partb import harness, logp_store
from partb import manifest as run_manifest
from partb.code_hash import code_sha256
from partb.config import Config, config_hash, config_to_dict, load_config
from partb.fileio import write_json_atomic
from partb.train import resolve_device
from tests.helpers import PartbEnv, SyntheticProcessed, sha256_of, write_tiny_config, write_tiny_model


def _spec(
    run_id: str, seed: int = 0, removed: tuple[int, ...] = (), tags: tuple[str, ...] = ()
) -> harness.RunSpec:
    return harness.RunSpec(run_id=run_id, seed=seed, removed=removed, tags=tags)


def _write_queue(path: Path, specs: list[harness.RunSpec]) -> Path:
    path.write_text(json.dumps([spec.to_dict() for spec in specs]), encoding="utf-8")
    return path


def _fake_manifest(
    spec: harness.RunSpec, config_path: Path, device: str = "auto", **extra: object
) -> dict[str, object]:
    """Manifest z bieżącym pochodzeniem i hashem model.pt, który musi już leżeć w katalogu przebiegu."""
    run_dir = harness.paths.runs_dir() / spec.run_id
    cfg = load_config(config_path)
    return {
        "run_id": spec.run_id,
        "spec_hash": spec.spec_hash(),
        **harness.current_provenance(cfg, device),
        "device": str(resolve_device(device)),
        "config": config_to_dict(cfg),
        "model_sha256": sha256_of(run_dir / "model.pt"),
        **extra,
    }


def _complete(spec: harness.RunSpec, config_path: Path, **extra: object) -> Path:
    run_dir = harness.paths.runs_dir() / spec.run_id
    run_dir.mkdir(parents=True)
    write_json_atomic(run_dir / "spec.json", spec.to_dict())
    write_tiny_model(run_dir / "model.pt")
    write_json_atomic(run_dir / "manifest.json", _fake_manifest(spec, config_path, **extra))
    return run_dir


class FakeRunner:
    """Zamiast procesu z treningiem zapisuje małe wagi i gotowy manifest albo zwraca błąd."""

    def __init__(
        self, config_path: Path, fail: frozenset[str] = frozenset(), device: str = "auto", **extra: object
    ) -> None:
        self.config_path = config_path
        self.device = device
        self.fail = fail
        self.extra = extra
        self.calls: list[tuple[str, bool, dict]] = []

    def __call__(self, spec: harness.RunSpec, spec_file: Path) -> int:
        run_dir = harness.paths.runs_dir() / spec.run_id
        self.calls.append((spec.run_id, run_dir.exists(), json.loads(spec_file.read_text(encoding="utf-8"))))
        run_dir.mkdir(parents=True)
        write_json_atomic(run_dir / "spec.json", spec.to_dict())
        if spec.run_id in self.fail:
            return 3
        write_tiny_model(run_dir / "model.pt")
        write_json_atomic(
            run_dir / "manifest.json", _fake_manifest(spec, self.config_path, self.device, **self.extra)
        )
        return 0


def test_run_spec_validation_and_normalisation() -> None:
    spec = harness.RunSpec.from_dict(
        {"run_id": "r01", "seed": 4, "removed": [30, 10, 20], "tags": ["random"]}
    )
    assert spec.removed == (10, 20, 30)
    assert spec.to_dict() == {"run_id": "r01", "seed": 4, "removed": [10, 20, 30], "tags": ["random"]}
    assert harness.RunSpec.from_dict(spec.to_dict()) == spec
    assert harness.RunSpec.from_dict({"run_id": "base", "seed": 0}) == _spec("base")
    for bad in (
        {"run_id": "../x", "seed": 0},
        {"run_id": "", "seed": 0},
        {"run_id": ".hidden", "seed": 0},
        {"run_id": "a", "seed": -1},
        {"run_id": "a", "seed": True},
        {"run_id": "a", "seed": 0, "removed": [1, 1]},
        {"run_id": "a", "seed": 0, "removed": "1,2"},
        {"run_id": "a", "seed": 0, "tags": [1]},
        {"run_id": "a", "seed": 0, "extra": 1},
        {"seed": 0},
    ):
        with pytest.raises(ValueError):
            harness.RunSpec.from_dict(bad)
    with pytest.raises(ValueError, match="posortowane"):
        harness.RunSpec(run_id="a", seed=0, removed=(2, 1))


def test_spec_hash_covers_run_id_seed_and_removed_but_not_tags() -> None:
    base = _spec("r1", seed=0, removed=(1, 2))
    assert base.spec_hash() == _spec("r1", seed=0, removed=(1, 2), tags=("x",)).spec_hash()
    assert base.spec_hash() != _spec("r2", seed=0, removed=(1, 2)).spec_hash()
    assert base.spec_hash() != _spec("r1", seed=1, removed=(1, 2)).spec_hash()
    assert base.spec_hash() != _spec("r1", seed=0, removed=(1, 3)).spec_hash()
    assert len(base.spec_hash()) == 64


def test_shipped_base_queue_matches_config() -> None:
    specs = harness.load_queue(harness.paths.CONFIGS_DIR / "runs" / "base.json")
    assert [spec.run_id for spec in specs] == ["base"]
    assert specs[0].seed == load_config().train.seed
    assert specs[0].removed == ()


def test_load_queue(tmp_path: Path) -> None:
    path = _write_queue(tmp_path / "q.json", [_spec("a"), _spec("b", removed=(5,))])
    assert harness.load_queue(path) == (_spec("a"), _spec("b", removed=(5,)))
    path.write_text(json.dumps([_spec("a").to_dict(), _spec("a", seed=2).to_dict()]), encoding="utf-8")
    with pytest.raises(ValueError, match="a"):
        harness.load_queue(path)
    path.write_text(json.dumps({"run_id": "a"}), encoding="utf-8")
    with pytest.raises(ValueError, match="listą"):
        harness.load_queue(path)
    path.write_text(json.dumps([{"run_id": "a", "seed": 0}, {"run_id": "b"}]), encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[1\]"):
        harness.load_queue(path)


def test_is_complete(partb_env: PartbEnv, tmp_path: Path) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    spec = _spec("base")
    run_dir = harness.paths.runs_dir() / "base"
    assert not harness.is_complete(run_dir, spec)
    run_dir.mkdir(parents=True)
    assert not harness.is_complete(run_dir, spec)
    write_tiny_model(run_dir / "model.pt")
    write_json_atomic(run_dir / "manifest.json", _fake_manifest(spec, config_path))
    assert harness.is_complete(run_dir, spec)
    assert not harness.is_complete(run_dir, _spec("base", seed=9))
    (run_dir / "manifest.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest.json"):
        harness.is_complete(run_dir, spec)


def test_remove_partial_refuses_unsafe_targets(partb_env: PartbEnv, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(RuntimeError, match="spoza"):
        harness.remove_partial(outside)
    inside = harness.paths.runs_dir() / "done"
    inside.mkdir(parents=True)
    (inside / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest"):
        harness.remove_partial(inside)
    assert inside.exists() and outside.exists()


def test_queue_resumes_with_one_complete_and_one_partial_run(
    processed: SyntheticProcessed, tmp_path: Path
) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    specs = [_spec("done"), _spec("partial", removed=(7,)), _spec("fresh", seed=1)]
    queue = _write_queue(tmp_path / "queue.json", specs)
    done_dir = _complete(specs[0], config_path)
    partial_dir = harness.paths.runs_dir() / "partial"
    partial_dir.mkdir(parents=True)
    (partial_dir / "model.pt").write_bytes(b"half written")

    runner = FakeRunner(config_path)
    report = harness.run_queue(queue, config_path=config_path, runner=runner)
    assert report.ok
    assert report.completed == ("partial", "fresh")
    assert report.skipped == ("done",)
    assert [(run_id, existed) for run_id, existed, _ in runner.calls] == [
        ("partial", False),
        ("fresh", False),
    ]
    assert runner.calls[0][2] == specs[1].to_dict()
    assert (partial_dir / "model.pt").read_bytes() != b"half written"
    assert (done_dir / "spec.json").exists()

    again = FakeRunner(config_path)
    second = harness.run_queue(queue, config_path=config_path, runner=again)
    assert again.calls == []
    assert second.skipped == ("done", "partial", "fresh")


def test_queue_stops_at_first_failure_and_resumes(processed: SyntheticProcessed, tmp_path: Path) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    specs = [_spec("a"), _spec("b"), _spec("c")]
    queue = _write_queue(tmp_path / "queue.json", specs)
    failing = FakeRunner(config_path, fail=frozenset({"b"}))
    report = harness.run_queue(queue, config_path=config_path, runner=failing)
    assert not report.ok
    assert report.failed == "b"
    assert report.completed == ("a",)
    assert "b" in report.message and "3" in report.message
    assert "kodem 3. Log:" in report.message and ". Ponowne uruchomienie" in report.message
    assert ".." not in report.message
    assert [call[0] for call in failing.calls] == ["a", "b"]

    fixed = FakeRunner(config_path)
    resumed = harness.run_queue(queue, config_path=config_path, runner=fixed)
    assert resumed.ok
    assert [call[0] for call in fixed.calls] == ["b", "c"]
    assert resumed.skipped == ("a",)


def test_runner_exit_zero_without_manifest_is_a_failure(
    processed: SyntheticProcessed, tmp_path: Path
) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    queue = _write_queue(tmp_path / "queue.json", [_spec("a")])
    report = harness.run_queue(queue, config_path=config_path, runner=lambda spec, spec_file: 0)
    assert report.failed == "a"
    assert "manifest" in report.message


def test_queue_refuses_conflicting_or_foreign_runs(processed: SyntheticProcessed, tmp_path: Path) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    spec = _spec("a")
    run_dir = _complete(_spec("a", seed=5), config_path)
    queue = _write_queue(tmp_path / "queue.json", [spec])
    report = harness.run_queue(queue, config_path=config_path, runner=FakeRunner(config_path))
    assert report.failed == "a"
    assert "spec_hash" in report.message
    assert (run_dir / "manifest.json").exists()

    other = _spec("b")
    _complete(other, config_path, config_hash="0" * 64)
    queue_b = _write_queue(tmp_path / "queue_b.json", [other])
    report_b = harness.run_queue(queue_b, config_path=config_path, runner=FakeRunner(config_path))
    assert report_b.failed == "b"
    assert "config_hash" in report_b.message


def test_queue_lock_blocks_a_second_queue(processed: SyntheticProcessed, tmp_path: Path) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    queue = _write_queue(tmp_path / "queue.json", [_spec("a")])
    with harness.queue_lock(harness.paths.runs_dir()), pytest.raises(harness.QueueLockedError):
        harness.run_queue(queue, config_path=config_path, runner=FakeRunner(config_path))
    assert harness.run_queue(queue, config_path=config_path, runner=FakeRunner(config_path)).ok


def _check_manifest_fields(
    manifest: dict, spec: harness.RunSpec, cfg: Config, processed: SyntheticProcessed, pieces_path: Path
) -> None:
    run_dir = harness.paths.runs_dir() / spec.run_id
    assert manifest["run_id"] == spec.run_id
    assert manifest["spec_hash"] == spec.spec_hash()
    assert manifest["config_hash"] == config_hash(cfg)
    assert manifest["config"]["train"]["seed"] == cfg.train.seed
    assert manifest["seed"] == spec.seed
    assert manifest["data_manifest_sha256"] == sha256_of(processed.directory / "manifest.json")
    assert manifest["model_sha256"] == sha256_of(run_dir / "model.pt")
    logp_path = logp_store.default_logp_path(run_dir, sha256_of(pieces_path))
    assert manifest["logp_file"] == logp_path.name
    assert manifest["logp_sha256"] == sha256_of(logp_path)
    assert manifest["pieces_sha256"] == sha256_of(pieces_path)
    assert logp_store.read_record(logp_path).model_sha256 == manifest["model_sha256"]
    assert manifest["code_sha256"] == code_sha256()
    assert manifest["git_diff_sha256"] is None or len(manifest["git_diff_sha256"]) == 64
    assert manifest["grad_clip"]["clipped_steps"] >= 0
    assert len(manifest["grad_clip"]["clipped_per_epoch"]) == 1
    assert manifest["torch_version"] == torch.__version__
    assert manifest["cuda_version"] == torch.version.cuda
    assert manifest["device"] == "cpu"
    assert isinstance(manifest["device_name"], str) and manifest["device_name"]
    assert manifest["determinism"]["deterministic_algorithms"] is True
    assert manifest["git_commit"] is None or len(manifest["git_commit"]) == 40
    assert manifest["git_dirty"] in (None, True, False)
    started = datetime.fromisoformat(manifest["started_utc"])
    finished = datetime.fromisoformat(manifest["finished_utc"])
    assert started.utcoffset() is not None and finished >= started
    assert manifest["duration_s"] >= 0
    assert np.isfinite(manifest["final_train_loss"]) and np.isfinite(manifest["val_loss"])
    assert manifest["steps"] == 4


def test_execute_run_writes_spec_first_and_full_manifest_last(
    processed: SyntheticProcessed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(write_tiny_config(tmp_path / "tiny.toml"))
    spec = _spec("r1", seed=3, removed=(processed.unit_ids["train"][0],))
    run_dir = harness.paths.runs_dir() / "r1"
    pieces_path = tmp_path / "gen.npy"
    np.save(pieces_path, processed.tokens["heldout"][:, :16])
    real_train = harness.train_run
    writes: list[str] = []
    real_write = harness.write_json_atomic

    def checking_train(*args: object, **kwargs: object) -> object:
        assert (run_dir / "spec.json").exists()
        assert not (run_dir / "manifest.json").exists()
        return real_train(*args, **kwargs)

    def recording_write(path: Path, obj: object) -> None:
        writes.append(Path(path).name)
        if Path(path).name == "manifest.json":
            assert (run_dir / "model.pt").exists()
            assert [p for p in run_dir.glob("logp_*.json")]
        real_write(path, obj)

    monkeypatch.setattr(harness, "train_run", checking_train)
    monkeypatch.setattr(harness, "write_json_atomic", recording_write)
    manifest = harness.execute_run(spec, cfg, device="cpu", pieces=pieces_path)

    assert writes == ["spec.json", "manifest.json"]
    assert json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")) == manifest
    assert json.loads((run_dir / "spec.json").read_text(encoding="utf-8")) == spec.to_dict()
    _check_manifest_fields(manifest, spec, cfg, processed, pieces_path)
    assert (run_dir / "train.log").exists()
    assert harness.is_complete(run_dir, spec)


def test_execute_run_without_pieces_has_null_logp_and_skips_when_done(
    processed: SyntheticProcessed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(write_tiny_config(tmp_path / "tiny.toml"))
    spec = _spec("base")
    first = harness.execute_run(spec, cfg, device="cpu")
    assert first["logp_sha256"] is None and first["pieces_sha256"] is None

    def must_not_train(*args: object, **kwargs: object) -> None:
        raise AssertionError("gotowy przebieg nie powinien trenować ponownie")

    monkeypatch.setattr(harness, "train_run", must_not_train)
    assert harness.execute_run(spec, cfg, device="cpu") == first


def test_execute_run_replaces_partial_dir(processed: SyntheticProcessed, tmp_path: Path) -> None:
    cfg = load_config(write_tiny_config(tmp_path / "tiny.toml"))
    run_dir = harness.paths.runs_dir() / "base"
    run_dir.mkdir(parents=True)
    (run_dir / "junk.txt").write_text("x", encoding="utf-8")
    harness.execute_run(_spec("base"), cfg, device="cpu")
    assert not (run_dir / "junk.txt").exists()
    assert (run_dir / "manifest.json").exists()


def test_failed_run_logs_traceback_and_stays_partial(
    processed: SyntheticProcessed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pełny ślad trafia do train.log. Na konsolę idzie krótki komunikat, ślad tylko z -v."""
    cfg = load_config(write_tiny_config(tmp_path / "tiny.toml"))

    def exploding_train(*args: object, **kwargs: object) -> None:
        raise RuntimeError("awaria w trakcie treningu")

    monkeypatch.setattr(harness, "train_run", exploding_train)
    console = io.StringIO()
    handler = logging.StreamHandler(console)
    logging.getLogger().addHandler(handler)
    try:
        with pytest.raises(RuntimeError, match="awaria"):
            harness.execute_run(_spec("boom"), cfg, device="cpu")
    finally:
        logging.getLogger().removeHandler(handler)
    assert "awaria w trakcie treningu" in console.getvalue()
    assert "Traceback" not in console.getvalue()
    run_dir = harness.paths.runs_dir() / "boom"
    log_text = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "Traceback" in log_text and "awaria w trakcie treningu" in log_text
    assert (run_dir / "spec.json").exists()
    assert not (run_dir / "manifest.json").exists()
    assert not harness.is_complete(run_dir, _spec("boom"))


def test_git_state_without_git_is_null(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from partb import manifest as run_manifest

    assert run_manifest.git_state(tmp_path) == (None, None)

    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(run_manifest.subprocess, "run", missing)
    assert run_manifest.git_state(run_manifest.paths.PARTB_ROOT) == (None, None)


def test_queue_runs_real_subprocess_with_tiny_config(processed: SyntheticProcessed, tmp_path: Path) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    spec = _spec("sub", removed=(processed.unit_ids["train"][1],))
    queue = _write_queue(tmp_path / "queue.json", [spec])
    report = harness.run_queue(queue, config_path=config_path, device="cpu")
    assert report.ok, report.message
    assert report.completed == ("sub",)
    run_dir = harness.paths.runs_dir() / "sub"
    assert harness.is_complete(run_dir, spec)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["determinism"]["cublas_workspace_config"] == ":4096:8"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("code_sha256", "0" * 64),
        ("torch_version", "1.0.0"),
        ("cuda_version", "99.9"),
        ("device_name", "inna karta"),
        ("data_manifest_sha256", "1" * 64),
    ],
)
def test_queue_refuses_finished_run_from_other_code_or_environment(
    processed: SyntheticProcessed, tmp_path: Path, key: str, value: str
) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    spec = _spec("base")
    _complete(spec, config_path, **{key: value})
    report = harness.run_queue(
        _write_queue(tmp_path / "q.json", [spec]), config_path=config_path, runner=FakeRunner(config_path)
    )
    assert report.failed == "base"
    assert key in report.message


def test_queue_refuses_old_manifest_without_code_hash(processed: SyntheticProcessed, tmp_path: Path) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    spec = _spec("base")
    run_dir = _complete(spec, config_path)
    old = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    write_json_atomic(run_dir / "manifest.json", {k: v for k, v in old.items() if k != "code_sha256"})
    report = harness.run_queue(
        _write_queue(tmp_path / "q.json", [spec]), config_path=config_path, runner=FakeRunner(config_path)
    )
    assert report.failed == "base" and "code_sha256" in report.message


def test_queue_detects_code_edit_during_the_queue(processed: SyntheticProcessed, tmp_path: Path) -> None:
    """Przebieg wykonany już po zmianie kodu na dysku zatrzymuje kolejkę."""
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    queue = _write_queue(tmp_path / "q.json", [_spec("r1")])
    runner = FakeRunner(config_path, code_sha256="2" * 64)
    report = harness.run_queue(queue, config_path=config_path, runner=runner)
    assert report.failed == "r1" and "code_sha256" in report.message


def test_execute_run_checks_provenance_of_finished_run(
    processed: SyntheticProcessed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    cfg = load_config(config_path)
    harness.execute_run(_spec("base"), cfg, device="cpu")
    changed = load_config(write_tiny_config(tmp_path / "other.toml", lr=2e-3))
    with pytest.raises(harness.RunConflictError, match="config_hash"):
        harness.execute_run(_spec("base"), changed, device="cpu")
    monkeypatch.setattr(run_manifest, "code_sha256", lambda: "3" * 64)
    with pytest.raises(harness.RunConflictError, match="code_sha256"):
        harness.execute_run(_spec("base"), cfg, device="cpu")


def test_damaged_model_makes_run_unfinished_and_queue_retrains(
    processed: SyntheticProcessed, tmp_path: Path
) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    spec = _spec("base")
    run_dir = _complete(spec, config_path)
    assert harness.is_complete(run_dir, spec)
    (run_dir / "model.pt").write_bytes(b"")
    assert not harness.is_complete(run_dir, spec)
    runner = FakeRunner(config_path)
    report = harness.run_queue(
        _write_queue(tmp_path / "q.json", [spec]), config_path=config_path, runner=runner
    )
    assert report.ok and report.completed == ("base",)
    assert [call[0] for call in runner.calls] == ["base"]
    (run_dir / "model.pt").unlink()
    assert not harness.is_complete(run_dir, spec)


def _pieces_file(path: Path, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    np.save(path, rng.integers(3, 40, size=(4, 16)).astype(np.uint16))
    return path


def test_queue_with_other_pieces_computes_logp_for_finished_runs(
    processed: SyntheticProcessed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = write_tiny_config(tmp_path / "tiny.toml")
    queue = _write_queue(tmp_path / "q.json", [_spec("base"), _spec("r1", removed=(5,))])
    runner = FakeRunner(config_path, device="cpu")
    assert harness.run_queue(queue, config_path=config_path, device="cpu", runner=runner).ok
    pieces_a = _pieces_file(tmp_path / "pieces.npy", seed=1)
    first = harness.run_queue(queue, config_path=config_path, pieces=pieces_a, device="cpu")
    assert first.ok and first.skipped == ("base", "r1")
    runs = harness.paths.runs_dir()
    logp_a = {run_id: logp_store.load_logp(runs / run_id, pieces_a) for run_id in ("base", "r1")}

    pieces_b = _pieces_file(tmp_path / "pieces.npy", seed=2)
    second = harness.run_queue(queue, config_path=config_path, pieces=pieces_b, device="cpu")
    assert second.ok
    for run_id in ("base", "r1"):
        run_dir = harness.paths.runs_dir() / run_id
        new = logp_store.load_logp(run_dir, pieces_b)
        assert not np.array_equal(new, logp_a[run_id])
        assert len(list(run_dir.glob("logp_*.npy"))) == 2

    def must_not_compute(*args: object, **kwargs: object) -> None:
        raise AssertionError("ważny log p nie powinien być liczony ponownie")

    monkeypatch.setattr(logp_store, "logp_for_run", must_not_compute)
    assert harness.run_queue(queue, config_path=config_path, pieces=pieces_b, device="cpu").ok
