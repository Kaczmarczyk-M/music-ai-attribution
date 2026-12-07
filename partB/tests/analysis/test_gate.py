"""Testy bramki efektu: log p utworów treningowych, szum s1 i spadek po usunięciu."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as functional

from partb import logp_store
from partb.analysis import gate, gate_runs, unit_logp
from partb.dataset import load_processed
from partb.fileio import write_json_atomic
from partb.model import load_gpt
from tests.helpers import BOS_ID, PAD_ID, SyntheticProcessed, tiny_config, write_tiny_config, write_tiny_model

CFG = tiny_config()
CPU = torch.device("cpu")
PROVENANCE = {"config_hash": "c", "data_manifest_sha256": "d", "code_sha256": "k", "device": "cpu"}


def _write_run(runs: Path, run_id: str, *, model_seed: int, seed: int = 0, removed: tuple = ()) -> Path:
    run_dir = runs / run_id
    run_dir.mkdir(parents=True)
    model_sha = write_tiny_model(run_dir / "model.pt", seed=model_seed)
    spec = {"run_id": run_id, "seed": seed, "removed": list(removed), "tags": []}
    manifest = {
        **PROVENANCE,
        "run_id": run_id,
        "spec": spec,
        "model_sha256": model_sha,
        "config": {"eval": {"logp_batch_size": CFG.eval.logp_batch_size}},
    }
    write_json_atomic(run_dir / "manifest.json", manifest)
    return run_dir


def _naive_unit_logp(run_dir: Path, processed: SyntheticProcessed) -> np.ndarray:
    model = load_gpt(run_dir / "model.pt", CFG.model, CPU).eval()
    windows = load_processed(CFG.model.block_size, processed.directory).train.windows
    with torch.no_grad():
        logits = model(windows[:, :-1])
    nll = functional.cross_entropy(logits.transpose(1, 2), windows[:, 1:], reduction="none")
    per_unit = nll.reshape(len(processed.unit_ids["train"]), -1)
    return (-per_unit.double().mean(dim=1)).numpy()


def test_unit_mean_logp_matches_cross_entropy(tmp_path: Path, processed: SyntheticProcessed) -> None:
    run_dir = _write_run(tmp_path / "runs", "base", model_seed=0)
    model = load_gpt(run_dir / "model.pt", CFG.model, CPU)
    train = load_processed(CFG.model.block_size, processed.directory).train
    values = unit_logp.unit_mean_logp(model, train, batch_size=3)
    assert values.dtype == np.float64
    assert values.shape == (8,)
    np.testing.assert_allclose(values, _naive_unit_logp(run_dir, processed), rtol=0, atol=1e-5)


def test_cached_unit_logp_writes_and_reuses(
    tmp_path: Path, processed: SyntheticProcessed, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _write_run(tmp_path / "runs", "base", model_seed=0)
    cache = tmp_path / "unit_logp"
    data = load_processed(CFG.model.block_size, processed.directory)
    first = unit_logp.cached_unit_logp(
        run_dir, cache, model_cfg=CFG.model, data=data, batch_size=3, device=CPU
    )
    record = json.loads((cache / "base.json").read_text(encoding="utf-8"))
    assert record["model_sha256"] == json.loads((run_dir / "manifest.json").read_text())["model_sha256"]
    assert record["train_unit_ids"] == list(processed.unit_ids["train"])
    np.testing.assert_array_equal(np.load(cache / "base.npy"), first)

    def must_not_compute(*args: object, **kwargs: object) -> None:
        raise AssertionError("wynik powinien przyjść z pamięci")

    monkeypatch.setattr(unit_logp, "unit_mean_logp", must_not_compute)
    again = unit_logp.cached_unit_logp(
        run_dir, cache, model_cfg=CFG.model, data=data, batch_size=3, device=CPU
    )
    np.testing.assert_array_equal(again, first)


def test_cached_unit_logp_recomputes_for_new_model(tmp_path: Path, processed: SyntheticProcessed) -> None:
    runs = tmp_path / "runs"
    cache = tmp_path / "unit_logp"
    data = load_processed(CFG.model.block_size, processed.directory)
    run_dir = _write_run(runs, "base", model_seed=0)
    first = unit_logp.cached_unit_logp(
        run_dir, cache, model_cfg=CFG.model, data=data, batch_size=3, device=CPU
    )
    (run_dir / "model.pt").unlink()
    (run_dir / "manifest.json").unlink()
    run_dir.rmdir()
    run_dir = _write_run(runs, "base", model_seed=5)
    second = unit_logp.cached_unit_logp(
        run_dir, cache, model_cfg=CFG.model, data=data, batch_size=3, device=CPU
    )
    assert not np.allclose(first, second)


def test_read_run_rejects_changed_model(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path / "runs", "base", model_seed=0)
    write_tiny_model(run_dir / "model.pt", seed=9)
    with pytest.raises(ValueError, match="model_sha256"):
        gate_runs.read_run(run_dir)


def test_check_same_provenance(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    base = gate_runs.read_run(_write_run(runs, "base", model_seed=0))
    other = gate_runs.read_run(_write_run(runs, "s1", model_seed=1, seed=1))
    gate_runs.check_same_provenance((base, other))
    changed = gate_runs.RunInfo(
        other.run_id, other.run_dir, other.model_sha256, other.seed, other.removed, {}
    )
    with pytest.raises(ValueError, match="config_hash"):
        gate_runs.check_same_provenance((base, changed))


def _synthetic(drop: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[gate.RandomRun, ...]]:
    rng = np.random.default_rng(0)
    units = np.arange(100, 300)
    base = rng.normal(-2.0, 0.3, size=units.size)
    alt = base + rng.normal(0.0, 0.01, size=units.size)
    runs = []
    for number in range(3):
        removed = tuple(int(unit) for unit in rng.choice(units, size=10, replace=False))
        retrained = base + rng.normal(0.0, 0.01, size=units.size)
        retrained = np.where(np.isin(units, removed), retrained - drop, retrained)
        runs.append(gate.RandomRun(f"R{number + 1}", retrained, removed))
    return units, base, alt, tuple(runs)


def test_effect_summary_passes_with_clear_drop() -> None:
    units, base, alt, runs = _synthetic(drop=0.1)
    summary = gate.effect_summary(units, base, alt, runs, threshold_sd=2.0)
    noise = alt - base
    assert summary["noise"]["sd"] == pytest.approx(float(np.std(noise, ddof=1)))
    first = summary["random_runs"][0]
    drop = base - runs[0].unit_logp
    mask = np.isin(units, runs[0].removed)
    assert first["removed_median_drop"] == pytest.approx(float(np.median(drop[mask])))
    assert first["kept_median_drop"] == pytest.approx(float(np.median(drop[~mask])))
    assert first["n_removed"] == 10
    assert first["passed"] is True
    assert summary["pooled"]["n_removed"] == 30
    assert summary["pooled"]["passed"] is True
    assert summary["all_runs_passed"] is True
    assert summary["passed"] is True


def test_effect_summary_fails_without_drop() -> None:
    units, base, alt, runs = _synthetic(drop=0.0)
    summary = gate.effect_summary(units, base, alt, runs, threshold_sd=2.0)
    assert summary["pooled"]["passed"] is False
    assert summary["passed"] is False
    assert abs(summary["pooled"]["gap_in_noise_sd"]) < 2.0


def test_effect_summary_rejects_unknown_removed_unit() -> None:
    units, base, alt, runs = _synthetic(drop=0.1)
    bad = gate.RandomRun("R9", runs[0].unit_logp, (1,))
    with pytest.raises(ValueError, match="spoza"):
        gate.effect_summary(units, base, alt, (bad,), threshold_sd=2.0)


def _pieces(path: Path) -> Path:
    np.save(path, np.random.default_rng(1).integers(3, 40, size=(5, 16)).astype(np.uint16))
    return path


def _logp(run_dir: Path, pieces: Path) -> None:
    logp_store.ensure_logp(
        run_dir,
        CFG.model,
        pieces,
        bos_id=BOS_ID,
        pad_id=PAD_ID,
        batch_size=CFG.eval.logp_batch_size,
        device=CPU,
    )


def test_repeat_check(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    pieces = _pieces(tmp_path / "generated.npy")
    base, same, other = (
        _write_run(runs, run_id, model_seed=seed) for run_id, seed in (("base", 0), ("rep", 0), ("o", 3))
    )
    for run_dir in (base, same, other):
        _logp(run_dir, pieces)
    ok = gate.repeat_check(base, same, pieces, tolerance=1e-4)
    assert ok["max_abs_diff"] == 0.0
    assert ok["passed"] is True
    assert ok["n_pieces"] == 5
    bad = gate.repeat_check(base, other, pieces, tolerance=1e-4)
    assert bad["passed"] is False


def test_main_writes_effect_json(tmp_path: Path, partb_env: object, processed: SyntheticProcessed) -> None:
    runs = partb_env.runs_dir  # type: ignore[attr-defined]
    config = write_tiny_config(tmp_path / "experiment.toml")
    pieces = _pieces(tmp_path / "generated.npy")
    train = processed.unit_ids["train"]
    for run_id, seed in (("base", 0), ("base-repeat", 0)):
        _logp(_write_run(runs, run_id, model_seed=seed), pieces)
    _write_run(runs, "s1", model_seed=1, seed=1)
    _write_run(runs, "R1", model_seed=2, removed=tuple(sorted(train[:2])))
    _write_run(runs, "R2", model_seed=3, removed=tuple(sorted(train[3:5])))
    out = tmp_path / "gate" / "effect.json"
    argv = ["--config", str(config), "--pieces", str(pieces), "--out", str(out), "--device", "cpu"]
    argv += ["--random", "R1", "R2", "--cache-dir", str(tmp_path / "unit_logp"), "--k", "2"]
    code = gate.main(argv)
    result = json.loads(out.read_text(encoding="utf-8"))
    assert code == (0 if result["passed"] else 1)
    assert result["repeat"]["passed"] is True
    assert [run["run_id"] for run in result["effect"]["random_runs"]] == ["R1", "R2"]
    assert result["runs"]["base"]["model_sha256"]
    assert result["runs"]["base-repeat"]["removed"] == []
    assert result["passed"] == (result["effect"]["passed"] and result["repeat"]["passed"])


def _info(run_id: str, seed: int, removed: tuple[int, ...] = (), device: str = "cpu") -> gate_runs.RunInfo:
    provenance = {**PROVENANCE, "device": device}
    return gate_runs.RunInfo(run_id, Path(run_id), "m" * 64, seed, removed, provenance)


def _gate_runs(**changes: gate_runs.RunInfo) -> dict[str, gate_runs.RunInfo]:
    runs = {
        "base": _info("base", 0),
        "repeat": _info("base-repeat", 0),
        "alt": _info("s1", 1),
        "R1": _info("R1", 0, (1, 2)),
        "R2": _info("R2", 0, (3, 4)),
    }
    return {**runs, **changes}


def _check(runs: dict[str, gate_runs.RunInfo]) -> None:
    gate_runs.check_specs(
        runs["base"], runs["repeat"], runs["alt"], (runs["R1"], runs["R2"]), train_seed=0, seed_alt=1, k=2
    )


def test_check_specs_accepts_gate_runs() -> None:
    _check(_gate_runs())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"base": _info("base", 5)}, "base"),
        ({"repeat": _info("base-repeat", 0, (1,))}, "base-repeat"),
        ({"alt": _info("s1", 0)}, "s1"),
        ({"alt": _info("s1", 1, (1, 2))}, "s1"),
        ({"R1": _info("R1", 1, (1, 2))}, "R1"),
        ({"R2": _info("R2", 0, (3,))}, "R2"),
    ],
)
def test_check_specs_rejects_wrong_kind(change: dict[str, gate_runs.RunInfo], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _check(_gate_runs(**change))


def test_main_rejects_repeat_with_removed_units(
    tmp_path: Path, partb_env: object, processed: SyntheticProcessed
) -> None:
    runs = partb_env.runs_dir  # type: ignore[attr-defined]
    config = write_tiny_config(tmp_path / "experiment.toml")
    pieces = _pieces(tmp_path / "generated.npy")
    train = processed.unit_ids["train"]
    _logp(_write_run(runs, "base", model_seed=0), pieces)
    _logp(_write_run(runs, "base-repeat", model_seed=0, removed=tuple(sorted(train[:2]))), pieces)
    _write_run(runs, "s1", model_seed=1, seed=1)
    _write_run(runs, "R1", model_seed=2, removed=tuple(sorted(train[:2])))
    out = tmp_path / "gate" / "effect.json"
    argv = ["--config", str(config), "--pieces", str(pieces), "--out", str(out), "--device", "cpu"]
    argv += ["--random", "R1", "--cache-dir", str(tmp_path / "unit_logp"), "--k", "2"]
    assert gate.main(argv) == 1
    assert not out.exists()
