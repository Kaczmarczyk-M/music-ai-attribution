"""Testy wczytania retreningów do kroku 19 i polecenia verdict na małych prawdziwych modelach."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from partb import logp_store
from partb.analysis import pieces, queues, verdict
from partb.analysis.verdict_data import complete_pieces, load_retrain_set, top20_run_id
from partb.fileio import write_json_atomic
from partb.harness import RunSpec
from tests.helpers import BOS_ID, PAD_ID, SyntheticProcessed, tiny_config, write_tiny_config, write_tiny_model

CFG = tiny_config()
PROVENANCE = {"config_hash": "c", "data_manifest_sha256": "d", "code_sha256": "k", "device": "cpu"}
METHODS = ("gradcos", "clamp3", "ngram")


def _write_run(runs: Path, spec: RunSpec, model_seed: int, generated: Path) -> Path:
    run_dir = runs / spec.run_id
    run_dir.mkdir(parents=True)
    model_sha = write_tiny_model(run_dir / "model.pt", seed=model_seed)
    manifest = {
        **PROVENANCE,
        "run_id": spec.run_id,
        "spec": spec.to_dict(),
        "model_sha256": model_sha,
        "config": {"eval": {"logp_batch_size": CFG.eval.logp_batch_size}},
    }
    write_json_atomic(run_dir / "manifest.json", manifest)
    logp_store.ensure_logp(
        run_dir,
        CFG.model,
        generated,
        bos_id=BOS_ID,
        pad_id=PAD_ID,
        batch_size=CFG.eval.logp_batch_size,
        device=torch.device("cpu"),
    )
    return run_dir


def _experiment(tmp_path: Path, runs: Path, train: tuple[int, ...], n_random: int, n_done: int) -> dict:
    generated = tmp_path / "generated.npy"
    np.save(generated, np.random.default_rng(1).integers(3, 40, size=(6, 16)).astype(np.uint16))
    pieces_json = tmp_path / "pieces.json"
    record = pieces.build_record(generated, n_generated=6, length=16, n_select=3, seed=2)
    pieces.write_record(record, pieces_json)
    indices = tuple(record["indices"])
    random = queues.random_specs(train, n_runs=n_random, k=2, draw_seed=4, train_seed=0)
    top = [
        RunSpec(top20_run_id(m, p), 0, tuple(sorted(train[i : i + 2])), ("top20",))
        for p in indices
        for i, m in enumerate(METHODS)
    ]
    seeds = iter(range(1, 100))
    _write_run(runs, RunSpec("base", 0), 0, generated)
    for spec in (*random, *top[: 3 * n_done]):
        _write_run(runs, spec, next(seeds), generated)
    queue_dir = tmp_path / "queues"
    queues.write_queue(random, queue_dir / "random.json")
    queues.write_queue(tuple(top), queue_dir / "top20.json")
    return {
        "generated": generated,
        "pieces": pieces_json,
        "indices": indices,
        "queues": queue_dir,
        "top": top,
    }


def test_load_retrain_set_uses_completed_prefix(
    tmp_path: Path, partb_env: object, processed: SyntheticProcessed
) -> None:
    runs = partb_env.runs_dir  # type: ignore[attr-defined]
    exp = _experiment(tmp_path, runs, processed.unit_ids["train"], n_random=3, n_done=2)
    data = load_retrain_set(
        runs_dir=runs,
        generated=exp["generated"],
        indices=exp["indices"],
        methods=METHODS,
        random_queue=queues.load_queue(exp["queues"] / "random.json"),
        top20_queue=exp["top"],
    )
    assert data.pieces == exp["indices"][:2] and data.pending == exp["indices"][2:]
    assert data.random_ids == ("R1", "R2", "R3")
    assert data.random_drops.shape == (3, 6)
    assert data.method_drops["clamp3"].shape == (2, 6)
    base = logp_store.load_logp(runs / "base", exp["generated"])
    r1 = logp_store.load_logp(runs / "R1", exp["generated"])
    np.testing.assert_allclose(data.random_drops[0], base - r1)
    assert "base" in data.runs and data.runs["R1"]["seed"] == 0


def test_load_retrain_set_rejects_spec_mismatch(
    tmp_path: Path, partb_env: object, processed: SyntheticProcessed
) -> None:
    runs = partb_env.runs_dir  # type: ignore[attr-defined]
    exp = _experiment(tmp_path, runs, processed.unit_ids["train"], n_random=3, n_done=1)
    changed = [RunSpec(spec.run_id, spec.seed, spec.removed[:1], spec.tags) for spec in exp["top"]]
    with pytest.raises(ValueError, match="kolejki"):
        load_retrain_set(
            runs_dir=runs,
            generated=exp["generated"],
            indices=exp["indices"],
            methods=METHODS,
            random_queue=queues.load_queue(exp["queues"] / "random.json"),
            top20_queue=changed,
        )


def test_complete_pieces_stops_at_first_gap(tmp_path: Path) -> None:
    for run_id in ("top20-a-p1", "top20-a-p5", "top20-a-p2"):
        (tmp_path / run_id).mkdir()
        (tmp_path / run_id / "manifest.json").write_text("{}")
    assert complete_pieces(tmp_path, (1, 5, 3, 2), ("a",)) == ((1, 5), (3, 2))
    assert complete_pieces(tmp_path, (3, 1), ("a",)) == ((), (3, 1))


def test_main_writes_provisional_verdict(
    tmp_path: Path, partb_env: object, processed: SyntheticProcessed, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = partb_env.runs_dir  # type: ignore[attr-defined]
    exp = _experiment(tmp_path, runs, processed.unit_ids["train"], n_random=4, n_done=3)
    copies = tmp_path / "copies.csv"
    copies.write_text("piece,max_len,unit_id,flagged\n" + "".join(f"{i},1,5,false\n" for i in range(6)))
    out = tmp_path / "b2" / "verdict.json"
    argv = [
        "--config",
        str(write_tiny_config(tmp_path / "experiment.toml")),
        "--generated",
        str(exp["generated"]),
    ]
    argv += ["--pieces", str(exp["pieces"]), "--random-queue", str(exp["queues"] / "random.json")]
    argv += ["--top20-queue", str(exp["queues"] / "top20.json"), "--copies", str(copies), "--out", str(out)]
    assert verdict.main(argv) == 1
    assert "allow-provisional" in capsys.readouterr().err
    assert verdict.main([*argv, "--allow-provisional"]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["settings"]["provisional"] is True
    assert result["settings"]["n_random"] == 4
    assert result["settings"]["factor"] == pytest.approx(verdict.stats.prediction_factor(4))
    assert [row["piece"] for row in result["pieces"]] == list(exp["indices"])
    assert set(result["summary"]) == {"raw", "specific", "off_target"}
    assert "WSTĘPNY" in capsys.readouterr().out
