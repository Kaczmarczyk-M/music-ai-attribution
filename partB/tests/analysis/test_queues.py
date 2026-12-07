"""Testy plików kolejek: losowe usunięcia, model z innym ziarnem i top-20 metod."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from partb.analysis import pieces, queues
from partb.harness import RunSpec, load_queue
from tests.helpers import SyntheticProcessed, write_tiny_config


def test_train_unit_ids_follow_rows(processed: SyntheticProcessed) -> None:
    assert queues.train_unit_ids(processed.directory) == processed.unit_ids["train"]


def test_train_unit_ids_detects_changed_units_csv(processed: SyntheticProcessed) -> None:
    units = processed.directory / "units.csv"
    units.write_text(units.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        queues.train_unit_ids(processed.directory)


def test_random_specs_sample_without_replacement() -> None:
    units = tuple(range(100, 150))
    specs = queues.random_specs(units, n_runs=5, k=7, draw_seed=3, train_seed=0)
    assert [spec.run_id for spec in specs] == ["R1", "R2", "R3", "R4", "R5"]
    rng = np.random.default_rng(3)
    for spec in specs:
        expected = sorted(int(unit) for unit in rng.choice(np.asarray(units), size=7, replace=False))
        assert list(spec.removed) == expected
        assert spec.seed == 0
        assert "random" in spec.tags
    prefix = queues.random_specs(units, n_runs=2, k=7, draw_seed=3, train_seed=0)
    assert prefix == specs[:2]


def test_random_specs_rejects_too_many_units() -> None:
    with pytest.raises(ValueError, match="k="):
        queues.random_specs((1, 2, 3), n_runs=1, k=4, draw_seed=0, train_seed=0)


def test_seed_alt_spec() -> None:
    spec = queues.seed_alt_spec(1)
    assert spec == RunSpec(run_id="s1", seed=1, removed=(), tags=("seed-alt",))


def test_gate_specs_repeat_alt_and_first_randoms() -> None:
    randoms = queues.random_specs(tuple(range(50)), n_runs=8, k=3, draw_seed=1, train_seed=0)
    alt = queues.seed_alt_spec(1)
    specs = queues.gate_specs(randoms, alt, train_seed=0, n_random=6)
    assert specs[0] == RunSpec(run_id="base-repeat", seed=0, removed=(), tags=("gate", "repeat"))
    assert specs[1] == alt
    assert specs[2:] == randoms[:6]


def test_write_queue_round_trips_and_refuses_changes(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "random.json"
    specs = queues.random_specs(tuple(range(20)), n_runs=3, k=4, draw_seed=1, train_seed=0)
    assert queues.write_queue(specs, path) is True
    assert load_queue(path) == specs
    assert queues.write_queue(specs, path) is False
    other = queues.random_specs(tuple(range(20)), n_runs=3, k=4, draw_seed=2, train_seed=0)
    with pytest.raises(FileExistsError, match="inną treść"):
        queues.write_queue(other, path)


def _selection(tmp_path: Path, indices: list[int]) -> pieces.PiecesSelection:
    path = tmp_path / "pieces.json"
    record = {"seed": 1, "source": "x", "source_sha256": "b" * 64, "indices": indices}
    pieces.write_record(record, path)
    return pieces.load_selection(path)


def _top20(method: str, selection: pieces.PiecesSelection, units: list[list[int]]) -> dict:
    return {
        "method": method,
        "pieces_sha256": selection.file_sha256,
        "pieces": [
            {"piece": piece, "unit_ids": [str(unit) for unit in ids], "scores": [1.0] * len(ids)}
            for piece, ids in zip(selection.indices, units, strict=True)
        ],
    }


def test_top20_specs_from_method_file(tmp_path: Path) -> None:
    selection = _selection(tmp_path, [7, 2])
    top = _top20("gradcos", selection, [[12, 10], [11, 13]])
    specs = queues.top20_specs(top, selection, train_units=(10, 11, 12, 13), k=2, train_seed=0)
    assert [spec.run_id for spec in specs] == ["top20-gradcos-p7", "top20-gradcos-p2"]
    assert specs[0].removed == (10, 12)
    assert specs[0].tags == ("top20", "gradcos", "piece:7")


def test_top20_specs_rejects_generated_sha(tmp_path: Path) -> None:
    selection = _selection(tmp_path, [7])
    top = {**_top20("clamp3", selection, [[10, 11]]), "pieces_sha256": selection.source_sha256}
    with pytest.raises(ValueError, match="pieces_sha256"):
        queues.top20_specs(top, selection, train_units=(10, 11), k=2, train_seed=0)


def test_interleave_orders_by_piece_then_method(tmp_path: Path) -> None:
    selection = _selection(tmp_path, [7, 2])
    per_method = [
        queues.top20_specs(
            _top20(m, selection, [[10, 11], [12, 13]]),
            selection,
            train_units=(10, 11, 12, 13),
            k=2,
            train_seed=0,
        )
        for m in ("gradcos", "clamp3", "ngram")
    ]
    specs = queues.interleave(per_method)
    assert [spec.run_id for spec in specs] == [
        "top20-gradcos-p7",
        "top20-clamp3-p7",
        "top20-ngram-p7",
        "top20-gradcos-p2",
        "top20-clamp3-p2",
        "top20-ngram-p2",
    ]
    with pytest.raises(ValueError, match="liczb"):
        queues.interleave([per_method[0], per_method[1][:1]])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pieces_sha256": "c" * 64}, "pieces_sha256"),
        ({"method": "bad name!"}, "method"),
    ],
)
def test_top20_specs_rejects_bad_header(tmp_path: Path, change: dict, message: str) -> None:
    selection = _selection(tmp_path, [7])
    top = {**_top20("ngram", selection, [[10, 11]]), **change}
    with pytest.raises(ValueError, match=message):
        queues.top20_specs(top, selection, train_units=(10, 11), k=2, train_seed=0)


@pytest.mark.parametrize(
    ("units", "message"),
    [
        ([[10, 10]], "powtórzone"),
        ([[10]], "2 unit_id"),
        ([[10, 99]], "spoza zbioru treningowego"),
    ],
)
def test_top20_specs_rejects_bad_units(tmp_path: Path, units: list[list[int]], message: str) -> None:
    selection = _selection(tmp_path, [7])
    top = _top20("ngram", selection, units)
    with pytest.raises(ValueError, match=message):
        queues.top20_specs(top, selection, train_units=(10, 11), k=2, train_seed=0)


def test_top20_specs_requires_piece_order(tmp_path: Path) -> None:
    selection = _selection(tmp_path, [7, 2])
    top = _top20("ngram", selection, [[10, 11], [10, 11]])
    swapped = {**top, "pieces": list(reversed(top["pieces"]))}
    with pytest.raises(ValueError, match="kolejności"):
        queues.top20_specs(swapped, selection, train_units=(10, 11), k=2, train_seed=0)


def test_main_baseline_writes_both_queues(tmp_path: Path, processed: SyntheticProcessed) -> None:
    config = write_tiny_config(tmp_path / "experiment.toml")
    out_dir = tmp_path / "configs_runs"
    argv = ["--config", str(config), "baseline", "--out-dir", str(out_dir), "--n-runs", "4", "--k", "3"]
    assert queues.main(argv) == 0
    random = load_queue(out_dir / "random.json")
    assert [spec.run_id for spec in random] == ["R1", "R2", "R3", "R4"]
    assert all(set(spec.removed) <= set(processed.unit_ids["train"]) for spec in random)
    assert all(len(spec.removed) == 3 for spec in random)
    assert load_queue(out_dir / "seed1.json") == (queues.seed_alt_spec(1),)
    gate = load_queue(out_dir / "gate.json")
    assert [spec.run_id for spec in gate] == ["base-repeat", "s1", "R1", "R2", "R3", "R4"]
    assert queues.main(argv) == 0


def _method_files(tmp_path: Path, processed: SyntheticProcessed) -> tuple[Path, Path, Path, tuple[int, ...]]:
    generated = tmp_path / "generated.npy"
    np.save(generated, np.ones((10, 4), dtype=np.uint16))
    pieces_json = tmp_path / "pieces.json"
    record = pieces.build_record(generated, n_generated=10, length=4, n_select=2, seed=3)
    pieces.write_record(record, pieces_json)
    selection = pieces.load_selection(pieces_json)
    train = processed.unit_ids["train"]
    results = tmp_path / "results_b1"
    for offset, method in enumerate(queues.TOP20_METHODS):
        top = _top20(method, selection, [list(train[offset : offset + 3]), list(train[:3])])
        (results / method).mkdir(parents=True)
        (results / method / "top20.json").write_text(json.dumps(top), encoding="utf-8")
    return generated, pieces_json, results, selection.indices


def test_main_top20_writes_single_interleaved_queue(tmp_path: Path, processed: SyntheticProcessed) -> None:
    config = write_tiny_config(tmp_path / "experiment.toml")
    generated, pieces_json, results, indices = _method_files(tmp_path, processed)
    out_dir = tmp_path / "configs_runs"
    argv = ["--config", str(config), "top20", "--results-dir", str(results), "--generated", str(generated)]
    argv += ["--pieces", str(pieces_json), "--out-dir", str(out_dir), "--k", "3"]
    assert queues.main(argv) == 0
    specs = load_queue(out_dir / "top20.json")
    first, second = indices
    assert [spec.run_id for spec in specs] == [
        f"top20-{method}-p{piece}" for piece in (first, second) for method in ("gradcos", "clamp3", "ngram")
    ]
    train = processed.unit_ids["train"]
    assert specs[1].removed == tuple(sorted(train[1:4]))
    assert not (out_dir / "top20_gradcos.json").exists()


def test_main_top20_rejects_unverified_pieces(tmp_path: Path, processed: SyntheticProcessed) -> None:
    config = write_tiny_config(tmp_path / "experiment.toml")
    generated, pieces_json, results, _ = _method_files(tmp_path, processed)
    np.save(generated, np.zeros((10, 4), dtype=np.uint16))
    argv = ["--config", str(config), "top20", "--results-dir", str(results), "--generated", str(generated)]
    argv += ["--pieces", str(pieces_json), "--out-dir", str(tmp_path / "o"), "--k", "3"]
    assert queues.main(argv) == 1


def test_main_top20_method_choices(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        queues.main(["top20", "--methods", "gradcoss"])
    assert raised.value.code == 2


def test_main_reports_missing_file(tmp_path: Path, processed: SyntheticProcessed) -> None:
    config = write_tiny_config(tmp_path / "experiment.toml")
    argv = ["--config", str(config), "top20", "--results-dir", str(tmp_path)]
    assert queues.main([*argv, "--pieces", str(tmp_path / "none.json")]) == 1
