"""Testy audytu memoryzacji i hubów list top-20."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from partb.analysis import audit, pieces, queues
from partb.fileio import file_sha256
from partb.harness import RunSpec
from tests.helpers import SyntheticProcessed


def test_copied_share_counts_pairs_above_threshold() -> None:
    pairs = np.array([[30, 5, 25, 1], [1, 1, 1, 1]], dtype=np.int16)
    rows = {"10": 0, "11": 1, "12": 2, "13": 3}
    share = audit.copied_share(pairs, piece=0, unit_ids=["10", "11", "12"], rows=rows, threshold=21.0)
    assert share == pytest.approx(2 / 3)
    assert audit.copied_share(pairs, piece=1, unit_ids=["10"], rows=rows, threshold=21.0) == 0.0


def test_mean_overlap_between_methods() -> None:
    first = {"pieces": [{"piece": 1, "unit_ids": ["a", "b"]}, {"piece": 2, "unit_ids": ["c", "d"]}]}
    second = {"pieces": [{"piece": 1, "unit_ids": ["b", "x"]}, {"piece": 2, "unit_ids": ["y", "z"]}]}
    assert audit.mean_overlap(first, second) == pytest.approx(0.5)


def _write_inputs(tmp_path: Path, train: tuple[int, ...]) -> dict[str, Path]:
    generated = tmp_path / "generated.npy"
    np.save(generated, np.ones((5, 4), dtype=np.uint16))
    pieces_json = tmp_path / "b1" / "pieces.json"
    record = pieces.build_record(generated, n_generated=5, length=4, n_select=2, seed=1)
    pieces.write_record(record, pieces_json)
    selection = pieces.load_selection(pieces_json)
    b3 = tmp_path / "b3"
    b3.mkdir()
    pairs = np.zeros((5, len(train)), dtype=np.int16)
    pairs[selection.indices[0], 0] = 40
    np.save(b3 / "pair_max_len.npy", pairs)
    summary = {"threshold": 21.0, "settings": {"pieces_sha256": file_sha256(generated)}}
    (b3 / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    for method, first in (("gradcos", 0), ("clamp3", 1), ("ngram", 2)):
        entries = [
            {"piece": p, "unit_ids": [str(train[first]), str(train[3])], "scores": [1.0, 0.5]}
            for p in selection.indices
        ]
        top = {"method": method, "pieces_sha256": selection.file_sha256, "pieces": entries}
        (tmp_path / "b1" / method).mkdir()
        (tmp_path / "b1" / method / "top20.json").write_text(json.dumps(top), encoding="utf-8")
    random = (RunSpec("R1", 0, tuple(sorted(train[:2]))), RunSpec("R2", 0, tuple(sorted(train[2:4]))))
    queues.write_queue(random, tmp_path / "random.json")
    return {"generated": generated, "pieces": pieces_json, "b3": b3, "random": tmp_path / "random.json"}


def test_main_writes_audit(tmp_path: Path, processed: SyntheticProcessed) -> None:
    files = _write_inputs(tmp_path, processed.unit_ids["train"])
    out = tmp_path / "audit.json"
    argv = [
        "--generated",
        str(files["generated"]),
        "--pieces",
        str(files["pieces"]),
        "--b3-dir",
        str(files["b3"]),
    ]
    argv += ["--random-queue", str(files["random"]), "--results-dir", str(tmp_path / "b1"), "--out", str(out)]
    assert audit.main(argv) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    copies = result["copies"]
    assert copies["methods"]["gradcos"]["mean_copied_share"] == pytest.approx(0.25)
    assert copies["methods"]["clamp3"]["mean_copied_share"] == 0.0
    assert copies["random"]["mean_copied_share"] == pytest.approx(0.125)
    assert copies["pieces_with_copied_source"] == 1
    assert result["hubs"]["gradcos"]["distinct_units"] == 2
    assert result["overlap"]["gradcos-clamp3"] == pytest.approx(1.0)


def test_main_rejects_other_generated(tmp_path: Path, processed: SyntheticProcessed) -> None:
    files = _write_inputs(tmp_path, processed.unit_ids["train"])
    summary = {"threshold": 21.0, "settings": {"pieces_sha256": "0" * 64}}
    (files["b3"] / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    argv = [
        "--generated",
        str(files["generated"]),
        "--pieces",
        str(files["pieces"]),
        "--b3-dir",
        str(files["b3"]),
    ]
    argv += ["--random-queue", str(files["random"]), "--results-dir", str(tmp_path / "b1")]
    with pytest.raises(ValueError, match="B3 liczono"):
        audit.main([*argv, "--out", str(tmp_path / "a.json")])
