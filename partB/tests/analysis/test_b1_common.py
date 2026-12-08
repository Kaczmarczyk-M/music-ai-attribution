"""Testy wspólnych funkcji metod B1: dane z manifestu, top-k, kontrola sensu i huby."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from partb.analysis import b1_common
from partb.fileio import file_sha256
from tests.helpers import write_processed


def test_verified_files_returns_manifest_hashes(tmp_path: Path) -> None:
    processed = write_processed(tmp_path / "processed").directory
    hashes = b1_common.verified_files(processed, ("train.npy", "tokenizer.json"))
    assert hashes == {
        "train.npy": file_sha256(processed / "train.npy"),
        "tokenizer.json": file_sha256(processed / "tokenizer.json"),
    }


def test_verified_files_rejects_changed_file(tmp_path: Path) -> None:
    processed = write_processed(tmp_path / "processed").directory
    (processed / "tokenizer.json").chmod(0o644)
    (processed / "tokenizer.json").write_text('{"x": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer.json"):
        b1_common.verified_files(processed, ("train.npy", "tokenizer.json"))


def test_train_unit_ids_follow_rows(tmp_path: Path) -> None:
    data = write_processed(tmp_path / "processed")
    ids = b1_common.train_unit_ids(data.directory)
    assert ids == tuple(str(unit) for unit in data.unit_ids["train"])


def test_verified_unit_ids_of_other_split_follow_rows(tmp_path: Path) -> None:
    data = write_processed(tmp_path / "processed")
    ids = b1_common.verified_unit_ids(data.directory, "heldout")
    assert ids == tuple(str(unit) for unit in data.unit_ids["heldout"])


def test_verified_unit_ids_detect_changed_units_csv(tmp_path: Path) -> None:
    data = write_processed(tmp_path / "processed")
    units = data.directory / "units.csv"
    units.write_text(units.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        b1_common.train_unit_ids(data.directory)


def test_crop_rows_spread_evenly_and_cap_at_units() -> None:
    assert b1_common.crop_rows(10, 4) == (0, 3, 6, 9)
    assert b1_common.crop_rows(3, 8) == (0, 1, 2)
    assert b1_common.crop_rows(5, 0) == ()


def test_top_order_breaks_ties_by_lower_row() -> None:
    row = np.array([0.5, 0.9, 0.5, 0.9, 0.1], dtype=np.float32)
    assert b1_common.top_order(row, 4).tolist() == [1, 3, 0, 2]
    with pytest.raises(ValueError, match="k=6"):
        b1_common.top_order(row, 6)
    with pytest.raises(ValueError, match="NaN"):
        b1_common.top_order(np.array([np.nan, 1.0]), 1)


def test_top_record_shared_format() -> None:
    scores = np.array([[0.1, 0.3, 0.2], [0.9, 0.0, 0.9]], dtype=np.float32)
    record = b1_common.top_record("m", scores, (7, 2), ("a", "b", "c"), "s" * 64, k=2)
    assert record == {
        "method": "m",
        "pieces_sha256": "s" * 64,
        "pieces": [
            {"piece": 7, "unit_ids": ["b", "c"], "scores": [pytest.approx(0.3), pytest.approx(0.2)]},
            {"piece": 2, "unit_ids": ["a", "c"], "scores": [pytest.approx(0.9), pytest.approx(0.9)]},
        ],
    }


def test_self_rank_summary_counts_own_unit_first() -> None:
    sims = np.array([[0.9, 0.1, 0.2], [0.5, 0.4, 0.1], [0.0, 0.1, 0.3]])
    summary = b1_common.self_rank_summary(sims, (0, 1, 2))
    assert summary["crop_rows"] == [0, 1, 2]
    assert summary["self_ranks"] == [1, 2, 1]
    assert summary["self_top1"] == 2
    assert summary["self_rank_median"] == 1.0


def test_hub_summary_counts_repeated_units() -> None:
    top = {
        "method": "m",
        "pieces": [
            {"piece": 1, "unit_ids": ["5", "6"]},
            {"piece": 2, "unit_ids": ["5", "7"]},
            {"piece": 3, "unit_ids": ["5", "6"]},
        ],
    }
    hubs = b1_common.hub_summary(top, n_top=2)
    assert hubs["n_lists"] == 3 and hubs["n_slots"] == 6
    assert hubs["distinct_units"] == 3
    assert hubs["top_units"] == [{"unit_id": "5", "lists": 3}, {"unit_id": "6", "lists": 2}]
    assert hubs["units_in_half_or_more_lists"] == 2
