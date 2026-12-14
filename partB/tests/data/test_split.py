"""Testy podziału na train, val, heldout i zapisu plików processed."""

from __future__ import annotations

import csv
import io
import random
import stat
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from partb import fileio
from partb.data import split
from partb.data.settings import SplitSettings

VOCAB = {"vocab_size": 50, "pad_id": 0, "bos_id": 1, "eos_id": 2}
SMALL = SplitSettings(seed=7, n_train=4, n_val=2, n_heldout=3)


def _candidates(n: int) -> list[split.Candidate]:
    return [
        split.Candidate(
            group_id=f"g{index:05d}",
            index=index,
            artist=f"Artist {index}",
            title=f"Title, {index}",
            relpath=f"Artist {index}/Title {index}.mid",
            sha256=f"{index:064x}",
            n_tokens_full=100 + index,
        )
        for index in range(0, 3 * n, 3)
    ]


def _output(units: tuple[split.Unit, ...], width: int = 8, offset: int = 3) -> split.ProcessedOutput:
    tokens = {
        name: np.full((sum(u.split == name for u in units), width), offset + i, dtype=np.uint16)
        for i, name in enumerate(split.SPLITS)
    }
    return split.ProcessedOutput(
        units=units,
        tokens=tokens,
        vocab=VOCAB,
        tokenizer_json='{"a": 1}\n',
        extra_files={"sources.csv": "x\n"},
    )


def test_assign_splits_sizes_rows_and_disjoint_groups() -> None:
    units = split.assign_splits(_candidates(12), SMALL)
    assert [sum(u.split == name for u in units) for name in split.SPLITS] == [4, 2, 3]
    for name in split.SPLITS:
        assert sorted(u.row for u in units if u.split == name) == list(
            range(sum(u.split == name for u in units))
        )
    assert len({u.group_id for u in units}) == len(units)
    assert all(u.unit_id == int(u.group_id[1:]) for u in units)


def test_assign_splits_rule_is_default_rng_permutation_of_index_order() -> None:
    candidates = _candidates(12)
    order = np.random.default_rng(SMALL.seed).permutation(len(candidates))
    expected = [candidates[i].group_id for i in order[:9]]
    units = split.assign_splits(candidates, SMALL)
    assert [u.group_id for u in split.ordered_units(units)] == expected


def test_assign_splits_ignores_input_order_and_depends_on_seed() -> None:
    candidates = _candidates(30)
    shuffled = random.Random(1).sample(candidates, len(candidates))
    assert split.assign_splits(shuffled, SMALL) == split.assign_splits(candidates, SMALL)
    other = split.assign_splits(candidates, replace(SMALL, seed=8))
    assert other != split.assign_splits(candidates, SMALL)


def test_assign_splits_needs_enough_groups() -> None:
    with pytest.raises(ValueError, match="za mało"):
        split.assign_splits(_candidates(8), SMALL)


def test_assign_splits_rejects_duplicate_groups() -> None:
    candidates = _candidates(12)
    with pytest.raises(ValueError, match="powtórzone"):
        split.assign_splits([*candidates, candidates[0]], SMALL)


def test_shuffled_candidates_follow_the_split_permutation() -> None:
    candidates = _candidates(12)
    order = np.random.default_rng(SMALL.seed).permutation(len(candidates))
    assert split.shuffled_candidates(candidates[::-1], SMALL) == tuple(candidates[i] for i in order)


def test_assign_rows_fills_splits_in_order() -> None:
    chosen = _candidates(9)
    units = split.assign_rows(chosen, SMALL)
    assert [(u.split, u.row, u.group_id) for u in units] == [
        (name, row, chosen[start + row].group_id)
        for name, start, size in (("train", 0, 4), ("val", 4, 2), ("heldout", 6, 3))
        for row in range(size)
    ]


def test_assign_rows_needs_exactly_the_split_size() -> None:
    with pytest.raises(ValueError, match="za mało"):
        split.assign_rows(_candidates(8), SMALL)
    with pytest.raises(ValueError, match="9"):
        split.assign_rows(_candidates(10), SMALL)


def test_split_size_is_the_sum_of_counts() -> None:
    assert split.split_size(SMALL) == 9


def test_units_csv_has_contract_columns_in_split_order() -> None:
    units = split.assign_splits(_candidates(12), SMALL)
    rows = list(csv.DictReader(io.StringIO(split.units_csv_text(units))))
    assert tuple(rows[0]) == split.UNITS_COLUMNS
    assert [(r["split"], int(r["row"])) for r in rows] == [
        (u.split, u.row) for u in split.ordered_units(units)
    ]
    assert rows[0]["title"].startswith("Title, ")


def test_write_processed_files_and_manifest(tmp_path: Path) -> None:
    units = split.assign_splits(_candidates(12), SMALL)
    manifest = split.write_processed(tmp_path, _output(units), {"settings_hash": "abc"})
    assert fileio.read_json(tmp_path / "manifest.json") == manifest
    for name, entry in manifest["files"].items():
        assert fileio.file_sha256(tmp_path / name) == entry["sha256"]
    train = np.load(tmp_path / "train.npy", allow_pickle=False)
    assert train.dtype == np.uint16 and train.shape == (4, 8)
    assert manifest["files"]["heldout.npy"]["shape"] == [3, 8]
    assert manifest["units"] == {"train": 4, "val": 2, "heldout": 3, "tokens_per_unit": 8}
    assert fileio.read_json(tmp_path / "vocab.json") == VOCAB
    assert manifest["settings_hash"] == "abc"
    assert set(manifest["files"]) == {*split.CONTRACT_FILES, "sources.csv"}
    for name in (*manifest["files"], "manifest.json"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == fileio.READ_ONLY


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dtype": np.int32}, "uint16"),
        ({"width": None}, "szerokość"),
        ({"offset": 60}, "słownik"),
        ({"offset": 1}, "specjalne"),
        ({"drop_row": True}, "wierszy"),
    ],
)
def test_write_processed_validates_before_writing(tmp_path: Path, change: dict, message: str) -> None:
    units = split.assign_splits(_candidates(12), SMALL)
    output = _output(units, offset=change.get("offset", 3))
    tokens = dict(output.tokens)
    if "dtype" in change:
        tokens["train"] = tokens["train"].astype(change["dtype"])
    if "width" in change:
        tokens["val"] = np.full((2, 9), 3, dtype=np.uint16)
    if "drop_row" in change:
        tokens["heldout"] = tokens["heldout"][:2]
    with pytest.raises(ValueError, match=message):
        split.write_processed(tmp_path, replace(output, tokens=tokens), {})
    assert not any(tmp_path.iterdir())


def test_write_processed_rejects_reserved_metadata_keys(tmp_path: Path) -> None:
    units = split.assign_splits(_candidates(12), SMALL)
    with pytest.raises(ValueError, match="files"):
        split.write_processed(tmp_path, _output(units), {"files": {}})


def test_crash_while_writing_leaves_no_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    units = split.assign_splits(_candidates(12), SMALL)
    split.write_processed(tmp_path, _output(units), {})
    calls = []

    def failing_save(path: Path, array: np.ndarray, *, mode: int) -> None:
        calls.append(path)
        if len(calls) == 2:
            raise OSError("dysk pełny")
        fileio.save_npy_atomic(path, array, mode=mode)

    monkeypatch.setattr(split, "save_npy_atomic", failing_save)
    with pytest.raises(OSError, match="dysk"):
        split.write_processed(tmp_path, _output(units, offset=5), {})
    assert not (tmp_path / "manifest.json").exists()


def test_core_loader_reads_processed(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from partb.dataset import load_processed

    units = split.assign_splits(_candidates(12), SMALL)
    split.write_processed(tmp_path, _output(units), {})
    data = load_processed(block_size=4, directory=tmp_path)
    assert data.vocab.vocab_size == VOCAB["vocab_size"]
    train_ids = [u.unit_id for u in split.ordered_units(units) if u.split == "train"]
    assert data.train.row_unit_ids == tuple(train_ids)
    assert data.train.n_windows == 4 * 2
