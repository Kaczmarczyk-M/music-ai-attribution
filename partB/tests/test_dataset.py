"""Testy okien treningowych, kolejności batchy i wag okien."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from partb import dataset
from tests.helpers import BOS_ID, PAD_ID, SyntheticProcessed, sha256_of, write_manifest, write_processed

SHA_A = "a" * 64
SHA_B = "b" * 64


def test_build_windows_follows_contract() -> None:
    tokens = np.arange(3, 3 + 2 * 8, dtype=np.uint16).reshape(2, 8)
    windows = dataset.build_windows(tokens, bos_id=BOS_ID, block_size=4)
    assert windows.shape == (4, 5)
    assert windows.dtype == np.int64
    for row in range(2):
        sequence = [BOS_ID, *tokens[row].tolist()]
        assert windows[2 * row].tolist() == sequence[0:5]
        assert windows[2 * row + 1].tolist() == sequence[4:9]


def test_build_windows_with_e_4096_and_t_1024_gives_four_windows() -> None:
    tokens = np.full((3, 4096), 7, dtype=np.uint16)
    assert dataset.build_windows(tokens, bos_id=BOS_ID, block_size=1024).shape == (12, 1025)


def test_build_windows_drops_incomplete_tail() -> None:
    tokens = np.arange(3, 13, dtype=np.uint16).reshape(1, 10)
    windows = dataset.build_windows(tokens, bos_id=BOS_ID, block_size=4)
    assert windows.shape == (2, 5)
    assert windows[-1].tolist() == [6, 7, 8, 9, 10]


def test_build_windows_too_short_raises() -> None:
    with pytest.raises(ValueError, match="block_size"):
        dataset.build_windows(np.ones((2, 3), dtype=np.uint16), bos_id=BOS_ID, block_size=4)


def test_load_processed_builds_windows_and_unit_ids(processed: SyntheticProcessed) -> None:
    data = dataset.load_processed(block_size=16)
    assert data.vocab == dataset.Vocab(vocab_size=40, pad_id=PAD_ID, bos_id=BOS_ID, eos_id=2)
    assert data.manifest_sha256 == sha256_of(processed.directory / "manifest.json")
    assert data.train.windows.shape == (16, 17)
    assert data.val.windows.shape == (4, 17)
    assert data.train.windows.dtype == torch.int64
    assert data.train.row_unit_ids == processed.unit_ids["train"]
    for row, unit_id in enumerate(processed.unit_ids["train"]):
        sequence = [BOS_ID, *processed.tokens["train"][row].tolist()]
        for k in range(2):
            assert data.train.windows[2 * row + k].tolist() == sequence[16 * k : 16 * k + 17]
            assert int(data.train.unit_ids[2 * row + k]) == unit_id
    assert data.train.n_windows == 16


def test_load_processed_explicit_directory(processed: SyntheticProcessed, tmp_path: Path) -> None:
    other = write_processed(tmp_path / "elsewhere", seed=5)
    data = dataset.load_processed(block_size=16, directory=other.directory)
    assert int(data.train.windows[0, 1]) == int(other.tokens["train"][0, 0])


def test_modified_npy_fails_sha_check(processed: SyntheticProcessed) -> None:
    path = processed.directory / "train.npy"
    array = np.load(path)
    array[0, 0] = array[0, 0] + 1
    np.save(path, array)
    with pytest.raises(ValueError, match=r"train\.npy.*sha256"):
        dataset.load_processed(block_size=16)


def test_npy_with_wrong_dtype_raises(processed: SyntheticProcessed) -> None:
    np.save(processed.directory / "val.npy", processed.tokens["val"].astype(np.int32))
    write_manifest(processed.directory, ("train.npy", "val.npy", "units.csv", "vocab.json"))
    with pytest.raises(ValueError, match="uint16"):
        dataset.load_processed(block_size=16)


@pytest.mark.parametrize("bad_token", [PAD_ID, BOS_ID, 40])
def test_forbidden_tokens_raise(processed: SyntheticProcessed, bad_token: int) -> None:
    array = processed.tokens["train"].copy()
    array[1, 5] = bad_token
    np.save(processed.directory / "train.npy", array)
    write_manifest(processed.directory, ("train.npy", "val.npy", "units.csv", "vocab.json"))
    with pytest.raises(ValueError, match="train"):
        dataset.load_processed(block_size=16)


def test_units_csv_with_missing_rows_raises(processed: SyntheticProcessed) -> None:
    path = processed.directory / "units.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [lines[0]] + [line for line in lines[1:] if ",train,3," not in line]
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    write_manifest(processed.directory, ("train.npy", "val.npy", "units.csv", "vocab.json"))
    with pytest.raises(ValueError, match="units.csv"):
        dataset.load_processed(block_size=16)


def test_units_csv_missing_column_raises(processed: SyntheticProcessed) -> None:
    path = processed.directory / "units.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0].replace("group_id", "grp"), *lines[1:]]) + "\n", encoding="utf-8")
    write_manifest(processed.directory, ("train.npy", "val.npy", "units.csv", "vocab.json"))
    with pytest.raises(ValueError, match="group_id"):
        dataset.load_processed(block_size=16)


def test_duplicate_unit_id_raises(processed: SyntheticProcessed) -> None:
    path = processed.directory / "units.csv"
    text = path.read_text(encoding="utf-8")
    first, second = processed.unit_ids["train"][0], processed.unit_ids["train"][1]
    path.write_text(text.replace(f"\n{second},", f"\n{first},"), encoding="utf-8")
    write_manifest(processed.directory, ("train.npy", "val.npy", "units.csv", "vocab.json"))
    with pytest.raises(ValueError, match="unikalne"):
        dataset.load_processed(block_size=16)


def test_bad_vocab_raises(processed: SyntheticProcessed) -> None:
    (processed.directory / "vocab.json").write_text(json.dumps({"vocab_size": 40, "pad_id": 0}))
    write_manifest(processed.directory, ("train.npy", "val.npy", "units.csv", "vocab.json"))
    with pytest.raises(ValueError, match="bos_id"):
        dataset.load_processed(block_size=16)


@pytest.mark.parametrize(
    "manifest",
    [
        {"files": {"train.npy": {"sha256": SHA_A}}},
        {"files": {"train.npy": SHA_A}},
        {"sha256": {"train.npy": SHA_A.upper()}},
        {"outputs": [{"path": "processed/train.npy", "sha256": SHA_A}, {"name": "val.npy", "sha256": SHA_B}]},
    ],
)
def test_manifest_lookup_accepts_common_layouts(manifest: dict) -> None:
    assert dataset.manifest_file_sha256(manifest, "train.npy") == SHA_A


def test_manifest_lookup_errors() -> None:
    with pytest.raises(ValueError, match="train.npy"):
        dataset.manifest_file_sha256({"files": {"val.npy": SHA_A}}, "train.npy")
    with pytest.raises(ValueError, match="sprzeczne"):
        dataset.manifest_file_sha256(
            {"files": {"train.npy": SHA_A}, "sha256": {"train.npy": SHA_B}}, "train.npy"
        )


def test_batch_order_is_a_seeded_permutation() -> None:
    order = dataset.batch_order(50, seed=0, epoch=0)
    assert order.dtype == torch.int64
    assert sorted(order.tolist()) == list(range(50))
    assert torch.equal(order, dataset.batch_order(50, seed=0, epoch=0))
    assert not torch.equal(order, dataset.batch_order(50, seed=0, epoch=1))
    assert not torch.equal(order, dataset.batch_order(50, seed=1, epoch=0))


def test_batch_order_ignores_global_rng() -> None:
    torch.manual_seed(1)
    first = dataset.batch_order(30, seed=3, epoch=2)
    torch.manual_seed(999)
    torch.rand(100)
    assert torch.equal(first, dataset.batch_order(30, seed=3, epoch=2))


def test_batch_order_rejects_bad_arguments() -> None:
    for args in ((0, 0, 0), (5, -1, 0), (5, 0, -1)):
        with pytest.raises(ValueError):
            dataset.batch_order(*args)


def test_window_weights_zero_for_removed_units() -> None:
    unit_ids = torch.tensor([10, 10, 20, 20, 30, 30])
    weights = dataset.window_weights(unit_ids, frozenset({20}))
    assert weights.dtype == torch.float32
    assert weights.tolist() == [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    assert dataset.window_weights(unit_ids, frozenset()).tolist() == [1.0] * 6
    assert dataset.window_weights([10, 20], frozenset({10, 20})).tolist() == [0.0, 0.0]


def test_blank_removed_windows_fills_removed_with_pad() -> None:
    windows = torch.arange(12, dtype=torch.long).view(3, 4) + 5
    original = windows.clone()
    blanked = dataset.blank_removed_windows(windows, torch.tensor([1.0, 0.0, 1.0]), PAD_ID)
    assert torch.equal(blanked[0], original[0])
    assert torch.equal(blanked[2], original[2])
    assert torch.equal(blanked[1], torch.full((4,), PAD_ID, dtype=torch.long))
    assert torch.equal(windows, original)
    with pytest.raises(ValueError, match="wag"):
        dataset.blank_removed_windows(windows, torch.ones(2), PAD_ID)


def test_window_weights_unknown_removed_id_raises() -> None:
    with pytest.raises(ValueError, match="99"):
        dataset.window_weights(torch.tensor([10, 20]), frozenset({10, 99}))


def test_synthetic_data_is_reproducible() -> None:
    kwargs = {"n_train_units": 4, "n_val_units": 2, "n_tokens": 16, "vocab_size": 30, "block_size": 8}
    first = dataset.synthetic_data(seed=3, **kwargs)
    second = dataset.synthetic_data(seed=3, **kwargs)
    other = dataset.synthetic_data(seed=4, **kwargs)
    assert torch.equal(first.train.windows, second.train.windows)
    assert not torch.equal(first.train.windows, other.train.windows)
    assert first.train.windows.shape == (8, 9)
    assert int(first.train.windows[:, 0].min()) == first.vocab.bos_id
    assert set(first.train.row_unit_ids).isdisjoint(first.val.row_unit_ids)
    assert first.manifest_sha256 is None
