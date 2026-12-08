"""Testy metody B1 ngram: TF-IDF na n-gramach interwałów i zapis w formacie wspólnym."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from partb.analysis import ngrams
from partb.analysis.pieces import resolve_source
from partb.fileio import file_sha256
from tests.analysis.conftest import SymbolicData, write_pieces_json


def test_ngram_counts_cover_each_length() -> None:
    counts = ngrams.ngram_counts((1, 2, 1, 2), (2, 3))
    assert counts == {(1, 2): 2, (2, 1): 1, (1, 2, 1): 1, (2, 1, 2): 1}


def test_ngram_counts_of_short_sequence_are_empty() -> None:
    assert ngrams.ngram_counts((1, 2), (3,)) == {}


def test_ngram_counts_reject_bad_lengths() -> None:
    with pytest.raises(ValueError, match="n"):
        ngrams.ngram_counts((1, 2, 3), (0,))


def test_idf_is_smoothed_log() -> None:
    index = ngrams.build_index([(1, 2), (1, 3), (1, 2)], (2,))
    assert index.idf_of((1, 2)) == pytest.approx(math.log(4 / 3) + 1)
    assert index.idf_of((1, 3)) == pytest.approx(math.log(4 / 2) + 1)
    assert index.idf_of((9, 9)) == pytest.approx(math.log(4 / 1) + 1)


def test_cosine_against_direct_computation() -> None:
    train = [(1, 2, 3, 1, 2), (2, 3, 4), (5, 5, 5, 5), (1, 2, 3)]
    query = (1, 2, 3, 4, 9)
    ns = (2, 3)
    index = ngrams.build_index(train, ns)
    scores = ngrams.similarity(index, query)
    vocab = sorted({g for seq in [*train, query] for g in ngrams.ngram_counts(seq, ns)})

    def vector(seq: tuple[int, ...]) -> np.ndarray:
        counts = ngrams.ngram_counts(seq, ns)
        return np.array([counts.get(g, 0) * index.idf_of(g) for g in vocab])

    q = vector(query)
    expected = [float(vector(t) @ q / (np.linalg.norm(vector(t)) * np.linalg.norm(q))) for t in train]
    assert scores == pytest.approx(expected)


def test_identical_sequence_scores_one_and_disjoint_zero() -> None:
    index = ngrams.build_index([(1, 2, 3, 4), (7, 8, 9, 10)], (3,))
    assert ngrams.similarity(index, (1, 2, 3, 4)).tolist() == pytest.approx([1.0, 0.0])


def test_query_without_ngrams_scores_zero() -> None:
    index = ngrams.build_index([(1, 2, 3), ()], (3,))
    assert ngrams.similarity(index, (1,)).tolist() == [0.0, 0.0]


def _write_pieces(data: SymbolicData, out: Path, n_select: int) -> tuple[Path, tuple[int, ...]]:
    path = out / "pieces.json"
    return path, write_pieces_json(path, data.data_dir / "interim" / "generated.npy", n_select, seed=1)


def _argv(pieces: Path, out: Path) -> list[str]:
    return ["--pieces-json", str(pieces), "--out-dir", str(out), "--top-k", "3"]


def test_main_writes_shared_format(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    pieces, indices = _write_pieces(symbolic_data, tmp_path, 3)
    out = tmp_path / "ngram"
    assert ngrams.main(_argv(pieces, out)) == 0
    scores = np.load(out / "scores.npy")
    assert scores.dtype == np.float32
    assert scores.shape == (3, 6)
    top = json.loads((out / "top20.json").read_text(encoding="utf-8"))
    assert top["method"] == "ngram"
    assert top["pieces_sha256"] == file_sha256(pieces)
    assert [p["piece"] for p in top["pieces"]] == list(indices)
    position = indices.index(1)
    copy = top["pieces"][position]
    assert copy["unit_ids"][0] == symbolic_data.train_unit_ids[4]
    assert len(copy["unit_ids"]) == 3
    rows = [symbolic_data.train_unit_ids.index(uid) for uid in copy["unit_ids"]]
    assert copy["scores"] == pytest.approx(scores[position, rows].tolist())
    assert copy["scores"] == sorted(copy["scores"], reverse=True)


def test_meta_records_data_hashes(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    pieces, _ = _write_pieces(symbolic_data, tmp_path, 2)
    out = tmp_path / "ngram"
    assert ngrams.main(_argv(pieces, out)) == 0
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    processed = symbolic_data.data_dir / "processed"
    assert meta["source"] == "data/interim/generated.npy"
    for name in ("train.npy", "units.csv", "tokenizer.json"):
        assert meta["data_sha256"][name] == file_sha256(processed / name)
    assert meta["hubs"]["n_lists"] == 2


def test_main_rejects_data_changed_after_manifest(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    pieces, _ = _write_pieces(symbolic_data, tmp_path, 2)
    np.save(symbolic_data.data_dir / "processed" / "train.npy", symbolic_data.train[::-1])
    with pytest.raises(ValueError, match="manifestu danych"):
        ngrams.main(_argv(pieces, tmp_path / "o"))
    assert not (tmp_path / "o" / "scores.npy").exists()


def test_main_rejects_wrong_source_hash(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    pieces, _ = _write_pieces(symbolic_data, tmp_path, 2)
    record = json.loads(pieces.read_text(encoding="utf-8"))
    pieces.write_text(json.dumps({**record, "source_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="source_sha256"):
        ngrams.main(_argv(pieces, tmp_path / "o"))


def test_main_rejects_indices_not_from_seed(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    pieces, indices = _write_pieces(symbolic_data, tmp_path, 2)
    record = json.loads(pieces.read_text(encoding="utf-8"))
    pieces.write_text(json.dumps({**record, "indices": [indices[1], indices[0]]}), encoding="utf-8")
    with pytest.raises(ValueError, match="permutacji"):
        ngrams.main(_argv(pieces, tmp_path / "o"))


def test_main_requires_pieces_json(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make pieces"):
        ngrams.main(_argv(tmp_path / "missing.json", tmp_path / "o"))


def test_main_reads_pieces_from_generated_option(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    pieces, _ = _write_pieces(symbolic_data, tmp_path, 2)
    moved = tmp_path / "elsewhere.npy"
    (symbolic_data.data_dir / "interim" / "generated.npy").rename(moved)
    with pytest.raises(FileNotFoundError):
        ngrams.main(_argv(pieces, tmp_path / "o"))
    assert ngrams.main([*_argv(pieces, tmp_path / "o"), "--generated", str(moved)]) == 0


def test_main_reads_pieces_from_source_in_pieces_json(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    pieces, _ = _write_pieces(symbolic_data, tmp_path, 2)
    moved = tmp_path / "elsewhere.npy"
    (symbolic_data.data_dir / "interim" / "generated.npy").rename(moved)
    record = json.loads(pieces.read_text(encoding="utf-8"))
    pieces.write_text(json.dumps({**record, "source": str(moved)}), encoding="utf-8")
    assert ngrams.main(_argv(pieces, tmp_path / "o")) == 0


def test_resolve_source_uses_data_dir(symbolic_data: SymbolicData) -> None:
    resolved = resolve_source("data/interim/generated.npy")
    assert resolved == symbolic_data.data_dir / "interim" / "generated.npy"
