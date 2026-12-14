"""Testy diagnostyki collapse z ARIA: kappa, r1, r2:5 i p na macierzy S^seg [train, zapytania]."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from partb.analysis import collapse, pieces
from partb.analysis.b1_common import top_record
from partb.fileio import file_sha256
from tests.helpers import SyntheticProcessed


def _rank1(n_train: int = 200, n_queries: int = 10, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(n_train)
    v = rng.uniform(0.5, 2.0, n_queries) * rng.choice([-1.0, 1.0], n_queries)
    return np.outer(u, v)


def test_rank1_matrix_has_r1_and_kappa_one() -> None:
    seg = _rank1()
    diag = collapse.diagnose(seg, n_train=200, n_queries=10)
    assert diag.r1 == pytest.approx(1.0)
    assert diag.r2_5 == pytest.approx(0.0, abs=1e-12)
    assert diag.kappa == pytest.approx(1.0)
    assert diag.rank1_dominant


def test_gaussian_matrix_matches_marchenko_pastur() -> None:
    n_train, n_queries = 1000, 30
    seg = np.random.default_rng(0).standard_normal((n_train, n_queries))
    diag = collapse.diagnose(seg, n_train=n_train, n_queries=n_queries)
    edge = (np.sqrt(n_train) + np.sqrt(n_queries)) ** 2 / (n_train * n_queries)
    assert diag.r1 == pytest.approx(edge, rel=0.1)
    assert diag.kappa == pytest.approx(np.sqrt(2 / (np.pi * n_train)), rel=0.15)
    assert diag.kappa < 0.05
    assert diag.p < 0.01
    assert not diag.rank1_dominant


def test_shared_column_with_offsets_gives_concentration_ratio() -> None:
    raw = np.random.default_rng(1).standard_normal(500)
    shared = (raw - raw.mean()) / raw.std()
    offsets = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    seg = shared[:, None] + offsets[None, :]
    diag = collapse.diagnose(seg, n_train=500, n_queries=5)
    assert diag.p == pytest.approx(np.mean(offsets**2 / (offsets**2 + 1.0)))
    assert diag.kappa == pytest.approx(1.0)


def test_energy_ratios_sum_to_one_and_use_squared_singular_values() -> None:
    seg = np.diag([3.0, 2.0, 1.0])
    ratios = collapse.energy_ratios(seg)
    assert ratios == pytest.approx(np.array([9.0, 4.0, 1.0]) / 14.0)
    diag = collapse.diagnose(np.vstack([seg, np.zeros((2, 3))]), n_train=5, n_queries=3)
    assert diag.r1 == pytest.approx(9 / 14)
    assert diag.r2_5 == pytest.approx(5 / 14)
    assert diag.energy_top5 == pytest.approx((9 / 14, 4 / 14, 1 / 14))


def test_spectrum_is_uncentered_and_centered_r1_is_separate() -> None:
    noise = np.random.default_rng(2).standard_normal((300, 8))
    seg = noise + 10.0
    diag = collapse.diagnose(seg, n_train=300, n_queries=8)
    assert diag.r1 > 0.95
    assert diag.p > 0.95
    assert diag.r1_centered < 0.5


def test_standardized_r1_removes_column_scale() -> None:
    seg = np.random.default_rng(4).standard_normal((400, 10))
    scaled = seg * np.array([100.0] + [1.0] * 9)
    diag = collapse.diagnose(scaled, n_train=400, n_queries=10)
    assert diag.r1_centered > 0.9
    assert diag.r1_standardized < 0.3


def test_standardized_r1_and_sign_share_on_shared_axis() -> None:
    rng = np.random.default_rng(5)
    axis = rng.standard_normal(300)
    weights = rng.uniform(0.5, 2.0, 12)
    seg = np.outer(axis, weights) + 0.1 * rng.standard_normal((300, 12))
    diag = collapse.diagnose(seg, n_train=300, n_queries=12)
    assert diag.r1_standardized > 0.9
    assert diag.v1_sign_share == pytest.approx(1.0)


def test_sign_share_counts_majority_sign_of_first_axis() -> None:
    seg = _rank1(n_train=200, n_queries=10, seed=6) + 1e-3 * np.random.default_rng(7).standard_normal(
        (200, 10)
    )
    v = np.sign(np.linalg.svd(seg - seg.mean(axis=0), full_matrices=False)[2][0])
    expected = max((v > 0).sum(), (v < 0).sum()) / 10
    assert collapse.diagnose(seg, n_train=200, n_queries=10).v1_sign_share == pytest.approx(expected)


def test_kappa_and_p_ignore_column_sign_and_scale() -> None:
    seg = np.random.default_rng(3).standard_normal((100, 6)) + 0.3
    scaled = seg * np.array([1.0, -2.0, 5.0, 1.0, -0.1, 3.0])
    first = collapse.diagnose(seg, n_train=100, n_queries=6)
    second = collapse.diagnose(scaled, n_train=100, n_queries=6)
    assert second.kappa == pytest.approx(first.kappa)
    assert second.p == pytest.approx(first.p)


def test_constant_column_has_zero_correlation_and_full_concentration() -> None:
    rng = np.random.default_rng(4)
    shared = rng.standard_normal(50)
    seg = np.column_stack([shared, 2 * shared, np.full(50, 7.0)])
    diag = collapse.diagnose(seg, n_train=50, n_queries=3)
    assert diag.kappa == pytest.approx(1 / 3)
    per_column = collapse.concentration_ratios(seg)
    assert per_column[2] == pytest.approx(1.0)


def test_diagnose_does_not_modify_input() -> None:
    seg = np.random.default_rng(5).standard_normal((40, 4))
    before = seg.copy()
    collapse.diagnose(seg, n_train=40, n_queries=4)
    assert np.array_equal(seg, before)


def test_wrong_orientation_is_rejected() -> None:
    seg = np.random.default_rng(6).standard_normal((30, 1000))
    with pytest.raises(ValueError, match="kształt"):
        collapse.diagnose(seg, n_train=1000, n_queries=30)


def test_segment_matrix_transposes_stored_scores() -> None:
    stored = np.arange(12, dtype=np.float32).reshape(3, 4)
    seg = collapse.segment_matrix(stored, n_queries=3, n_train=4)
    assert seg.shape == (4, 3)
    assert seg.dtype == np.float64
    assert seg[1, 2] == stored[2, 1]
    with pytest.raises(ValueError, match="kształt"):
        collapse.segment_matrix(stored.T, n_queries=3, n_train=4)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_scores_are_rejected(bad: float) -> None:
    seg = np.ones((5, 3))
    seg[2, 1] = bad
    with pytest.raises(ValueError, match="NaN"):
        collapse.diagnose(seg, n_train=5, n_queries=3)


def test_zero_column_is_rejected() -> None:
    seg = np.random.default_rng(7).standard_normal((20, 3))
    seg[:, 1] = 0.0
    with pytest.raises(ValueError, match="zerow"):
        collapse.diagnose(seg, n_train=20, n_queries=3)


def test_single_query_is_rejected() -> None:
    with pytest.raises(ValueError, match="2"):
        collapse.diagnose(np.ones((10, 1)), n_train=10, n_queries=1)


def _write_b1(tmp_path: Path, train: tuple[int, ...]) -> dict[str, Path]:
    generated = tmp_path / "generated.npy"
    np.save(generated, np.ones((5, 4), dtype=np.uint16))
    pieces_json = tmp_path / "b1" / "pieces.json"
    record = pieces.build_record(generated, n_generated=5, length=4, n_select=3, seed=1)
    pieces.write_record(record, pieces_json)
    selection = pieces.load_selection(pieces_json)
    unit_ids = tuple(str(unit) for unit in train)
    rng = np.random.default_rng(8)
    for method in collapse.METHODS:
        scores = rng.standard_normal((3, len(train))).astype(np.float32)
        if method == "clamp3":
            scores = scores + np.float32(5.0)
        target = tmp_path / "b1" / method
        target.mkdir()
        np.save(target / "scores.npy", scores)
        top = top_record(method, scores, selection.indices, unit_ids, selection.file_sha256, k=3)
        (target / "top20.json").write_text(json.dumps(top), encoding="utf-8")
    return {"generated": generated, "pieces": pieces_json, "b1": tmp_path / "b1"}


def _argv(files: dict[str, Path], out: Path) -> list[str]:
    return [
        "--generated",
        str(files["generated"]),
        "--pieces",
        str(files["pieces"]),
        "--results-dir",
        str(files["b1"]),
        "--out",
        str(out),
    ]


def test_main_writes_collapse_json(tmp_path: Path, processed: SyntheticProcessed) -> None:
    files = _write_b1(tmp_path, processed.unit_ids["train"])
    out = tmp_path / "collapse.json"
    assert collapse.main(_argv(files, out)) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert set(result["methods"]) == set(collapse.METHODS)
    assert result["rank1_threshold"] == 0.5
    gradcos = result["methods"]["gradcos"]
    assert gradcos["scores_sha256"] == file_sha256(files["b1"] / "gradcos" / "scores.npy")
    assert gradcos["scores_shape"] == [3, 8]
    assert gradcos["seg_shape"] == [8, 3]
    assert set(gradcos) >= {
        "kappa",
        "r1",
        "r2_5",
        "p",
        "energy_top5",
        "r1_centered",
        "r1_standardized",
        "v1_sign_share",
        "collapsed",
    }
    assert result["methods"]["clamp3"]["collapsed"] is True
    assert result["methods"]["clamp3"]["p"] > 0.9


def test_main_rejects_transposed_scores(tmp_path: Path, processed: SyntheticProcessed) -> None:
    files = _write_b1(tmp_path, processed.unit_ids["train"])
    path = files["b1"] / "ngram" / "scores.npy"
    np.save(path, np.load(path).T.copy())
    with pytest.raises(ValueError, match=r"oczekiwano \[zapytania, train\]"):
        collapse.main(_argv(files, tmp_path / "c.json"))
    assert not (tmp_path / "c.json").exists()


def test_main_rejects_scores_that_do_not_match_top20(tmp_path: Path, processed: SyntheticProcessed) -> None:
    files = _write_b1(tmp_path, processed.unit_ids["train"])
    path = files["b1"] / "graddot" / "scores.npy"
    np.save(path, np.load(path)[::-1].copy())
    with pytest.raises(ValueError, match="nie zgadza się z top20.json"):
        collapse.main(_argv(files, tmp_path / "c.json"))


def test_main_rejects_top20_for_other_pieces(tmp_path: Path, processed: SyntheticProcessed) -> None:
    files = _write_b1(tmp_path, processed.unit_ids["train"])
    path = files["b1"] / "ngram" / "top20.json"
    top = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**top, "pieces_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="top20.json nie pasuje do pieces.json"):
        collapse.main(_argv(files, tmp_path / "c.json"))
    assert not (tmp_path / "c.json").exists()


def test_main_rejects_top20_with_reordered_pieces(tmp_path: Path, processed: SyntheticProcessed) -> None:
    files = _write_b1(tmp_path, processed.unit_ids["train"])
    path = files["b1"] / "gradcos" / "top20.json"
    top = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**top, "pieces": top["pieces"][::-1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="top20.json nie pasuje do pieces.json"):
        collapse.main(_argv(files, tmp_path / "c.json"))
