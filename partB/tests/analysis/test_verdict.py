"""Testy analizy kroku 19 na danych syntetycznych: reguła, swoistość, flaga kopii i próg."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from partb.analysis import stats, verdict
from partb.analysis.verdict_data import RetrainSet

N_GENERATED = 12
PIECES = (3, 7, 1, 9)


def _retrain_set(n_random: int = 20, seed: int = 0) -> RetrainSet:
    rng = np.random.default_rng(seed)
    piece_level = rng.normal(300.0, 20.0, size=N_GENERATED)

    def run_row() -> np.ndarray:
        return piece_level + rng.normal(0.0, 5.0) + rng.normal(0.0, 2.0, size=N_GENERATED)

    random = np.stack([run_row() for _ in range(n_random)])
    good = np.stack([run_row() + 200.0 * (np.arange(N_GENERATED) == p) for p in PIECES])
    shift = np.stack([run_row() + 100.0 for _ in PIECES])
    null = np.stack([run_row() for _ in PIECES])
    return RetrainSet(
        pieces=PIECES,
        pending=(),
        methods=("good", "shift", "null"),
        base_logp=np.zeros(N_GENERATED),
        method_drops={"good": good, "shift": shift, "null": null},
        random_ids=tuple(f"R{i + 1}" for i in range(n_random)),
        random_drops=random,
        runs={},
    )


def _analyse(data: RetrainSet, flagged: frozenset[int] = frozenset()) -> dict:
    return verdict.analyse(data, factor=stats.prediction_factor(20), n_resamples=400, seed=7, flagged=flagged)


def test_raw_rule_counts_shift_as_win_and_specific_does_not() -> None:
    result = _analyse(_retrain_set())
    raw, specific = result["summary"]["raw"], result["summary"]["specific"]
    assert raw["wins"] == {"good": 4, "shift": 4, "null": 0}
    assert specific["wins"]["good"] == 4
    assert specific["wins"]["shift"] == 0
    assert raw["pieces_without_winner"] == 0
    off = result["summary"]["off_target"]
    assert off["shift"]["pieces_above_factor"] == 4
    assert off["good"]["pieces_above_factor"] == 0


def test_bootstrap_ranking_and_refutation_flag() -> None:
    result = _analyse(_retrain_set())
    specific = result["summary"]["specific"]
    assert specific["bootstrap"]["ranking"][0] == "good"
    assert specific["bootstrap"]["pairs"]["good-null"]["different"] is True
    assert specific["refuting_result_holds"] is False
    assert result["summary"]["raw"]["share_without_winner"] == 0.0


def test_piece_rows_follow_evaluation_order() -> None:
    data = _retrain_set()
    result = _analyse(data, flagged=frozenset({7}))
    rows = result["pieces"]
    assert [row["piece"] for row in rows] == list(PIECES)
    assert [row["flagged"] for row in rows] == [False, True, False, False]
    expected = data.method_drops["good"][1, 7] - data.random_drops[:, 7].mean()
    assert rows[1]["raw"]["good"]["excess"] == pytest.approx(expected)
    assert rows[1]["raw"]["random_sd"] == pytest.approx(np.std(data.random_drops[:, 7], ddof=1))


def test_copy_flag_split() -> None:
    result = _analyse(_retrain_set(), flagged=frozenset({7, 9}))
    split = result["summary"]["raw"]["by_copy_flag"]
    assert split["flagged"]["n_pieces"] == 2 and split["unflagged"]["n_pieces"] == 2
    assert split["flagged"]["wins"]["good"] == 2


def test_analyse_needs_three_random_runs() -> None:
    with pytest.raises(ValueError, match="za mało"):
        _analyse(_retrain_set(n_random=2))


def test_threshold_factor_checks_registered_value() -> None:
    assert verdict.threshold_factor(20, registered=2.35, n_registered=20) == pytest.approx(2.351, abs=1e-3)
    assert verdict.threshold_factor(6, registered=2.35, n_registered=20) == pytest.approx(3.145, abs=1e-3)
    with pytest.raises(ValueError, match="pi_threshold"):
        verdict.threshold_factor(20, registered=2.5, n_registered=20)


def test_read_flagged(tmp_path: Path) -> None:
    path = tmp_path / "copies.csv"
    path.write_text(
        "piece,max_len,unit_id,flagged\n0,3,5,false\n1,30,6,true\n2,40,7,true\n", encoding="utf-8"
    )
    assert verdict.read_flagged(path) == frozenset({1, 2})


def test_default_ranking_skips_clamp3() -> None:
    assert verdict.build_parser().parse_args([]).methods == ["gradcos", "ngram"]


def test_excluded_methods() -> None:
    assert verdict.excluded_methods(["gradcos", "ngram"]) == {
        "excluded_methods": ["clamp3"],
        "exclusion_reason": verdict.EXCLUSION_REASON,
    }
    assert verdict.excluded_methods(["gradcos", "clamp3", "ngram"]) == {}
