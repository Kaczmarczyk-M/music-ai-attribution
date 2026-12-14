"""Testy statystyki kroku 19: kwantyl t, reguła na utwór, swoistość i wspólny bootstrap."""

from __future__ import annotations

import math

import numpy as np
import pytest

from partb.analysis import stats


@pytest.mark.parametrize(
    ("q", "df", "expected"),
    [
        (0.975, 1, 12.7062047),
        (0.975, 5, 2.5705818),
        (0.99, 5, 3.3649300),
        (0.95, 10, 1.8124611),
        (0.975, 30, 2.0422725),
        (1 - 0.05 / 3, 19, 2.2943),
        (0.5, 7, 0.0),
    ],
)
def test_student_t_ppf_matches_tables(q: float, df: int, expected: float) -> None:
    assert stats.student_t_ppf(q, df) == pytest.approx(expected, abs=2e-4)


def test_student_t_ppf_is_symmetric_and_checks_input() -> None:
    assert stats.student_t_ppf(0.1, 4) == pytest.approx(-stats.student_t_ppf(0.9, 4), abs=1e-9)
    for q, df in ((0.0, 3), (1.0, 3), (0.5, 0)):
        with pytest.raises(ValueError):
            stats.student_t_ppf(q, df)


def test_prediction_factor_reproduces_registered_threshold() -> None:
    factor = stats.prediction_factor(20)
    assert factor == pytest.approx(2.2943 * math.sqrt(1 + 1 / 20), abs=1e-3)
    assert round(factor, 2) == 2.35
    assert stats.prediction_factor(6) == pytest.approx(
        stats.student_t_ppf(1 - 0.05 / 3, 5) * math.sqrt(7 / 6)
    )
    assert stats.prediction_factor(6) == pytest.approx(3.145, abs=1e-3)
    with pytest.raises(ValueError, match="n_random"):
        stats.prediction_factor(2)


def test_piece_rule_uses_sample_sd() -> None:
    random = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    method = np.array([2.5 + 2.0 * np.std([1, 2, 3, 4], ddof=1), 1.0])
    rule = stats.piece_rule(method, random, factor=2.0)
    assert rule.random_sd[0] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert rule.excess.tolist() == pytest.approx([method[0] - 2.5, 1.0])
    assert rule.z[0] == pytest.approx(2.0)
    assert rule.wins.tolist() == [False, True]


def test_piece_rule_wins_strictly_above_threshold() -> None:
    random = np.array([[0.0], [2.0], [4.0]])
    sd = float(np.std([0.0, 2.0, 4.0], ddof=1))
    above = stats.piece_rule(np.array([2.0 + 2.0 * sd + 1e-9]), random, factor=2.0)
    assert above.wins.tolist() == [True]
    with pytest.raises(ValueError, match="kształt"):
        stats.piece_rule(np.zeros(2), np.zeros((3, 3)), factor=2.0)


def test_specific_matrix_subtracts_mean_of_other_pieces() -> None:
    drops = np.array([[10.0, 2.0, 4.0], [1.0, 1.0, 1.0]])
    expected = np.array([[10.0 - 3.0, 2.0 - 7.0, 4.0 - 6.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(stats.specific_matrix(drops), expected)
    assert stats.specific_drop(drops[0], 1) == pytest.approx(-5.0)
    assert stats.off_target_mean(drops[0], 1) == pytest.approx(7.0)


def test_common_shift_cancels_in_specific_drop() -> None:
    rng = np.random.default_rng(0)
    drops = rng.normal(size=(4, 10))
    shifted = drops + np.array([[50.0], [0.0], [-3.0], [7.0]])
    np.testing.assert_allclose(stats.specific_matrix(shifted), stats.specific_matrix(drops), atol=1e-12)


def _synthetic(effect: float, seed: int = 1) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    random = rng.normal(0.0, 1.0, size=(20, 30)) + rng.normal(0.0, 5.0, size=30)
    centre = random.mean(axis=0)
    methods = {
        "good": centre + effect + rng.normal(0.0, 1.0, size=30),
        "null": centre + rng.normal(0.0, 1.0, size=30),
    }
    return methods, random


def test_joint_bootstrap_intervals() -> None:
    methods, random = _synthetic(effect=4.0)
    result = stats.joint_bootstrap(
        methods, random, factor=2.35, n_resamples=2000, rng=np.random.default_rng(3)
    )
    good, null = result["methods"]["good"], result["methods"]["null"]
    assert good["mean_excess"]["low"] > 0 and null["mean_excess"]["low"] < 0 < null["mean_excess"]["high"]
    assert good["win_share"]["estimate"] > null["win_share"]["estimate"]
    pair = result["pairs"]["good-null"]
    assert pair["low"] > 0 and pair["different"] is True
    assert result["ranking"] == ["good", "null"]
    assert 0.0 <= result["no_winner_share"]["low"] <= result["no_winner_share"]["high"] <= 1.0
    assert result["n_resamples"] == 2000


def test_joint_bootstrap_resamples_random_runs() -> None:
    methods, random = _synthetic(effect=0.0)
    rng_a, rng_b = np.random.default_rng(9), np.random.default_rng(9)
    first = stats.joint_bootstrap(methods, random, factor=2.35, n_resamples=500, rng=rng_a)
    collapsed = np.repeat(random[:1], 20, axis=0) + 1e-9 * np.arange(20)[:, None]
    second = stats.joint_bootstrap(methods, collapsed, factor=2.35, n_resamples=500, rng=rng_b)
    assert first["methods"]["null"]["mean_excess"] != second["methods"]["null"]["mean_excess"]


def test_joint_bootstrap_is_reproducible() -> None:
    methods, random = _synthetic(effect=1.0)
    first = stats.joint_bootstrap(methods, random, factor=2.35, n_resamples=300, rng=np.random.default_rng(5))
    second = stats.joint_bootstrap(
        methods, random, factor=2.35, n_resamples=300, rng=np.random.default_rng(5)
    )
    assert first == second
