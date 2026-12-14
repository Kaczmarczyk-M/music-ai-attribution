"""Statystyka kroku 19: reguła przedziału predykcji na utwór, swoistość i wspólny bootstrap.

Reguła na utwór. Spadek log p metody to d, spadki z n losowych retrainingów to r_1..r_n. Metoda wygrywa,
gdy `d > mean(r) + k * sd(r)`, gdzie sd liczę z ddof=1. Czynnik k to górna granica jednostronnego
przedziału predykcji dla jednej nowej obserwacji z rozkładu normalnego:

    k = t_{n-1, 1 - alpha/m} * sqrt(1 + 1/n)

Przy alpha=0,05, m=3 metodach i n=20 daje to 2,2944 * 1,0247 = 2,351, czyli 2,35 z planu.
Przy innym n czynnik jest inny, np. przy n=6 ok. 3,15, więc liczę go z n zamiast brać stałą.
Kwantyl t liczę sam z regularyzowanej funkcji beta, bo scipy nie jest zależnością projektu.

Swoistość. Retraining top-20 może odsunąć cały model od base run mocniej niż losowy i obniżyć log p
wszystkich utworów. Spadek swoisty utworu p to spadek na p minus średni spadek na pozostałych
utworach wygenerowanych w tym samym przebiegu. Wspólne przesunięcie przebiegu znika z tej różnicy.
Tę samą wielkość liczę dla przebiegów losowych i stosuję tę samą regułę.

Bootstrap losuje naraz utwory i przebiegi losowe, ze zwracaniem, i za każdym razem liczy regułę
od nowa. Daje przedziały percentylowe średniej nadwyżki, udziału wygranych, różnic par metod
i udziału utworów bez zwycięzcy.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

ALPHA = 0.05
N_TESTS = 3
CI_LEVEL = 0.95
_EPS = 1e-15
_TINY = 1e-300
_MAX_ITER = 300


def _beta_fraction(x: float, a: float, b: float) -> float:
    """Ułamek łańcuchowy niepełnej funkcji beta, metoda Lentza."""
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    result = d
    for m in range(1, _MAX_ITER + 1):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > _TINY else _TINY)
            c = 1.0 + numerator / c
            c = c if abs(c) > _TINY else _TINY
            result *= c * d
        if abs(c * d - 1.0) < _EPS:
            return result
    raise ArithmeticError(f"ułamek łańcuchowy beta nie zbiegł dla x={x}, a={a}, b={b}")


def regularized_beta(x: float, a: float, b: float) -> float:
    """Regularyzowana niepełna funkcja beta `I_x(a, b)` dla x od 0 do 1."""
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"x={x} musi być w przedziale 0..1")
    if x in (0.0, 1.0):
        return x
    log_front = a * math.log(x) + b * math.log1p(-x) - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _beta_fraction(x, a, b) / a
    return 1.0 - math.exp(log_front) * _beta_fraction(1.0 - x, b, a) / b


def student_t_cdf(t: float, df: int) -> float:
    """Dystrybuanta rozkładu t Studenta z df stopniami swobody."""
    tail = 0.5 * regularized_beta(df / (df + t * t), df / 2.0, 0.5)
    return 1.0 - tail if t >= 0 else tail


def student_t_ppf(q: float, df: int) -> float:
    """Kwantyl rzędu q rozkładu t Studenta, bisekcja na dystrybuancie."""
    if not 0.0 < q < 1.0 or df < 1:
        raise ValueError(f"kwantyl wymaga 0 < q < 1 i df >= 1, jest q={q}, df={df}")
    if q < 0.5:
        return -student_t_ppf(1.0 - q, df)
    low, high = 0.0, 1.0
    while student_t_cdf(high, df) < q:
        high *= 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if student_t_cdf(middle, df) < q else (low, middle)
    return 0.5 * (low + high)


def prediction_factor(n_random: int, *, alpha: float = ALPHA, n_tests: int = N_TESTS) -> float:
    """Czynnik k reguły na utwór dla n_random losowych retrainingów, wzór w docstringu modułu."""
    if n_random < 3:
        raise ValueError(f"n_random={n_random}: reguła wymaga co najmniej 3 losowych retrainingów")
    return student_t_ppf(1.0 - alpha / n_tests, n_random - 1) * math.sqrt(1.0 + 1.0 / n_random)


@dataclass(frozen=True)
class PieceRule:
    """Reguła na utwór: średnia i sd losowych, nadwyżka metody, nadwyżka w sd i wygrane."""

    random_mean: np.ndarray
    random_sd: np.ndarray
    excess: np.ndarray
    z: np.ndarray
    wins: np.ndarray


def piece_rule(method: np.ndarray, random: np.ndarray, *, factor: float) -> PieceRule:
    """Reguła dla spadków metody [P] i spadków losowych [R, P] na tych samych utworach."""
    drops = np.asarray(method, dtype=np.float64)
    runs = np.asarray(random, dtype=np.float64)
    if runs.ndim != 2 or drops.shape != runs.shape[1:]:
        raise ValueError(f"zły kształt: metoda {drops.shape}, losowe {runs.shape}")
    mean = runs.mean(axis=0)
    sd = runs.std(axis=0, ddof=1)
    excess = drops - mean
    with np.errstate(divide="ignore", invalid="ignore"):
        z = excess / sd
    return PieceRule(mean, sd, excess, z, drops > mean + factor * sd)


def off_target_mean(drops: np.ndarray, column: int) -> float:
    """Średni spadek na utworach innych niż column w jednym przebiegu."""
    values = np.asarray(drops, dtype=np.float64)
    return float((values.sum() - values[column]) / (values.size - 1))


def specific_drop(drops: np.ndarray, column: int) -> float:
    """Spadek na utworze column minus średni spadek na pozostałych utworach tego przebiegu."""
    return float(np.asarray(drops, dtype=np.float64)[column] - off_target_mean(drops, column))


def specific_matrix(drops: np.ndarray) -> np.ndarray:
    """specific_drop dla każdego przebiegu [R] i utworu [N] naraz."""
    values = np.asarray(drops, dtype=np.float64)
    others = (values.sum(axis=1, keepdims=True) - values) / (values.shape[1] - 1)
    return values - others


def _interval(samples: np.ndarray, estimate: float) -> dict[str, float]:
    tail = 100.0 * (1.0 - CI_LEVEL) / 2.0
    low, high = np.percentile(samples, [tail, 100.0 - tail])
    return {"estimate": float(estimate), "low": float(low), "high": float(high)}


def _resampled_rule(
    method: np.ndarray, rnd: np.ndarray, factor: float, pieces: np.ndarray, runs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Średnia nadwyżka [B] i wygrane [B, P] dla wylosowanych utworów [B, P] i przebiegów [B, R]."""
    sub = rnd[runs[:, :, None], pieces[:, None, :]]
    mean, sd = sub.mean(axis=1), sub.std(axis=1, ddof=1)
    drops = method[pieces]
    return (drops - mean).mean(axis=1), drops > mean + factor * sd


def joint_bootstrap(
    methods: Mapping[str, np.ndarray],
    random: np.ndarray,
    *,
    factor: float,
    n_resamples: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Przedziały 95% z bootstrapu losującego naraz utwory i przebiegi losowe."""
    rnd = np.asarray(random, dtype=np.float64)
    n_runs, n_pieces = rnd.shape
    pieces = rng.integers(0, n_pieces, size=(n_resamples, n_pieces))
    runs = rng.integers(0, n_runs, size=(n_resamples, n_runs))
    names = list(methods)
    point = {name: piece_rule(methods[name], rnd, factor=factor) for name in names}
    sampled = {
        name: _resampled_rule(np.asarray(methods[name], float), rnd, factor, pieces, runs) for name in names
    }
    out_methods = {
        name: {
            "mean_excess": _interval(sampled[name][0], float(point[name].excess.mean())),
            "win_share": _interval(sampled[name][1].mean(axis=1), float(point[name].wins.mean())),
        }
        for name in names
    }
    pairs = {}
    for first, second in combinations(names, 2):
        diff = _interval(
            sampled[first][0] - sampled[second][0],
            float(point[first].excess.mean() - point[second].excess.mean()),
        )
        pairs[f"{first}-{second}"] = {**diff, "different": bool(diff["low"] > 0 or diff["high"] < 0)}
    no_winner = ~np.any([sampled[name][1] for name in names], axis=0)
    no_winner_point = ~np.any([point[name].wins for name in names], axis=0)
    return {
        "n_resamples": n_resamples,
        "ci_level": CI_LEVEL,
        "methods": out_methods,
        "pairs": pairs,
        "ranking": sorted(names, key=lambda name: -out_methods[name]["mean_excess"]["estimate"]),
        "no_winner_share": _interval(no_winner.mean(axis=1), float(no_winner_point.mean())),
    }
