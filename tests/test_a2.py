"""A2 on synthetic data: zero-shot NMF, confusion vs similarity, mains-hum control (CPU, seconds)."""
import numpy as np
import pandas as pd

from x5.a1.hum import clip_scores
from x5.a2.similarity import pairs_table, permutation_test, similarity_matrices, to_real
from x5.a2.zeroshot import ZeroShotNMF, purity

D = 600
GRID = np.arange(D)


def smooth(r):
    """A 'real' fakeprint: a broad random bump, no narrow peaks."""
    c, w = r.uniform(100, 500), r.uniform(80, 200)
    return np.exp(-0.5 * ((GRID - c) / w) ** 2) * r.uniform(0.5, 1.0)


def peaky(r, step):
    """A 'generated' fakeprint: the smooth part plus a comb of 1-bin peaks every `step` bins."""
    x = 0.5 * smooth(r)
    x[np.arange(step // 2, D, step)] += r.uniform(0.6, 1.0)
    return x


def data(n=60, seed=0):
    r = np.random.default_rng(seed)
    X = [smooth(r) for _ in range(n)] + [peaky(r, 20) for _ in range(n)] + [peaky(r, 50) for _ in range(n)]
    y = np.repeat(["real", "g20", "g50"], n)
    X = np.stack(X)
    return (X / X.max(1, keepdims=True)).astype(np.float32), y


def test_zeroshot_scores_peaky_clips_higher_without_labels():
    X, y = data()
    m = ZeroShotNMF(n_components=6, seed=0).fit(X[::2])
    s = m.score(X[1::2])
    yy = y[1::2]
    assert s[yy != "real"].min() > np.quantile(s[yy == "real"], 0.95)
    assert m.atom_peakiness().max() > 0.5 and m.atom_peakiness().min() < 0.1


def test_zeroshot_atoms_separate_the_two_combs():
    X, y = data()
    m = ZeroShotNMF(n_components=6, seed=0).fit(X)
    fake = y != "real"
    rows, mean = purity(y[fake], m.activations(X[fake]).argmax(1))
    assert mean > 0.9


def test_purity_ignores_noise():
    rows, mean = purity(np.array(["a", "a", "b", "b"]), np.array([0, 0, 1, -1]))
    assert mean == 1.0 and [r["size"] for r in rows] == [2, 1]


def test_confusion_following_similarity_is_detected():
    gens = ["g1", "g2", "g3", "g4", "g5"]
    r = np.random.default_rng(0)
    base = {g: r.standard_normal(200) for g in gens}
    base["g2"] = base["g1"] + 0.3 * r.standard_normal(200)               # g1 ~ g2, g4 ~ g5
    base["g5"] = base["g4"] + 0.3 * r.standard_normal(200)
    X = np.stack([np.abs(base[g] + 0.1 * r.standard_normal(200)) for g in gens for _ in range(5)])
    cls = np.repeat(gens, 5)
    sim, sim_n = similarity_matrices(X, cls, np.ones(len(cls), bool), gens, np.arange(200.0))
    near = {"g1": "g2", "g2": "g1", "g3": "g1", "g4": "g5", "g5": "g4"}
    conf = {g: {h: (0.8 if h == near[g] else 0.05) for h in ["real", *gens] if h != g} for g in gens}
    pairs = pairs_table(conf, gens, sim, sim_n)
    raw = permutation_test(pairs, gens, sim, sim_n)[0]
    assert raw["n_perm"] == 120 and raw["rho"] > 0.3
    assert raw["top1"].startswith("4/") or raw["top1"].startswith("5/")
    assert to_real(conf, gens) == {g: 0.05 for g in gens}


def test_hum_comb_is_found_on_its_own_grid():
    sr = 16_000
    t = np.arange(10 * sr) / sr
    noise = 0.05 * np.random.default_rng(0).standard_normal(len(t))
    hum50 = noise + sum(0.01 * np.sin(2 * np.pi * 50 * k * t) for k in range(1, 20))
    s0, s50 = clip_scores(noise, sr), clip_scores(hum50, sr)
    assert abs(s0["low_50"]) < 1.0 and abs(s0["low_60"]) < 1.0
    assert s50["low_50"] > 10 and abs(s50["low_60"]) < 3.0
    assert pd.Series(s50).idxmax() == "low_50"
