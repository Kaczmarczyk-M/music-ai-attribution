import numpy as np
import pytest

from x5.evaluation import clip_scale, evaluate, frozen_threshold, logit


def test_frozen_threshold_flags_share_of_real():
    p = np.linspace(0, 1, 1001)
    y = np.zeros_like(p, dtype=int)
    thr = frozen_threshold(p, y, fpr=0.05)
    assert np.isclose((p >= thr).mean(), 0.05, atol=0.002)


def test_frozen_threshold_ignores_fake():
    p, y = np.array([0.1, 0.2, 0.99, 0.98]), np.array([0, 0, 1, 1])
    assert frozen_threshold(p, y, fpr=0.0) == 0.2


def test_evaluate_per_generator():
    cls = np.array(["real"] * 20 + ["g1"] * 20 + ["g2"] * 20)
    y = (cls != "real").astype(int)
    p = np.where(cls == "real", 0.1, np.where(cls == "g1", 0.9, 0.05))
    groups = np.tile(np.arange(20), 3)
    rows = evaluate("d", p, y, cls, groups, thr=0.5, mask=np.ones(60, bool), gens=["g1", "g2"], n=50)
    g1, g2 = rows
    assert g1["AUC"][0] == 1.0 and g1["TPR"][0] == 1.0 and g1["FPR"][0] == 0.0
    assert g2["AUC"][0] == 0.0 and g2["TPR"][0] == 0.0
    assert g1["n_real"] == g1["n_fake"] == 20


def test_evaluate_skips_nan():
    cls = np.array(["real", "real", "g", "g"])
    p = np.array([0.1, np.nan, 0.9, 0.8])
    rows = evaluate("d", p, (cls != "real").astype(int), cls, np.arange(4), 0.5, np.ones(4, bool), ["g"], n=20)
    assert rows[0]["n_real"] == 1


def test_clip_scale():
    assert clip_scale([0.0, 1.0, 3.0]) == 2.0     # pary: 1, 3, 2 → mediana 2


def test_logit_inverts_sigmoid():
    x = np.array([-3.0, 0.0, 2.5])
    assert np.allclose(logit(1 / (1 + np.exp(-x))), x)
    assert np.isfinite(logit([0.0, 1.0])).all()


@pytest.mark.parametrize("fpr", [0.01, 0.1])
def test_threshold_monotone_in_fpr(fpr):
    p = np.random.default_rng(0).random(500)
    assert frozen_threshold(p, np.zeros(500, int), fpr) >= frozen_threshold(p, np.zeros(500, int), 0.2)
