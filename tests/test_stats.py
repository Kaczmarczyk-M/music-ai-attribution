import json

import numpy as np

from x5.common.stats import bootstrap_ci, diff_of_means_ci, fmt, save_result, vs_control


def test_bootstrap_ci_value_and_interval():
    v = np.random.default_rng(0).normal(3.0, 1.0, 400)
    est, lo, hi = bootstrap_ci(v)
    assert est == v.mean()
    assert lo < est < hi
    assert hi - lo < 0.4          # ±2·SE ≈ ±0,1


def test_bootstrap_ci_resamples_whole_groups():
    """Grupa o stałej wartości: każde losowanie bierze całą grupę, więc średnia leży w siatce wartości grup."""
    values = np.repeat([0.0, 1.0], [10, 10])
    groups = np.repeat(["a", "b"], 10)
    est, lo, hi = bootstrap_ci(values, groups, n=500)
    assert est == 0.5
    assert {lo, hi} <= {0.0, 0.5, 1.0}


def test_bootstrap_ci_is_seeded():
    v = np.arange(50.0)
    assert bootstrap_ci(v, seed=3) == bootstrap_ci(v, seed=3)


def test_vs_control_is_paired_difference():
    a, b = np.arange(10.0), np.arange(10.0) - 2
    assert vs_control(a, b) == (2.0, 2.0, 2.0)


def test_diff_of_means_ci_two_samples():
    r = np.random.default_rng(1)
    a, b = r.normal(5, 1, 300), r.normal(2, 1, 200)
    est, lo, hi = diff_of_means_ci(a, np.arange(300), b, np.arange(200))
    assert est == a.mean() - b.mean()
    assert lo < 3 < hi or abs(est - 3) < 0.3
    assert lo > 2.5 and hi < 3.5


def test_fmt():
    assert fmt((0.5, 0.25, 0.75)) == "0.500 [0.250, 0.750]"


def test_save_result_writes_manifest(tmp_path):
    path = save_result("x", {"a": 1}, inputs={"k": "v"}, out_dir=tmp_path, seed=7, device="cpu")
    d = json.loads(path.read_text())
    assert d["result"] == {"a": 1}
    m = d["run_manifest"]
    assert m["name"] == "x" and m["seed"] == 7 and m["inputs"] == {"k": "v"}
    assert {"time", "commit", "machine", "python"} <= set(m)
