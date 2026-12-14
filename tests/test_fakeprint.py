"""K5 fakeprint and K2 peaks (x5.signal): properties on synthetic audio, and the cached fakeprints when the data is here."""
import numpy as np
import pytest

from x5.data import SR
from x5.signal.fakeprint import FP_FREQS, fakeprint
from x5.signal.peaks import predicted_peaks


def comb(f_lat, seconds=10.0, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = 0.05 * r.standard_normal(len(t))
    for f in np.arange(f_lat, 7_500, f_lat):
        x += 0.003 * np.sin(2 * np.pi * f * t)
    return x.astype(np.float32)


def test_fakeprint_is_in_unit_range_on_its_grid():
    fp = fakeprint(comb(50))
    assert fp.shape == FP_FREQS.shape and fp.min() == 0.0 and abs(fp.max() - 1.0) < 1e-6


def test_fakeprint_peaks_sit_on_the_predicted_grid():
    fp = fakeprint(comb(50))

    def nearest(f):
        return np.abs(FP_FREQS[None] - np.asarray(f)[:, None]).argmin(1)
    on, off = nearest(predicted_peaks("TTM01_MusicGen")), nearest(predicted_peaks("TTM01_MusicGen", shift=0.5))
    assert fp[on].mean() > 3 * fp[off].mean()


def test_short_clip_is_padded():
    assert fakeprint(comb(100, seconds=0.5)).shape == FP_FREQS.shape


def test_reproduces_cached_fakeprints():
    from x5.a1.common import FP_CACHE
    from x5.data import load_audio, load_meta
    if not FP_CACHE.exists():
        pytest.skip("no fakeprint cache (data/README.md)")
    try:
        meta = load_meta()
    except Exception as e:                       # no FakeMusicCaps here
        pytest.skip(f"no data: {e}")
    X = np.load(FP_CACHE, mmap_mode="r")
    if X.shape[0] != len(meta):
        pytest.skip("cache does not match the clip table")
    for i in np.random.default_rng(0).choice(len(meta), 6, replace=False):
        assert np.array_equal(fakeprint(load_audio(meta.path[i])[0]), X[i]), meta.path[i]
