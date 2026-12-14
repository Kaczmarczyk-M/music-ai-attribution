import numpy as np

from x5.data import BAND, GENS
from x5.signal.fakeprint import FP_FREQS
from x5.signal.peaks import predicted_peaks
from x5.grid import COMMON_BIN_HZ, COMMON_FREQS, resolvable, to_common
from x5.masstest import mass, mass_row, peak_mask


def test_common_grid_is_d1_stft():
    assert np.isclose(COMMON_BIN_HZ, 7.8125)
    assert len(COMMON_FREQS) == 1025


def test_to_common_keeps_mass():
    P = np.random.default_rng(0).random((3, len(FP_FREQS)))
    Q = to_common(P, FP_FREQS)
    assert Q.shape == (3, len(COMMON_FREQS))
    assert np.allclose(Q.sum(1), P.sum(1), rtol=1e-5)
    band = (COMMON_FREQS >= BAND[0] - COMMON_BIN_HZ) & (COMMON_FREQS <= BAND[1] + COMMON_BIN_HZ)
    assert Q[:, ~band].sum() == 0


def test_to_common_identity_on_common_grid():
    P = np.random.default_rng(1).random((2, len(COMMON_FREQS))).astype(np.float32)
    assert np.array_equal(to_common(P, COMMON_FREQS), P)


def test_resolvable():
    fp_bin = FP_FREQS[1] - FP_FREQS[0]
    assert all(resolvable(g["f_lat"], fp_bin) for g in GENS.values())
    assert resolvable(GENS["TTM01_MusicGen"]["f_lat"], COMMON_BIN_HZ)
    assert resolvable(GENS["TTM03_AudioLDM2"]["f_lat"], COMMON_BIN_HZ)
    assert not resolvable(GENS["TTM04_StableAudio"]["f_lat"], COMMON_BIN_HZ)


def test_peak_mask_at_least_half_bin():
    _, m = peak_mask(COMMON_FREQS, [1000.0], delta=0.1)
    assert m.sum() == 1


def _profiles(gen, n, on_peaks):
    fr = FP_FREQS
    P = np.ones((n, len(fr)))
    if on_peaks:
        _, m = peak_mask(fr, predicted_peaks(gen))
        in_band = (fr >= BAND[0]) & (fr <= BAND[1])
        P[:, np.flatnonzero(in_band)[m]] += 5
    return P


def test_mass_uniform_profile_has_lift_one():
    P = _profiles("TTM01_MusicGen", 4, on_peaks=False)
    ms, exp = mass(P, FP_FREQS, predicted_peaks("TTM01_MusicGen"))
    assert np.allclose(ms / exp, 1.0)


def test_mass_row_detects_peaks_and_rejects_uniform():
    g = "TTM01_MusicGen"
    P = np.vstack([_profiles(g, 30, True), _profiles(g, 30, False)])
    cls = np.array([g] * 30 + ["real"] * 30)
    cap = np.tile(np.arange(30), 2)
    on = mass_row(P, FP_FREQS, cls, cap, g, predicted_peaks(g), predicted_peaks(g, shift=0.5), n_random=50)
    assert on["on_peaks"] and on["lift"][0] > 2
    flat = mass_row(np.ones_like(P), FP_FREQS, cls, cap, g, predicted_peaks(g), predicted_peaks(g, shift=0.5),
                    n_random=50)
    assert not flat["on_peaks"]


def test_mass_row_skips_empty_profiles():
    """Grad-CAM po ReLU bywa zerowy w całym paśmie: taki klip nie ma rozkładu masy i nie może dać nan w wierszu."""
    g = "TTM01_MusicGen"
    P = np.vstack([_profiles(g, 30, True), _profiles(g, 30, False)])
    P[:5] = 0
    cls = np.array([g] * 30 + ["real"] * 30)
    cap = np.tile(np.arange(30), 2)
    row = mass_row(P, FP_FREQS, cls, cap, g, predicted_peaks(g), predicted_peaks(g, shift=0.5), n_random=50)
    assert row["n"] == 25 and row["n_empty"] == 5
    assert np.all(np.isfinite(row["lift"])) and row["on_peaks"]
