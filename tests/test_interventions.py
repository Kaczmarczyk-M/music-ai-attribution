"""Testy x5/signal/interventions.py na sygnałach syntetycznych (opis w notebooks/experiments.ipynb, krok 6).

    python -m pytest tests/test_interventions.py
    python tests/test_interventions.py          # to samo bez pytest; ostatnia linia: „N tests passed”
Kodeki wymagają ffmpeg w PATH.
"""
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from x5.signal.interventions import apply  # noqa: E402

SR = 16_000
T = np.arange(10 * SR) / SR


def tone(*freqs, amp=0.1):
    return sum(amp * np.sin(2 * np.pi * f * T) for f in freqs).astype(np.float32) + np.float32(1e-3) * \
        np.random.default_rng(0).standard_normal(len(T)).astype(np.float32)


def level(x, f, sr=SR):
    """Moduł widma całego klipu w binie najbliższym f."""
    X = np.abs(np.fft.rfft(x))
    return X[int(round(f * len(x) / sr))]


def test_notch_keeps_length_and_rate():
    y, sr = apply("notch", tone(1000), SR, freqs=[1000.0])
    assert sr == SR and len(y) == len(T) and y.dtype == np.float32


def test_notch_lowers_tone_to_background():
    x = tone(1000, 1025)
    y, _ = apply("notch", x, SR, freqs=[1000.0])
    assert level(y, 1000) < 0.05 * level(x, 1000)       # ton na notchowanej częstotliwości spada do tła
    assert np.isclose(level(y, 1025), level(x, 1025), rtol=1e-3)   # ton 25 Hz dalej bez zmian


def test_notch_leaves_bins_outside_untouched():
    x = tone(1000)
    y, _ = apply("notch", x, SR, freqs=[3000.0])
    X, Y = np.fft.rfft(x), np.fft.rfft(y)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    far = np.abs(f - 3000) > 2.5
    assert np.allclose(X[far], Y[far], atol=1e-3 * np.abs(X).max())


def test_wav16_only_rounds():
    x = tone(440)
    y, sr = apply("wav16", x, SR)
    assert sr == SR and np.max(np.abs(y - x)) <= 1 / 2**15


def test_codecs_keep_duration_and_remove_delay():
    if shutil.which("ffmpeg") is None:
        return
    from x5.data import to_sr
    x = tone(440, 1300) * (1 + 0.5 * np.sin(2 * np.pi * 3 * T)).astype(np.float32)   # obwiednia: jedno dopasowanie
    for codec in ("mp3", "aac", "opus"):
        y, sr = apply("transcode", x, SR, codec=codec, kbps=64)
        assert abs(len(y) / sr - len(x) / SR) < 1e-3
        yy = to_sr(y, sr, SR)
        n = min(len(x), len(yy)) - 200
        # przesunięcie o 1 próbkę obraca fazę tonu 1300 Hz o 0,5 rad, więc korelacja > 0,95 znaczy brak opóźnienia
        assert np.corrcoef(yy[200:n], x[200:n])[0, 1] > 0.95, codec


def test_speed_moves_tone():
    for factor in (0.9, 1.1):
        y, sr = apply("speed", tone(1000), SR, factor=factor)
        f = np.fft.rfftfreq(len(y), 1 / sr)
        assert abs(f[np.argmax(np.abs(np.fft.rfft(y)))] - 1000 * factor) < 1.0


def test_apply_rejects_bad_input():
    for bad in (lambda: apply("nope", tone(1), SR), lambda: apply("wav16", np.zeros((2, 10), np.float32), SR)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("brak ValueError")


def peak_hz(y, sr=SR):
    return np.fft.rfftfreq(len(y), 1 / sr)[np.argmax(np.abs(np.fft.rfft(y)))]


def test_gain_scales_and_clip_limits():
    y, _ = apply("gain", tone(1000), SR, db=-6.0)
    assert np.allclose(y, tone(1000) * 10 ** (-6 / 20), atol=1e-6)
    y, _ = apply("gain", tone(1000), SR, db=20.0, clip=True)
    assert np.abs(y).max() <= 1.0 and np.abs(apply("gain", tone(1000), SR, db=20.0)[0]).max() > 1.0


def test_slowed_reverb_lowers_pitch_and_keeps_level():
    x = tone(1000)
    y, sr = apply("slowed_reverb", x, SR, factor=0.85)
    assert sr == SR and len(y) > len(x)                                  # slower: longer
    assert abs(peak_hz(y) - 850) < 2.0
    assert abs(np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x ** 2)) - 1) < 1e-3


def test_pitch_moves_tone_keeps_length():
    y, sr = apply("pitch", tone(1000), SR, semitones=2)
    assert len(y) == len(T) and abs(peak_hz(y) - 1000 * 2 ** (2 / 12)) < 3.0


def test_remix_adds_other_and_boosts_bass():
    x, other = tone(1000), tone(80)
    y, sr = apply("remix", x, SR, other=other[: SR * 3])              # shorter "other" is looped
    assert len(y) == len(x) and sr == SR
    assert level(y, 80) > 0.5 * level(y, 1000)                         # -6 dB mix, then +6 dB below 150 Hz


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
