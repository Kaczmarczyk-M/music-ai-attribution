"""Zastępniki K5 (fakeprint) i K2 (piki) używane przez D0, dopóki Osoba 1 nie dostarczy x5.signal.

Gdy będzie moduł Osoby 1, wystarczy podmienić import w x5/detectors.py:
    from x5.signal.fakeprint import compute as fakeprint
"""
import json

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d

from .data import BAND, CONTRACTS, GENS, SR

FP_NFFT = 2 ** 14       # [Fourier25 §4.1]: przy 16 kHz ~0,98 Hz na bin
FP_MIN_WIN_HZ = 200.0   # okno lokalnego minimum, szersze niż odstęp pików (max f_lat = 100 Hz)

_f = np.fft.rfftfreq(FP_NFFT, 1 / SR)
FP_FREQS = _f[(_f >= BAND[0]) & (_f <= BAND[1])]   # częstotliwości binów fakeprintu (Hz)


def fakeprint(x, sr=SR, band=BAND):
    """Welch (Hann, 50%) → dB → odjęcie lokalnego minimum → pasmo → [0, 1]. Wejście: mono w Fs = sr."""
    x = np.asarray(x, np.float32)
    if len(x) < FP_NFFT:
        x = np.pad(x, (0, FP_NFFT - len(x)))
    f, psd = signal.welch(x, fs=sr, window="hann", nperseg=FP_NFFT, noverlap=FP_NFFT // 2, detrend=False)
    db = 10 * np.log10(psd + 1e-12)
    win = max(3, int(round(FP_MIN_WIN_HZ / (f[1] - f[0]))))
    resid = db - minimum_filter1d(db, size=win, mode="nearest")
    fp = resid[(f >= band[0]) & (f <= band[1])]
    return ((fp - fp.min()) / (fp.max() - fp.min() + 1e-12)).astype(np.float32)


def peaks_from_file(gen, contracts=CONTRACTS):
    """K2: contracts/peaks/<gen>.json (lista Hz albo rekordy z freq_hz) lub .csv z kolumną freq_hz. None, gdy brak."""
    for p in [contracts / "peaks" / f"{gen}.json", contracts / "peaks" / f"{gen}.csv"]:
        if not p.exists():
            continue
        if p.suffix == ".csv":
            import pandas as pd
            return pd.read_csv(p).freq_hz.to_numpy(float)
        d = json.loads(p.read_text())
        if isinstance(d, dict):
            d = d.get("peaks", d.get("freq_hz", d))
        return np.array([x["freq_hz"] if isinstance(x, dict) else x for x in d], float)
    return None


def predicted_peaks(gen, band=BAND, shift=0.0):
    """Piki z pliku K2 (przycięte do pasma), a bez pliku kalkulator k·f_lat. shift = 0.5 daje siatkę kontrolną."""
    f = peaks_from_file(gen) if shift == 0 else None
    if f is not None:
        return f[(f >= band[0]) & (f <= band[1])]
    fl = GENS[gen]["f_lat"]
    if not fl:
        raise ValueError(f"{gen}: brak f_lat i brak pliku pików")
    k = np.arange(np.ceil(band[0] / fl), np.floor(band[1] / fl) + 1)
    return (k + shift) * fl
