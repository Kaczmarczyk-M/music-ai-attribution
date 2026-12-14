"""K5 (Osoba 1): the fakeprint [Afchar25, Fourier25 §4.1], the feature of D0 and of the zero-shot NMF (A2).

    from x5.signal.fakeprint import FP_FREQS, fakeprint
    fp = fakeprint(x)          # mono at 16 kHz → vector on FP_FREQS (1–7 kHz, 0.98 Hz per bin), values in [0, 1]

Welch spectrum (Hann, 2^14 points, 50 % overlap) → dB → minus the local minimum over 200 Hz (wider than the peak
spacing, max f_lat = 100 Hz) → band → scaled to [0, 1]. Reproduces the cached fakeprints
(results/osoba2/X_fakeprint_nfft16384_win200_1000-7000.npy, data/README.md) bit for bit.
Note (A2, robustness): the dB step adds a fixed floor of 1e-12, so on clips with very little energy in 1–7 kHz the
fakeprint, and so D0, changes with the playback level; the learned detectors normalise each clip and do not.
"""
import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d

from ..data import BAND, SR

FP_NFFT = 2 ** 14       # [Fourier25 §4.1]: ~0.98 Hz per bin at 16 kHz
FP_MIN_WIN_HZ = 200.0   # local-minimum window, wider than the peak spacing (max f_lat = 100 Hz)
FLOOR = 1e-12           # added to the power before dB

_f = np.fft.rfftfreq(FP_NFFT, 1 / SR)
FP_FREQS = _f[(_f >= BAND[0]) & (_f <= BAND[1])]   # frequency of each fakeprint bin (Hz)


def fakeprint(x, sr=SR, band=BAND):
    """Welch (Hann, 50 %) → dB → minus the local minimum → band → [0, 1]. Input: mono at rate sr."""
    x = np.asarray(x, np.float32)
    if len(x) < FP_NFFT:
        x = np.pad(x, (0, FP_NFFT - len(x)))
    f, psd = signal.welch(x, fs=sr, window="hann", nperseg=FP_NFFT, noverlap=FP_NFFT // 2, detrend=False)
    db = 10 * np.log10(psd + FLOOR)
    win = max(3, int(round(FP_MIN_WIN_HZ / (f[1] - f[0]))))
    resid = db - minimum_filter1d(db, size=win, mode="nearest")
    fp = resid[(f >= band[0]) & (f <= band[1])]
    return ((fp - fp.min()) / (fp.max() - fp.min() + 1e-12)).astype(np.float32)


compute = fakeprint
