"""Wspólna siatka czas–częstotliwość dla map atrybucji wszystkich detektorów.

Siatka to STFT wyuczonych detektorów (D1, D3): 16 kHz, n_fft = 2048, hop = 512, okno Hann, okno audio 5 s od 2,5 s,
czyli 7,8125 Hz na bin i 32 ms na ramkę. Mapy D1 i D3 powstają na niej wprost. D0 nie ma osi czasu, a jego profil
(0,98 Hz na bin) jest sumowany do binów tej siatki, więc udział masy w paśmie nie zmienia się przy przejściu na siatkę.
Każda mapa jest sprowadzana do profilu częstotliwości (|atrybucja| zsumowana po czasie), bo piki są stałe w czasie.

    from x5.grid import COMMON_FREQS, to_common, resolvable
"""
import numpy as np

from .data import SR
from .detectors import D1_CFG

COMMON_N_FFT, COMMON_HOP = D1_CFG["N_FFT"], D1_CFG["HOP"]
COMMON_FREQS = np.fft.rfftfreq(COMMON_N_FFT, 1 / SR)
COMMON_BIN_HZ = float(COMMON_FREQS[1] - COMMON_FREQS[0])
HANN_MAINLOBE_BINS = 2.0   # połowa szerokości listka głównego okna Hann, w binach


def to_common(P, fr, common=COMMON_FREQS):
    """Profile [N, F] na częstotliwościach `fr` → [N, len(common)]: masa każdego binu trafia do najbliższego binu siatki."""
    P, fr = np.atleast_2d(np.asarray(P, np.float64)), np.asarray(fr, float)
    if len(fr) == len(common) and np.allclose(fr, common):
        return P.astype(np.float32)
    step = common[1] - common[0]
    j = np.clip(np.round((fr - common[0]) / step).astype(int), 0, len(common) - 1)
    out = np.zeros((P.shape[0], len(common)))
    for k in range(P.shape[0]):
        out[k] = np.bincount(j, weights=P[k], minlength=len(common))
    return out.astype(np.float32)


def resolvable(f_lat, bin_hz, mainlobe_bins=HANN_MAINLOBE_BINS):
    """Czy wejście detektora z binami `bin_hz` oddziela piki k·f_lat od siatki przesuniętej o f_lat/2.

    Przy oknie Hann pik rozlewa się na ±2 biny. Gdy f_lat/2 jest mniejsze, pik wchodzi w maskę siatki przesuniętej
    i test masy nie odróżni pików od kontroli. Dla D1 i D3 (7,81 Hz na bin) dotyczy to StableAudio (f_lat/2 = 10,8 Hz)."""
    return bool(f_lat / 2 > mainlobe_bins * bin_hz)
