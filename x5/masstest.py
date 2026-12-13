"""Test masy (A1): jaki udział profilu atrybucji w paśmie 1–7 kHz leży na przewidzianych pikach dekodera.

mass = udział masy profilu w masce ±DELTA_HZ wokół pików, lift = mass / udział binów w masce (1 = brak preferencji).
Kontrole: (a) ta sama maska przesunięta o f_lat/2, na tych samych klipach (sparowane); (b) tyle samo pików w losowych
miejscach pasma (N_RANDOM losowań, p-wartość); (c) ta sama maska na klipach real. Przedziały: bootstrap po opisach.
Wiersz jest „on peaks”, gdy dolna granica liftu > 1, sparowana różnica do (a) > 0, p < 0,05 wobec (b) i lift > (c).
Ten sam kod co w notebooks/experiments.ipynb (krok 5).
"""
import numpy as np

from .common.stats import bootstrap_ci, vs_control
from .data import BAND

DELTA_HZ = 3.0      # połowa szerokości maski wokół piku; obejmuje cały pik w rozdzielczości fakeprintu
N_RANDOM = 200      # losowe maski kontroli (b); najmniejsze możliwe p to 1/201


def peak_mask(fr, peaks, delta=DELTA_HZ, band=BAND):
    """(biny w paśmie, maska binów pasma w odległości ≤ delta od piku). Co najmniej pół binu dla zgrubnych profili."""
    fr = np.asarray(fr, float)
    in_band = (fr >= band[0]) & (fr <= band[1])
    d = np.min(np.abs(fr[in_band, None] - np.asarray(peaks)[None]), axis=1)
    return in_band, d <= max(delta, (fr[1] - fr[0]) / 2)


def mass(P, fr, peaks, delta=DELTA_HZ, band=BAND):
    """Udział masy każdego profilu w paśmie, który leży w masce, i udział binów w masce (masa oczekiwana)."""
    in_band, m = peak_mask(fr, peaks, delta, band)
    Pb = np.asarray(P)[:, in_band]
    return Pb[:, m].sum(1) / Pb.sum(1), m.mean()


def random_lift(P, fr, n_peaks, n=N_RANDOM, seed=0, delta=DELTA_HZ, band=BAND):
    """Kontrola (b): średni lift dla n_peaks pików w losowych miejscach pasma (bez okresowości), dla każdego losowania."""
    fr = np.asarray(fr, float)
    in_band = (fr >= band[0]) & (fr <= band[1])
    Pb, r = np.asarray(P)[:, in_band], np.random.default_rng(seed)
    out = []
    for _ in range(n):
        _, m = peak_mask(fr, r.uniform(*band, size=n_peaks), delta, band)
        out.append((Pb[:, m].sum(1) / Pb.sum(1) / m.mean()).mean())
    return np.array(out)


def mass_row(P, fr, cls, cap, gen, peaks, peaks_shifted, n_random=N_RANDOM, seed=0, delta=DELTA_HZ):
    """Jeden wiersz tabeli testu masy dla profili P [N, F] klipów o klasach `cls` i opisach `cap`.
    Klipy z zerowym profilem w paśmie (np. Grad-CAM po ReLU) nie mają rozkładu masy i są pomijane (n_empty)."""
    cls, cap, P = np.asarray(cls), np.asarray(cap), np.asarray(P)
    fr = np.asarray(fr, float)
    nonzero = P[:, (fr >= BAND[0]) & (fr <= BAND[1])].sum(1) > 0
    sel, real_sel = (cls == gen) & nonzero, (cls == "real") & nonzero
    n_empty = int(((cls == gen) & ~nonzero).sum())
    ms, exp = mass(P[sel], fr, peaks, delta)
    ms_sh, exp_sh = mass(P[sel], fr, peaks_shifted, delta)
    ms_re, _ = mass(P[real_sel], fr, peaks, delta)
    lift, lift_sh, lift_re = ms / exp, ms_sh / exp_sh, ms_re / exp
    rnd = random_lift(P[sel], fr, len(peaks), n_random, seed, delta)
    row = dict(gen=gen, n=int(sel.sum()), n_empty=n_empty, expected=round(float(exp), 3),
               lift=bootstrap_ci(lift, cap[sel]), lift_shifted=bootstrap_ci(lift_sh, cap[sel]),
               lift_real=bootstrap_ci(lift_re, cap[real_sel]), diff_vs_shifted=vs_control(lift, lift_sh, cap[sel]),
               p_random=float((1 + (rnd >= lift.mean()).sum()) / (1 + n_random)))
    row["on_peaks"] = bool(row["lift"][1] > 1 and row["diff_vs_shifted"][1] > 0 and row["p_random"] < 0.05
                           and row["lift"][1] > row["lift_real"][2])
    return row
