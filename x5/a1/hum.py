"""Control: do real clips carry mains hum (50/60 Hz and harmonics), which falls on the 50 and 100 Hz peak grids?

    python -m x5.a1 hum [--n 300]

Real clips show a small peak pattern on the 50 Hz grid in the 1–7 kHz fakeprint (peaks_check). Mains hum would put
power at k·50 Hz (Europe) or k·60 Hz (Americas), strongest below 1 kHz. Per clip, Welch spectrum (2^15 points,
0.49 Hz per bin); prominence of a frequency = dB at the frequency (max within ±0.5 Hz) − median dB within ±5 Hz,
outside ±1.5 Hz. Comb score of a grid = mean prominence on k·F − mean prominence on the shifted grid (k + ½)·F.
Low band 40–1000 Hz (hum), high band 1–7 kHz (where the fakeprint and D0 look). Positive control: MusicGen clips,
whose decoder peaks sit on the 50 Hz grid in both bands. Question: is the high-band 50 Hz pattern of real clips
carried by clips with hum (Spearman between bands; high-band score with and without hum)?
Saves results/experiments/hum_check.json.
"""
import argparse

import numpy as np
from scipy import signal, stats

NPERSEG = 2 ** 15
PEAK_HZ, NEIGH_HZ, GAP_HZ = 0.5, 5.0, 1.5
LOW, HIGH = (40.0, 1000.0), (1000.0, 7000.0)
HUM_DB = 3.0     # comb score above which a clip counts as having hum


def spectrum_db(x, sr):
    f, p = signal.welch(np.asarray(x, np.float64), fs=sr, window="hann", nperseg=min(NPERSEG, len(x)),
                        noverlap=min(NPERSEG, len(x)) // 2, detrend=False)
    return f, 10 * np.log10(p + 1e-20)


def prominence(f, db, freqs):
    """dB at each frequency (max within ±PEAK_HZ) − median dB in the ring GAP_HZ..NEIGH_HZ around it."""
    df = f[1] - f[0]
    out = []
    for fc in freqs:
        i = int(round(fc / df))
        k, g, n = max(1, int(round(PEAK_HZ / df))), int(round(GAP_HZ / df)), int(round(NEIGH_HZ / df))
        ring = np.r_[db[max(0, i - n):max(0, i - g)], db[i + g + 1:i + n + 1]]
        out.append(db[max(0, i - k):i + k + 1].max() - np.median(ring))
    return np.asarray(out)


def comb_score(f, db, F, band):
    k = np.arange(np.ceil(band[0] / F), np.floor(band[1] / F) + 1)
    k = k[(k + 0.5) * F <= band[1]]
    return float(prominence(f, db, k * F).mean() - prominence(f, db, (k + 0.5) * F).mean())


def clip_scores(x, sr):
    f, db = spectrum_db(x, sr)
    return {f"{band}_{F}": comb_score(f, db, F, rng) for band, rng in (("low", LOW), ("high", HIGH)) for F in (50, 60)}


def main(argv=None):
    import pandas as pd

    from ..common.stats import bootstrap_ci
    from ..data import load_audio
    from .common import SEED, Clips, save

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args(argv)

    clips = Clips()
    r = np.random.default_rng(SEED)
    rows = []
    for c in ("real", "TTM01_MusicGen"):
        idx = np.sort(r.choice(np.flatnonzero(clips.cls == c), a.n, replace=False))
        for i in idx:
            x, sr = load_audio(clips.meta.path[i])
            rows.append(dict(cls=c, caption_id=clips.cap[i], **clip_scores(x, sr)))
    d = pd.DataFrame(rows)

    def ci(v, g):
        return list(bootstrap_ci(v, g, n=1000))

    res = {}
    for c, dc in d.groupby("cls"):
        g = dc.caption_id.to_numpy()
        res[c] = {col: dict(mean=ci(dc[col].to_numpy(), g), median=float(dc[col].median()),
                            share_above_3dB=float((dc[col] > HUM_DB).mean())) for col in dc.columns if "_" in col
                  and col != "caption_id"}
    real = d[d.cls == "real"]
    hum = (real.low_50 > HUM_DB) | (real.low_60 > HUM_DB)
    rho = stats.spearmanr(real.low_50, real.high_50)
    res["real_hum_vs_high_band"] = dict(
        share_with_hum=float(hum.mean()), share_hum_50=float((real.low_50 > HUM_DB).mean()),
        share_hum_60=float((real.low_60 > HUM_DB).mean()),
        spearman_low50_high50=[float(rho.statistic), float(rho.pvalue)],
        high_50_with_hum=ci(real.high_50[hum].to_numpy(), real.caption_id[hum].to_numpy()) if hum.sum() > 2 else None,
        high_50_without_hum=ci(real.high_50[~hum].to_numpy(), real.caption_id[~hum].to_numpy()))
    for c in res:
        print(c, {k: (round(v["mean"][0], 2) if isinstance(v, dict) and "mean" in v else v) for k, v in res[c].items()})
    save("hum_check", res, n=a.n, nperseg=NPERSEG, peak_hz=PEAK_HZ, neigh_hz=NEIGH_HZ, gap_hz=GAP_HZ, low=LOW, high=HIGH,
         hum_db=HUM_DB, seed=SEED)
