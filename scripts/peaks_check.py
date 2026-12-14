"""K2 (Osoba 1): czy piki z kontraktów są w danych? Etykiety „z pikami” / „bez pików” i szerokość pików.

    python scripts/peaks_check.py --selftest   # tylko sygnały syntetyczne, bez danych FakeMusicCaps
    python scripts/peaks_check.py              # pełne sprawdzenie → results/osoba1/peaks_check.json

KRYTERIUM, wersja 1 (2026-12-01). Zapisane przed uruchomieniem na danych; zmiana = nowa wersja z datą.

Statystyka na klip: kontrast c = średnia wąskiej składowej fakeprintu w ±1,5 Hz wokół pików z kontraktu
(k·f_lat w paśmie 1–7 kHz) minus to samo w ±1,5 Hz wokół siatki przesuniętej ((k+½)·f_lat).
Wąska składowa = fakeprint − mediana z okna 15 Hz (jak w kroku 2 notebooka). Fakeprinty z cache X (x5.signal.fakeprint).
Etykiety liczone na splicie train, kopie „<id> 2.wav” pominięte, dla siatki danego generatora:
  (a) dolna granica 95% CI średniego kontrastu generatora (bootstrap po caption_id, 2000 losowań, seed 0)
      > górna granica 95% CI średniego kontrastu klipów real na tej samej siatce;
  (b) co najmniej 50% klipów generatora ma kontrast powyżej 95. percentyla kontrastu klipów real na tej siatce.
„z pikami” = (a) i (b); „słabe piki” = (a) bez (b); „bez pików” = brak (a).
W ocenie wyniku obalającego A1 (tabela A8) „słabe piki” liczą się jak „bez pików”.
Split test daje te same liczby jako replikację; nie zmienia etykiet.
Zastrzeżenie: średnie fakeprinty na train (krok 2 notebooka, results/osoba2/fakeprint_peak_check.json) były
już oglądane, więc (a) nie jest ślepe. Liczby per klip i kryterium (b) nie były oglądane.

SZEROKOŚĆ PIKÓW (raport, nie wpływa na etykiety). Wąska składowa złożona wokół pików (odległość od najbliższego
k·f_lat), uśredniona po pikach i klipach train; z profilu: środek, FWHM i półszerokość przy 10% wysokości (HW10),
liczona od punktu siatki. Dwie rozdzielczości:
  - fakeprint (0,98 Hz/bin, wszystkie klipy train) → okno testu masy (DELTA_HZ = 3 Hz w notebooku);
  - FFT całego klipu bez okna, jak w notch_fft (~0,1 Hz/bin, 50 losowych klipów train) → notch (NOTCH_HZ = 1 Hz).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from x5.common.stats import bootstrap_ci, save_result  # noqa: E402
from x5.data import BAND, GENS, RESULTS, SR, load_audio, load_meta  # noqa: E402
from x5.signal.fakeprint import FP_FREQS, FP_MIN_WIN_HZ, FP_NFFT, fakeprint  # noqa: E402
from x5.signal.peaks import predicted_peaks  # noqa: E402

OUT_DIR = ROOT / "results" / "osoba1"
FP_CACHE = RESULTS / f"X_fakeprint_nfft{FP_NFFT}_win{int(FP_MIN_WIN_HZ)}_{BAND[0]}-{BAND[1]}.npy"

D_HZ = 1.5               # okno wokół punktu siatki (jak w kroku 2 notebooka)
MEDIAN_HZ = 15.0         # wąska składowa = wartość − mediana z tego okna
N_BOOT, ALPHA, SEED = 2000, 0.05, 0
REAL_Q = 0.95            # (b): próg = ten percentyl kontrastu klipów real
MIN_PREVALENCE = 0.5     # (b): minimalny odsetek klipów generatora powyżej progu
FOLD_HALF_HZ = 10.0      # profil szerokości: ±10 Hz wokół piku (najwyżej f_lat/2)
N_FFT_CLIPS = 50
NOTEBOOK = dict(DELTA_HZ=3.0, NOTCH_HZ=1.0)   # obecne ustawienia w notebooku, do porównania z szerokością


def near_mask(freqs, points, d=D_HZ):
    """Biny odległe o ≤ d Hz od któregokolwiek punktu."""
    return np.min(np.abs(np.asarray(freqs)[:, None] - np.asarray(points)[None]), axis=1) <= d


def narrow(v, df):
    """Wąska składowa: v − mediana z okna MEDIAN_HZ (wzdłuż ostatniej osi)."""
    w = int(MEDIAN_HZ / df) | 1
    return v - median_filter(v, size=(1, w) if v.ndim == 2 else w)


def grid_masks(gen, freqs=FP_FREQS):
    return near_mask(freqs, predicted_peaks(gen)), near_mask(freqs, predicted_peaks(gen, shift=0.5))


def contrast(N, masks):
    """Kontrast na klip: średnia na siatce − średnia na siatce przesuniętej. N: (klipy, biny)."""
    on, off = masks
    return N[:, on].mean(1) - N[:, off].mean(1)


class Fold:
    """Profil wartości w funkcji odległości od najbliższego punktu k·f_lat (k·f_lat w paśmie BAND)."""

    def __init__(self, f_lat, step):
        self.f_lat, self.step = f_lat, step
        self.half = min(FOLD_HALF_HZ, f_lat / 2)
        self.n = int(round(self.half / step))
        self.sum = np.zeros(2 * self.n + 1)
        self.cnt = np.zeros(2 * self.n + 1)

    def add(self, freqs, values):
        k = np.round(freqs / self.f_lat)
        off = freqs - k * self.f_lat
        keep = (np.abs(off) <= self.half) & (k * self.f_lat >= BAND[0]) & (k * self.f_lat <= BAND[1])
        idx = np.round(off[keep] / self.step).astype(int) + self.n
        ok = (idx >= 0) & (idx < len(self.sum))
        self.sum += np.bincount(idx[ok], np.asarray(values)[keep][ok], len(self.sum))
        self.cnt += np.bincount(idx[ok], minlength=len(self.sum))

    def profile(self):
        m = self.cnt > 0
        return (np.arange(-self.n, self.n + 1) * self.step)[m], self.sum[m] / self.cnt[m]


def width(centers, prof, half):
    """Środek piku, FWHM i HW10 (półszerokość przy 10% wysokości, od punktu siatki) z profilu złożonego."""
    e = prof - np.median(prof[np.abs(centers) >= 0.6 * half])
    core = np.flatnonzero(np.abs(centers) <= 2.0)
    j0 = core[np.argmax(e[core])]
    peak = float(e[j0])
    if peak <= 0:
        return dict(center_hz=None, fwhm_hz=None, hw10_hz=None, excess=peak)

    def edge(level, step):
        j = j0
        while 0 <= j + step < len(e) and e[j + step] >= level:
            j += step
        if not 0 <= j + step < len(e):
            return float(centers[j])             # profil nie opada do poziomu w oknie
        t = (e[j] - level) / (e[j] - e[j + step])
        return float(centers[j] + t * (centers[j + step] - centers[j]))

    left, right = edge(peak / 2, -1), edge(peak / 2, +1)
    l10, r10 = edge(peak / 10, -1), edge(peak / 10, +1)
    return dict(center_hz=float(centers[j0]), fwhm_hz=right - left, hw10_hz=max(-l10, r10), excess=peak)


def fft_narrow(x, sr=SR):
    """Widmo całego klipu bez okna (jak notch_fft), w dB, minus mediana z okna MEDIAN_HZ."""
    X = np.fft.rfft(np.asarray(x, np.float64))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return f, narrow(20 * np.log10(np.abs(X) + 1e-12), f[1] - f[0])


def is_copy(meta):
    """Kopie macOS „<id> 2.wav” (te same bajty co <id>.wav)."""
    base = meta.caption_id.str.replace(r" \d+$", "", regex=True)
    return (base != meta.caption_id) & base.isin(set(meta.caption_id))


def run(n_fft_clips=N_FFT_CLIPS):
    meta = load_meta()
    X = np.load(FP_CACHE, mmap_mode="r")
    assert X.shape == (len(meta), len(FP_FREQS)), "cache fakeprintów nie pasuje do load_meta()"
    df = FP_FREQS[1] - FP_FREQS[0]
    gens = list(GENS)
    masks = {g: grid_masks(g) for g in gens}
    use = (~is_copy(meta) & meta.split.isin(["train", "test"])).to_numpy()
    train = (meta.split == "train").to_numpy()
    cls = meta.cls.to_numpy()

    C = np.full((len(meta), len(gens)), np.nan)                     # kontrast klipu na siatce każdego generatora
    fp_sum = {g: np.zeros(len(FP_FREQS)) for g in gens}             # suma wąskiej składowej (train), do szerokości
    rows = np.flatnonzero(use)
    for s in range(0, len(rows), 2000):
        r = rows[s:s + 2000]
        N = narrow(np.asarray(X[r], np.float64), df)
        for j, g in enumerate(gens):
            C[r, j] = contrast(N, masks[g])
            fp_sum[g] += N[train[r] & (cls[r] == g)].sum(0)

    labels = {}
    for j, g in enumerate(gens):
        out = dict(f_lat_hz=GENS[g]["f_lat"])
        for split in ["train", "test"]:
            sg = use & (meta.split == split).to_numpy() & (cls == g)
            sr_ = use & (meta.split == split).to_numpy() & (cls == "real")
            cg, cr = C[sg, j], C[sr_, j]
            q = float(np.quantile(cr, REAL_Q))
            out[split] = dict(
                n=int(sg.sum()), n_real=int(sr_.sum()),
                delta=bootstrap_ci(cg, meta.caption_id[sg].to_numpy(), n=N_BOOT, alpha=ALPHA, seed=SEED),
                delta_real=bootstrap_ci(cr, meta.caption_id[sr_].to_numpy(), n=N_BOOT, alpha=ALPHA, seed=SEED),
                real_q95=q, prevalence=float((cg > q).mean()))
        for split in ["train", "test"]:
            o = out[split]
            a, b = o["delta"][1] > o["delta_real"][2], o["prevalence"] >= MIN_PREVALENCE
            out["label" if split == "train" else "label_test"] = "z pikami" if a and b else "słabe piki" if a else "bez pików"
        labels[g] = out
        print(f"{g}: {out['label']} (test: {out['label_test']}); Δ = {out['train']['delta'][0]:.4f}, "
              f"real = {out['train']['delta_real'][0]:.4f}, częstość = {out['train']['prevalence']:.2f}")

    widths, rng = {}, np.random.default_rng(SEED)
    for g in gens:
        fl = GENS[g]["f_lat"]
        fold_fp = Fold(fl, step=0.25)
        fold_fp.add(FP_FREQS, fp_sum[g] / (train & use & (cls == g)).sum())
        fold_fft = Fold(fl, step=0.1)
        pick = rng.choice(np.flatnonzero(train & use & (cls == g)), n_fft_clips, replace=False)
        for i in pick:
            x, _ = load_audio(meta.path[i])
            fold_fft.add(*fft_narrow(x))
        widths[g] = dict(fakeprint=width(*fold_fp.profile(), fold_fp.half),
                         fft=width(*fold_fft.profile(), fold_fft.half))
        w = widths[g]
        print(f"{g}: szerokość fakeprint {w['fakeprint']}, FFT {w['fft']}")

    result = dict(criterion=__doc__.split("KRYTERIUM, ")[1].split("SZEROKOŚĆ PIKÓW")[0].strip(),
                  labels=labels, width=widths, notebook_settings=NOTEBOOK,
                  bin_hz=dict(fakeprint=float(df), fft=float(1 / 10.0)))
    inputs = dict(fakeprint_cache=FP_CACHE.name, K5="x5.signal.fakeprint", K2="contracts/peaks/*.json",
                  split="K1 (load_meta)", n_fft_clips=n_fft_clips)
    path = save_result("peaks_check", result, inputs=inputs, out_dir=OUT_DIR, seed=SEED)
    print(f"Zapisano {path}")


def selftest(n=20):
    """Na sygnałach syntetycznych, tą samą drogą co kryterium: n klipów „generatora” (szum + grzebień tonów co 100 Hz)
    i n klipów „real” (sam szum). Kryterium (a) i (b) musi dać „z pikami” na siatce 100 Hz, a na siatce 21,5 Hz
    (grzebień do niej nie pasuje) nie; profil szerokości ma środek w 0 i szerokość rzędu binu."""
    r = np.random.default_rng(0)
    t = np.arange(10 * SR) / SR
    combs = [sum(0.002 * np.sin(2 * np.pi * f * t + r.uniform(0, 2 * np.pi)) for f in np.arange(100, 8000, 100))
             for _ in range(n)]
    noises = [0.1 * r.standard_normal(len(t)) for _ in range(2 * n)]
    df = FP_FREQS[1] - FP_FREQS[0]
    gen = narrow(np.stack([fakeprint(z + c) for z, c in zip(noises[:n], combs)]).astype(np.float64), df)
    real = narrow(np.stack([fakeprint(z) for z in noises[n:]]).astype(np.float64), df)

    verdict = {}
    for name, g in [("100 Hz", "TTM02_MusicLDM"), ("21,5 Hz", "TTM04_StableAudio")]:
        cg, cr = contrast(gen, grid_masks(g)), contrast(real, grid_masks(g))
        d, dr = bootstrap_ci(cg, n=N_BOOT, seed=SEED), bootstrap_ci(cr, n=N_BOOT, seed=SEED)
        prev = float((cg > np.quantile(cr, REAL_Q)).mean())
        verdict[name] = d[1] > dr[2] and prev >= MIN_PREVALENCE
        print(f"siatka {name}: grzebień {d[0]:.4f} [{d[1]:.4f}, {d[2]:.4f}], szum {dr[0]:.4f} [{dr[1]:.4f}, {dr[2]:.4f}], "
              f"częstość {prev:.2f} → {'z pikami' if verdict[name] else 'nie'}")

    fold_fp = Fold(100.0, 0.25)
    fold_fp.add(FP_FREQS, gen.mean(0))
    fold_fft = Fold(100.0, 0.1)
    fold_fft.add(*fft_narrow(noises[0] + combs[0]))
    w_fp, w_fft = width(*fold_fp.profile(), fold_fp.half), width(*fold_fft.profile(), fold_fft.half)
    print(f"szerokość grzebienia: fakeprint {w_fp}, FFT {w_fft}")

    assert verdict == {"100 Hz": True, "21,5 Hz": False}, verdict
    assert abs(w_fp["center_hz"]) <= 0.5 and w_fp["fwhm_hz"] < 3, w_fp
    assert abs(w_fft["center_hz"]) <= 0.1 and w_fft["fwhm_hz"] < 0.5, w_fft
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="tylko sygnały syntetyczne")
    ap.add_argument("--n-fft-clips", type=int, default=N_FFT_CLIPS)
    args = ap.parse_args()
    selftest() if args.selftest else run(args.n_fft_clips)
