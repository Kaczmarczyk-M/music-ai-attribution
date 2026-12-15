"""Mapy atrybucji (A1) jako profile częstotliwości na wspólnej siatce, z kontrolą randomizacji wag.

    python -m x5.a1 profiles --detectors D1_cnn_yt D3_resnet18_yt [--methods IG GradCAM Occlusion DeepLIFT]

Klipy jak w notebooku: 100 losowych klipów testu na klasę (okluzja: pierwsze 20 z nich), seed 0. Detektor *_yt dostaje
fake'i po kodeku YouTube (cache *_yt), czyli dane, na których był trenowany. Profile trafiają do
results/osoba2/attr_profiles_<detektor>_n100_occ20.npz (klucze <metoda>|P, <metoda>|idx; siatka: x5.grid).
Profile D1_cnn z notebooka (IG, Grad-CAM, okluzja) są w attr_profiles_n100_occ20.npz i nie są liczone drugi raz.

Kontrola Adebayo i in. (2018): ta sama metoda na sieci z losowymi wagami, 10 klipów na klasę. Metoda przechodzi, gdy
średnia korelacja Spearmana profili przed i po randomizacji < 0,5. Wynik: results/experiments/attr_sanity_<detektor>.json.
"""
import argparse
import time

import numpy as np
from scipy import stats

from ..attribution import METHODS, profiles, randomized
from ..common.stats import bootstrap_ci
from ..data import BAND, CLASSES
from ..detectors import load
from .common import AUDIO_CACHE, AUDIO_CACHE_YT, CACHE, SEED, Clips, rel, save

ATTR_N, ATTR_N_OCC, SAN_N = 100, 20, 10


def attr_rows(clips):
    """(wiersze dla IG, Grad-CAM, DeepLIFT; wiersze dla okluzji): ten sam wybór co ATTR_IDX w notebooku."""
    idx = np.concatenate(list(clips.sample(clips.test, ATTR_N).values()))
    occ = np.concatenate([idx[clips.cls[idx] == c][:ATTR_N_OCC] for c in CLASSES])
    return idx, occ


def cache_path(det_name):
    return CACHE / f"attr_profiles_{det_name}_n{ATTR_N}_occ{ATTR_N_OCC}.npz"


def load_profiles(det_name, idx, occ):
    """{metoda: (P [N, F], wiersze meta [N])} z cache detektora (i z cache notebooka dla D1_cnn).
    idx, occ: wiersze z attr_rows; cache policzony dla innej tabeli klipów kończy się błędem."""
    out = {}
    if det_name == "D1_cnn":
        z = np.load(CACHE / f"attr_profiles_n{ATTR_N}_occ{ATTR_N_OCC}.npz")
        for m in ("IG", "GradCAM", "Occlusion"):
            out[m] = (z[f"D1_cnn|{m}|P"], z[f"D1_cnn|{m}|idx"])
    path = cache_path(det_name)
    if path.exists():
        z = np.load(path)
        for m in {k.split("|")[0] for k in z.files}:
            out[m] = (z[f"{m}|P"], z[f"{m}|idx"])
    stale = [m for m, (_, rows) in out.items() if not np.array_equal(rows, occ if m == "Occlusion" else idx)]
    if stale:
        raise ValueError(f"Profile {det_name} ({', '.join(stale)}) policzono dla innej tabeli klipów. Usuń "
                         f"{CACHE}/attr_profiles_*.npz i policz je od nowa (notebook i python -m x5.a1 profiles).")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detectors", nargs="+", default=["D1_cnn", "D1_cnn_yt", "D3_resnet18_yt"])
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)

    clips = Clips()
    idx, occ = attr_rows(clips)
    for name in a.detectors:
        det = load(name, device=a.device)
        A = np.load(AUDIO_CACHE_YT if name.endswith("_yt") else AUDIO_CACHE, mmap_mode="r")
        have = load_profiles(name, idx, occ)
        new = {}
        for m in a.methods:
            if m in have:
                print(f"{name} {m}: z cache")
                continue
            rows = occ if m == "Occlusion" else idx
            t0 = time.time()
            new[m] = (profiles(det, A[rows], m), rows)
            print(f"{name} {m}: {len(rows)} klipów, {time.time() - t0:.0f} s")
        if new:
            z = dict(np.load(cache_path(name))) if cache_path(name).exists() else {}
            z.update({f"{m}|{part}": v for m, (P, rows) in new.items() for part, v in (("P", P), ("idx", rows))})
            np.savez(cache_path(name), **z)
            have.update(new)

        net_rand = randomized(det.net, SEED)
        sanity = {}
        for m in a.methods:
            P, rows = have[m]
            sel = np.concatenate([np.flatnonzero(clips.cls[rows] == c)[:SAN_N] for c in CLASSES])
            P_rand = profiles(det, A[rows[sel]], m, net=net_rand)
            band = (det.freqs >= BAND[0]) & (det.freqs <= BAND[1])
            rho = np.nan_to_num([stats.spearmanr(x[band], y[band])[0] for x, y in zip(P[sel], P_rand)])
            sanity[m] = dict(rho=bootstrap_ci(rho, clips.cap[rows[sel]]), n=len(sel), passes=bool(np.mean(rho) < 0.5))
            print(f"{name} {m}: Spearman ρ z wagami losowymi {np.mean(rho):.3f}")
        save(f"attr_sanity_{name}", sanity, device=a.device, n_per_class=SAN_N, threshold=0.5, detector=name,
             profiles=rel(cache_path(name)))
