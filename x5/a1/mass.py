"""Test masy (A1) na wspólnej siatce częstotliwości (x5.grid) dla wszystkich detektorów i metod atrybucji.

    python -m x5.a1 mass

D0: gradient × wejście (dla modelu liniowego = waga × fakeprint), na natywnej siatce fakeprintu (0,98 Hz) i po zsumowaniu
do wspólnej siatki (7,81 Hz). D1, D1_cnn_yt i D3_resnet18_yt: profile z `python -m x5.a1 profiles`, już na wspólnej
siatce. Kolumna `resolvable` mówi, czy wejście detektora rozdziela piki od siatki przesuniętej (x5.grid.resolvable);
gdy nie, wiersz nie wchodzi do werdyktu. Dla D1_cnn wiersze IG, Grad-CAM i okluzji muszą zgadzać się z
results/experiments/mass_test.json z notebooka; polecenie to sprawdza.
Zapisuje results/experiments/mass_test_common.json.
"""
import argparse
import json

import numpy as np

from ..data import GENS
from ..detectors import LogisticFakeprint
from ..signal.fakeprint import FP_FREQS
from ..signal.peaks import predicted_peaks
from ..grid import COMMON_BIN_HZ, COMMON_FREQS, resolvable, to_common
from ..masstest import DELTA_HZ, N_RANDOM, mass_row
from .common import CACHE, FP_CACHE, OUT, Clips, rel, save
from .profiles import attr_rows, load_profiles

SPEC_DETECTORS = ["D1_cnn", "D1_cnn_yt", "D3_resnet18_yt"]
INPUT_BIN_HZ = {"D0_logistic": float(FP_FREQS[1] - FP_FREQS[0]), **{d: COMMON_BIN_HZ for d in SPEC_DETECTORS}}


def peak_labels():
    pc = json.loads((OUT.parent / "osoba1" / "peaks_check.json").read_text())["result"]["labels"]
    en = {"z pikami": "with peaks", "słabe piki": "weak peaks", "bez pików": "without peaks"}
    return {g: en[o["label"]] for g, o in pc.items()}


def rows_for(det, method, grid, P, fr, idx, clips, labels):
    out = []
    for g in GENS:
        r = mass_row(P, fr, clips.cls[idx], clips.cap[idx], g, predicted_peaks(g), predicted_peaks(g, shift=0.5))
        out.append(dict(detector=det, method=method, grid=grid, peaks=labels[g],
                        resolvable=resolvable(GENS[g]["f_lat"], INPUT_BIN_HZ[det]), **r))
    return out


def check_notebook(rows):
    """D1_cnn i D0 na siatce fakeprintu = te same wiersze w notebooku (te same profile i siatki, ten sam kod)."""
    path = OUT / "mass_test.json"
    if not path.exists():
        return "brak results/experiments/mass_test.json"
    old = {(r["detector"], r["method"], r["gen"]): r for r in json.loads(path.read_text())["result"]}
    n = 0
    for r in rows:
        o = old.get((r["detector"], r["method"], r["gen"]))
        same_grid = r["detector"] == "D1_cnn" or (r["detector"] == "D0_logistic" and r["grid"] == "fakeprint")
        if not same_grid or o is None:
            continue
        for k in ("lift", "lift_shifted", "lift_real", "diff_vs_shifted"):
            assert np.allclose(r[k], o[k], atol=1e-9), (r["method"], r["gen"], k, r[k], o[k])
        assert r["on_peaks"] == o["on_peaks"] and r["p_random"] == o["p_random"]
        n += 1
    return f"{n} wierszy D0 (siatka fakeprintu) i D1_cnn zgodnych z mass_test.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    clips, labels = Clips(), peak_labels()
    idx, occ = attr_rows(clips)

    X = np.load(FP_CACHE, mmap_mode="r")
    D0 = LogisticFakeprint.from_file(CACHE / "D0_logistic.joblib")
    P0 = np.abs(D0.weights[None] * np.asarray(X[idx])).astype(np.float32)
    rows = rows_for("D0_logistic", "grad_x_input", "fakeprint", P0, FP_FREQS, idx, clips, labels)
    rows += rows_for("D0_logistic", "grad_x_input", "common", to_common(P0, FP_FREQS), COMMON_FREQS, idx, clips, labels)
    for det in SPEC_DETECTORS:
        for m, (P, ridx) in sorted(load_profiles(det, idx, occ).items()):
            rows += rows_for(det, m, "common", P, COMMON_FREQS, ridx, clips, labels)
    check = check_notebook(rows)
    print(check)
    for r in rows:
        print(f"{r['detector']:15s} {r['method']:12s} {r['grid']:9s} {r['gen']:18s} lift {r['lift'][0]:.3f} "
              f"[{r['lift'][1]:.3f}, {r['lift'][2]:.3f}] on_peaks={r['on_peaks']} resolvable={r['resolvable']}")
    save("mass_test_common", rows, DELTA_HZ=DELTA_HZ, N_RANDOM=N_RANDOM, common_bin_hz=COMMON_BIN_HZ,
         peaks="contracts/peaks/*.json", check_vs_notebook=check,
         profiles=[rel(CACHE / f"attr_profiles_{d}_n100_occ20.npz") for d in SPEC_DETECTORS])
