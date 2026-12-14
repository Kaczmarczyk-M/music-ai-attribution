"""Efekt notcha na pikach względem kontroli na klipach real (różnica różnic) i tabela A1.

    python -m x5.a1 notch-did     # → results/experiments/notch_did.json (z interventions_raw_n50_v3.csv)
    python -m x5.a1 table         # → results/experiments/a1_table.json (notch_did.json + mass_test_common.json)

Notch zmienia wynik także na klipach bez pików: obniża widmo wszędzie tam, gdzie bin wystaje ponad lokalne tło, a D0
ma dodatnie wagi na siatce pików. Dlatego efekt na fake'ach jest podawany względem klipów real z notchem na tej samej
siatce. Dla generatora g, detektora d i każdego klipu: Δ = Δlogit(notch na pikach) − Δlogit(notch przesunięty).
    did = średnia Δ na fake'ach g − średnia Δ na klipach real (siatka g); przedział: bootstrap dwóch prób po opisach.
Piki mają znaczenie, gdy dolna granica did > 0, a „ponad różnicę między klipami”, gdy did > clip_scale (mediana
|logit a − logit b| dla par różnych klipów g), czyli warunek obalający z planu nie zachodzi.
"""
import argparse
import json

import pandas as pd

from ..common.stats import bootstrap_ci, diff_of_means_ci, vs_control
from ..data import GENS
from ..evaluation import clip_scale
from .common import OUT, rel, save
from .interventions import NOTCHES, RAW

SPEED = ("speed_0.9", "speed_1.1")
MIN_METHODS_ON_PEAKS = 2   # mapa „pokazuje piki”, gdy co najmniej tyle metod jest on_peaks (D0: jedyna metoda)


def notch_rows(iv):
    rows = []
    for (d, inp), s in iv.groupby(["detector", "input"]):
        for g in GENS:
            f = s[(s.gen == g) & (s.grid == g) & s.interv.isin(NOTCHES)].pivot(index="caption_id", columns="interv",
                                                                                values="dlogit")
            r = s[(s.gen == "real") & (s.grid == g) & s.interv.isin(NOTCHES)].pivot(index="caption_id",
                                                                                    columns="interv", values="dlogit")
            if f.empty or r.empty:
                continue
            df, dr = f.notch_peaks - f.notch_shifted, r.notch_peaks - r.notch_shifted
            l0 = s[(s.gen == g) & (s.interv == "notch_peaks")].logit0
            fl = s[(s.gen == g) & (s.grid == g)].pivot(index="caption_id", columns="interv", values="flip")
            row = dict(detector=d, input=inp, gen=g, n_fake=len(f), n_real=len(r),
                       dlogit_notch=bootstrap_ci(f.notch_peaks, f.index),
                       dlogit_shifted=bootstrap_ci(f.notch_shifted, f.index),
                       diff_vs_shifted=vs_control(f.notch_peaks, f.notch_shifted, f.index),
                       real_dlogit_notch=bootstrap_ci(r.notch_peaks, r.index),
                       real_diff_vs_shifted=vs_control(r.notch_peaks, r.notch_shifted, r.index),
                       did=diff_of_means_ci(df, f.index, dr, r.index),
                       did_notch_only=diff_of_means_ci(f.notch_peaks, f.index, r.notch_peaks, r.index),
                       clip_scale=clip_scale(l0), flip_notch=float(fl.notch_peaks.mean()),
                       flip_shifted=float(fl.notch_shifted.mean()))
            row["peaks_matter"] = bool(row["did"][1] > 0)
            row["beyond_clip_scale"] = bool(row["did"][0] > row["clip_scale"])
            rows.append(row)
    return rows


def other_rows(iv):
    """Średni Δlogit każdej interwencji (fake na swojej siatce, real raz) z przedziałem, i skala między klipami."""
    rows = []
    for (d, inp, c, k), s in iv[(iv.grid == iv.gen) | (iv.gen == "real")].groupby(["detector", "input", "gen", "interv"]):
        if c == "real" and k in NOTCHES:
            continue
        s = s.drop_duplicates("caption_id")
        rows.append(dict(detector=d, input=inp, gen=c, interv=k, n=len(s), dlogit=bootstrap_ci(s.dlogit, s.caption_id),
                         flip=float(s.flip.mean()), clip_scale=clip_scale(s.logit0)))
    return rows


def notch_main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    iv = pd.read_csv(RAW)
    rows = notch_rows(iv)
    for r in rows:
        print(f"{r['detector']:15s} {r['gen']:18s} notch {r['dlogit_notch'][0]:7.2f}  real {r['real_dlogit_notch'][0]:7.2f}"
              f"  did {r['did'][0]:7.2f} [{r['did'][1]:.2f}, {r['did'][2]:.2f}]  scale {r['clip_scale']:.2f}")
    save("notch_did", dict(notch=rows, all=other_rows(iv)), raw=rel(RAW))


def outcome(map_on_peaks, notch_works, speed_works):
    """Wiersz tabeli z podsumowania A1 (notebook, krok 10)."""
    if notch_works:
        return "uses the peaks, and the map shows it" if map_on_peaks else "uses the peaks, the map hides it"
    if map_on_peaks:
        return "the map shows a correlate, not the cause"
    return "uses another frequency-dependent feature" if speed_works else "no sign of the peaks"


def table_main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    nd = json.loads((OUT / "notch_did.json").read_text())["result"]
    mass = pd.DataFrame(json.loads((OUT / "mass_test_common.json").read_text())["result"])
    other = pd.DataFrame(nd["all"])
    rows = []
    for n in nd["notch"]:
        d, g = n["detector"], n["gen"]
        m = mass[(mass.detector == d) & (mass.gen == g) & (mass.grid == "common")]
        resolv = bool(m.resolvable.all()) if len(m) else None
        k_on, k_all = int(m.on_peaks.sum()), len(m)
        need = 1 if d == "D0_logistic" else MIN_METHODS_ON_PEAKS
        sp = other[(other.detector == d) & (other.gen == g) & other.interv.isin(SPEED)]
        speed_works = any(r.dlogit[1] > 0 and r.dlogit[0] > r.clip_scale for r in sp.itertuples())
        notch_works = n["peaks_matter"] and n["beyond_clip_scale"]
        map_on = (k_on >= need) if resolv else None
        rows.append(dict(detector=d, gen=g, resolvable=resolv, methods_on_peaks=f"{k_on}/{k_all}",
                         map_on_peaks=map_on, did=n["did"], clip_scale=n["clip_scale"], notch_works=notch_works,
                         speed_works=speed_works,
                         outcome=outcome(bool(map_on), notch_works, speed_works) if resolv
                         else outcome(False, notch_works, speed_works) + " (mass test not resolvable)"))
    for r in rows:
        print(f"{r['detector']:15s} {r['gen']:18s} {r['methods_on_peaks']:5s} notch={r['notch_works']!s:5s} → {r['outcome']}")
    save("a1_table", rows, notch_did="results/experiments/notch_did.json",
         mass="results/experiments/mass_test_common.json", min_methods_on_peaks=MIN_METHODS_ON_PEAKS)


main = notch_main
