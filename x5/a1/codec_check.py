"""Kontrola skrótu przez kodek (A1): detektory na fake'ach czystych i po kodeku YouTube, oraz czy piki przeżywają kodek.

    python -m x5.a1 codec-check [--device mps]

1. Kontrast pików (definicja z scripts/peaks_check.py: wąska składowa fakeprintu na siatce generatora minus na siatce
   przesuniętej) na teście, dla fake'ów czystych i po kodeku. Jeśli kodek zjada piki, detektor uczony na fake'ach po
   kodeku nie ma z czego ich użyć, a zerowy wynik testu masy nic nie mówi.
2. Każdy detektor na obu wersjach fake'ów (real są te same): AUC, TPR i FPR per generator przy progu zamrożonym na
   walidacji tej wersji, na której detektor był trenowany. Spadek D1 na fake'ach po kodeku = D1 korzysta z braku kodeka.
Zapisuje results/experiments/codec_check.json i predictions_yt.csv (val i test; trening pominięty).
"""
import argparse
import sys

import numpy as np
import pandas as pd

from ..common.stats import bootstrap_ci
from ..data import GENS, ROOT
from ..detectors import SPEC_MODELS, LogisticFakeprint, load
from ..evaluation import evaluate, frozen_threshold
from .common import AUDIO_CACHE, AUDIO_CACHE_YT, CACHE, FP_CACHE, FP_CACHE_YT, OUT, Clips, rel, save

sys.path.insert(0, str(ROOT / "scripts"))
import peaks_check  # noqa: E402  (scripts/peaks_check.py: definicja kontrastu z K2)

TRAINED_ON = {"D0_logistic": "clean", "D1_cnn": "clean", "D1_cnn_yt": "yt", "D3_resnet18_yt": "yt"}
PRED_YT = OUT / "predictions_yt.csv"


def peak_contrast(clips, X, mask):
    """Kontrast na klip dla generatora g na jego siatce; real liczone na siatce każdego g (próg 95. percentyla)."""
    out = {}
    for g in GENS:
        on_off = peaks_check.grid_masks(g)
        fake, real = np.flatnonzero(mask & (clips.cls == g)), np.flatnonzero(mask & (clips.cls == "real"))
        cf = peaks_check.contrast(peaks_check.narrow(np.asarray(X[fake], np.float64), peaks_check.FP_FREQS[1]
                                                     - peaks_check.FP_FREQS[0]), on_off)
        cr = peaks_check.contrast(peaks_check.narrow(np.asarray(X[real], np.float64), peaks_check.FP_FREQS[1]
                                                     - peaks_check.FP_FREQS[0]), on_off)
        out[g] = dict(contrast=bootstrap_ci(cf, clips.cap[fake]), contrast_real=bootstrap_ci(cr, clips.cap[real]),
                      prevalence=float((cf > np.quantile(cr, peaks_check.REAL_Q)).mean()))
    return out


def predictions(clips, device):
    """p(fake) każdego detektora na obu wersjach fake'ów, dla wierszy val i test."""
    rows = np.flatnonzero(clips.val | clips.test)
    pred = clips.meta[["cls", "caption_id", "split"]].copy()
    base = pd.read_csv(CACHE / "predictions.csv")
    assert (base.caption_id.to_numpy() == clips.cap).all(), "predictions.csv nie pasuje do tabeli klipów"
    X, Xy = np.load(FP_CACHE, mmap_mode="r"), np.load(FP_CACHE_YT, mmap_mode="r")
    A, Ay = np.load(AUDIO_CACHE, mmap_mode="r"), np.load(AUDIO_CACHE_YT, mmap_mode="r")
    D0 = LogisticFakeprint.from_file(CACHE / "D0_logistic.joblib")
    pred["D0_logistic|clean"] = base["D0_logistic"]
    pred["D0_logistic|yt"] = np.nan
    pred.loc[rows, "D0_logistic|yt"] = D0.predict_fp(np.asarray(Xy[rows]))
    assert np.allclose(D0.predict_fp(np.asarray(X[rows[:500]])), base["D0_logistic"].to_numpy()[rows[:500]], atol=1e-6)
    for name, (_, file) in SPEC_MODELS.items():
        if not (CACHE / file).exists():
            print(f"pomijam {name}: brak {rel(CACHE / file)}")
            continue
        det = load(name, device=device)
        for inp, cache in (("clean", A), ("yt", Ay)):
            col = f"{name}|{inp}"
            if name == "D1_cnn" and inp == "clean":
                pred[col] = base["D1_cnn"]
                continue
            pred[col] = np.nan
            pred.loc[rows, col] = np.concatenate([det.predict_windows(np.asarray(cache[r]))
                                                  for r in np.array_split(rows, len(rows) // 256)])
            print(f"{col}: gotowe")
    pred.to_csv(PRED_YT, index=False)
    return pred


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)

    clips = Clips()
    X, Xy = np.load(FP_CACHE, mmap_mode="r"), np.load(FP_CACHE_YT, mmap_mode="r")
    peaks = {"clean": peak_contrast(clips, X, clips.test), "yt": peak_contrast(clips, Xy, clips.test)}

    pred = predictions(clips, a.device)
    res = []
    thresholds = {}
    for det, trained in TRAINED_ON.items():
        if f"{det}|clean" not in pred:
            continue
        thr = frozen_threshold(pred[f"{det}|{trained}"].to_numpy()[clips.val], clips.y[clips.val])
        thresholds[det] = thr
        for inp in ("clean", "yt"):
            for row in evaluate(det, pred[f"{det}|{inp}"].to_numpy(), clips.y, clips.cls, clips.cap, thr, clips.test,
                                list(GENS)):
                res.append(dict(row, input=inp, trained_on=trained))
    for r in res:
        print(f"{r['detector']:15s} {r['input']:5s} {r['gen']:18s} AUC {r['AUC'][0]:.3f} TPR {r['TPR'][0]:.3f}")
    save("codec_check", dict(peak_contrast=peaks, thresholds=thresholds, detectors=res), device=a.device,
         predictions=rel(PRED_YT), caches=[rel(p) for p in (FP_CACHE, FP_CACHE_YT, AUDIO_CACHE, AUDIO_CACHE_YT)],
         contrast="scripts/peaks_check.py (narrow, grid_masks, contrast, REAL_Q)")
