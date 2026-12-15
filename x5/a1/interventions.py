"""Interwencje A1 na klipach testu: czy usunięcie pików zmienia wynik detektora bardziej niż kontrole.

    X5_DATA_ROOT=<FakeMusicCaps> python -m x5.a1 interventions [--device mps]

Te same 50 klipów testu na klasę i te same interwencje co w notebooku (krok 6, x5.signal.interventions):
notch na pikach, notch przesunięty o f_lat/2, 16-bit WAV, mp3/AAC/Opus 64 kbps, prędkość ×0,9 i ×1,1. Zmiany:
  - klipy real dostają notch na siatce każdego generatora (w notebooku tylko MusicGena), więc kontrola real do różnicy
    różnic ma tę samą siatkę co fake'i (python -m x5.a1 notch-did);
  - detektory *_yt dostają fake'i po kodeku YouTube (x5.codec), czyli dane, na których były trenowane, i na nich działa
    interwencja; D0 i D1 dostają klipy czyste jak w notebooku. Klipy real są dla wszystkich te same.
Δlogit = logit przed − logit po (> 0: klip wygląda mniej na wygenerowany); flip = przejście przez zamrożony próg.
Zapisuje results/experiments/interventions_raw_n50_v3.csv.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit

from ..codec import native_sr_by_caption, youtube_like
from ..data import GENS, SR, load_audio, to_sr
from ..detectors import d1_window, load
from ..signal.fakeprint import fakeprint
from ..signal.peaks import predicted_peaks
from ..signal.interventions import CODEC_KBPS, apply
from .common import OUT, SEED, Clips, rel, require_ffmpeg, save

IV_N = 50
NOTCH_BAND = (20, 7_980)   # notch w całym widmie: D1 i D3 widzą też piki poniżej 1 kHz
NOTCHES = ("notch_peaks", "notch_shifted")
INTERV = {
    "notch_peaks": lambda x, sr, g: apply("notch", x, sr, freqs=predicted_peaks(g, band=NOTCH_BAND)),
    "notch_shifted": lambda x, sr, g: apply("notch", x, sr, freqs=predicted_peaks(g, band=NOTCH_BAND, shift=0.5)),
    "wav16": lambda x, sr, g: apply("wav16", x, sr),
    "mp3_64k": lambda x, sr, g: apply("transcode", x, sr, codec="mp3", kbps=CODEC_KBPS),
    "aac_64k": lambda x, sr, g: apply("transcode", x, sr, codec="aac", kbps=CODEC_KBPS),
    "opus_64k": lambda x, sr, g: apply("transcode", x, sr, codec="opus", kbps=CODEC_KBPS),
    "speed_0.9": lambda x, sr, g: apply("speed", x, sr, factor=0.9),
    "speed_1.1": lambda x, sr, g: apply("speed", x, sr, factor=1.1),
}
DETECTORS = {"D0_logistic": "clean", "D1_cnn": "clean", "D1_cnn_yt": "yt", "D3_resnet18_yt": "yt"}
RAW = OUT / f"interventions_raw_n{IV_N}_v3.csv"


def thresholds():
    """Progi p(fake) zamrożone na walidacji: D0 i D1 z detectors.json, detektory *_yt z codec_check.json."""
    thr = json.loads((OUT / "detectors.json").read_text())["result"]["thresholds"]
    cc = OUT / "codec_check.json"
    if cc.exists():
        thr.update({k: v for k, v in json.loads(cc.read_text())["result"]["thresholds"].items() if k.endswith("_yt")})
    return thr


def raw_logits(det, signals):
    """Logity detektora (przed sigmoidą) dla listy (audio, sr)."""
    if det.name == "D0_logistic":
        fps = np.stack([fakeprint(to_sr(x, sr)) for x, sr in signals])
        return det.clf.decision_function(fps)
    return np.ravel(det.logits(np.stack([d1_window(to_sr(x, sr)) for x, sr in signals])))


def energy(x, sr):
    return float(np.mean(to_sr(x, sr) ** 2))


def jobs_for(c):
    """(interwencja, siatka) dla klasy c: fake na swojej siatce, real na siatce każdego generatora."""
    grids = [c] if c != "real" else list(GENS)
    return [(k, g) for k in INTERV for g in (grids if k in NOTCHES else grids[:1])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--detectors", nargs="+", default=list(DETECTORS))
    ap.add_argument("--n", type=int, default=IV_N)
    a = ap.parse_args(argv)

    ffmpeg = require_ffmpeg()
    clips = Clips(with_real_sr=True)
    sr_of = native_sr_by_caption(clips.meta)
    dets = {d: load(d, device=a.device) for d in a.detectors}
    thr = thresholds()
    missing = [d for d in dets if d not in thr]
    assert not missing, f"brak progu dla {missing}: najpierw python -m x5.a1 codec-check"

    rows, t0 = [], time.time()
    pool = ThreadPoolExecutor(8)
    for c, idx in clips.sample(clips.test, a.n).items():
        for i in idx:
            x, _ = load_audio(clips.meta.path[i])
            inputs = {"clean": x, "yt": x if c == "real" else youtube_like(x, sr_of[clips.cap[i]])}
            for inp in sorted({DETECTORS[d] for d in dets}):
                use = [d for d in dets if DETECTORS[d] == inp]
                xi, jobs = inputs[inp], jobs_for(c)
                outs = list(pool.map(lambda kg, xi=xi: INTERV[kg[0]](xi, SR, kg[1]), jobs))
                e0 = energy(xi, SR)
                for d in use:
                    l0 = float(raw_logits(dets[d], [(xi, SR)])[0])
                    ls = raw_logits(dets[d], outs)
                    for (k, g), (y, sr_y), lg in zip(jobs, outs, ls):
                        p0, p = float(expit(l0)), float(expit(lg))
                        rows.append(dict(gen=c, grid=g, caption_id=clips.cap[i], interv=k, detector=d, input=inp,
                                         sr_out=sr_y, logit0=l0, logit=float(lg), dlogit=l0 - float(lg), p0=p0, p=p,
                                         dp=p0 - p, flip=(p0 >= thr[d]) != (p >= thr[d]),
                                         energy_removed=1 - energy(y, sr_y) / e0))
        print(f"{c}: {len(idx)} klipów, {(time.time() - t0) / 60:.1f} min")
    iv = pd.DataFrame(rows)
    iv.to_csv(RAW, index=False)
    save("interventions_v3_run", dict(rows=len(iv), minutes=round((time.time() - t0) / 60, 1)), device=a.device,
         raw=rel(RAW), thresholds=thr, IV_N=a.n, NOTCH_BAND=NOTCH_BAND, CODEC_KBPS=CODEC_KBPS, seed=SEED,
         ffmpeg=ffmpeg, detectors=DETECTORS)
