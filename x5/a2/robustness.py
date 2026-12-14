"""A2: learned, logistic and zero-shot detectors under manipulation (codecs, gain, edited real recordings).

    python -m x5.a2 robustness [--n 100] [--device mps]

Detectors: D1_cnn_yt and D3_resnet18_yt (learned, trained on YouTube-codec fakes), D0_logistic (logistic criterion on
the fakeprint) and NMF_zeroshot (x5.a2.zeroshot, no labels). Same n test clips per class for all of them. As in A1,
the *_yt detectors get the fakes after the YouTube codec (the data they were trained on), D0 and NMF the clean fakes;
real clips are the same for everyone. Conditions on every clip: clean, mp3/AAC/Opus 64 kbps, gain −12 dB, gain +12 dB
with clipping. Edits on real clips only (hard negatives [Morosanu26]): slowed + reverb, pitch +2 semitones, remix
(another real test clip mixed in at −6 dB, bass +6 dB). Metrics: AUC real vs generator under the same condition,
TPR on fakes and FPR on real at the threshold frozen on clean validation data (5 % FPR), bootstrap by caption.
For an edit: FPR of the edited real clips and AUC of edited real vs clean fakes.
Saves results/experiments/robustness_raw_n<n>.csv and robustness.json.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ..codec import native_sr_by_caption, youtube_like
from ..data import GENS, SR, load_audio, to_sr
from ..signal.interventions import CODEC_KBPS, apply

CONDITIONS = {
    "clean": lambda x, sr, o: (x, sr),
    "mp3_64k": lambda x, sr, o: apply("transcode", x, sr, codec="mp3", kbps=CODEC_KBPS),
    "aac_64k": lambda x, sr, o: apply("transcode", x, sr, codec="aac", kbps=CODEC_KBPS),
    "opus_64k": lambda x, sr, o: apply("transcode", x, sr, codec="opus", kbps=CODEC_KBPS),
    "gain_-12dB": lambda x, sr, o: apply("gain", x, sr, db=-12.0),
    "gain_+12dB_clip": lambda x, sr, o: apply("gain", x, sr, db=12.0, clip=True),
}
EDITS = {
    "slowed_reverb": lambda x, sr, o: apply("slowed_reverb", x, sr),
    "pitch_+2": lambda x, sr, o: apply("pitch", x, sr, semitones=2),
    "remix": lambda x, sr, o: apply("remix", x, sr, other=o),
}
DETECTORS = {"D0_logistic": "clean", "NMF_zeroshot": "clean", "D1_cnn_yt": "yt", "D3_resnet18_yt": "yt"}
KIND = {"D0_logistic": "logistic", "NMF_zeroshot": "zero-shot", "D1_cnn_yt": "learned", "D3_resnet18_yt": "learned"}


def thresholds():
    """Frozen thresholds in score units: logit for D0 and the learned detectors, r for NMF."""
    from ..a1.common import OUT
    from ..a1.interventions import thresholds as p_thr
    from ..evaluation import logit
    thr = {k: float(logit(v)) for k, v in p_thr().items()}
    thr["NMF_zeroshot"] = json.loads((OUT / "zeroshot_nmf.json").read_text())["result"]["thresholds"]["fpr_0.05"]
    return thr


def summarise(raw, thr, groups_col="caption_id"):
    """AUC/TPR/FPR per detector × condition × generator, and FPR/AUC for the edits; bootstrap by caption."""
    from sklearn.metrics import roc_auc_score

    from ..common.stats import bootstrap_ci

    def boot(stat, d):
        v = bootstrap_ci(np.arange(len(d), dtype=float), d[groups_col].to_numpy(), stat=lambda i: stat(d.iloc[i.astype(int)]),
                         n=500)
        return [float(v[0]), float(v[1]), float(v[2])]

    def auc(d):
        return roc_auc_score(d.gen != "real", d.score)

    rows = []
    for det, dd in raw.groupby("detector"):
        t = thr[det]

        def rate(d, t=t):
            return float((d.score >= t).mean())
        real_clean = dd[(dd.gen == "real") & (dd.cond == "clean")]
        for cond, dc in dd.groupby("cond"):
            real = dc[dc.gen == "real"]
            fake_pool = dc[dc.gen != "real"] if cond in CONDITIONS else dd[(dd.gen != "real") & (dd.cond == "clean")]
            row = dict(detector=det, kind=KIND.get(det, det), cond=cond, edit=cond in EDITS,
                       FPR=boot(rate, real),
                       AUC_all=boot(auc, pd.concat([real, fake_pool])))
            if cond in CONDITIONS:
                row["TPR_all"] = boot(rate, fake_pool)
                row["per_gen"] = {g: dict(AUC=boot(auc, pd.concat([real, fake_pool[fake_pool.gen == g]])),
                                          TPR=boot(rate, fake_pool[fake_pool.gen == g]))
                                  for g in GENS}
            row["dFPR_vs_clean"] = row["FPR"][0] - rate(real_clean)
            if cond != "clean" and cond in CONDITIONS:      # the same clip before and after (score units of the detector)
                both = dc.merge(dd[dd.cond == "clean"], on=["gen", "caption_id"], suffixes=("", "_clean"))
                shift = (both.score - both.score_clean).abs()
                row["shift_vs_clean"] = dict(median=float(shift.median()), max=float(shift.max()),
                                             share_above_1=float((shift > 1).mean()))
            rows.append(row)
    return rows


def main(argv=None):
    import joblib

    from ..a1.common import CACHE, OUT, SEED, Clips, ffmpeg_version, rel, save
    from ..a1.interventions import raw_logits
    from ..detectors import load
    from ..signal.fakeprint import fakeprint

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--from-raw", action="store_true", help="tylko podsumowanie z istniejącego robustness_raw_n<n>.csv")
    a = ap.parse_args(argv)
    raw_path = OUT / f"robustness_raw_n{a.n}.csv"
    if a.from_raw:
        res = summarise(pd.read_csv(raw_path), thresholds())
        m = json.loads((OUT / "robustness.json").read_text())["run_manifest"]
        save("robustness", res, device=m["device"], **{**m["inputs"], "summary_from_raw": True})
        return

    clips = Clips(with_real_sr=True)
    sr_of = native_sr_by_caption(clips.meta)
    dets = {d: load(d, device=a.device) for d in DETECTORS if d != "NMF_zeroshot"}
    nmf = joblib.load(CACHE / "zeroshot_nmf.joblib")
    thr = thresholds()
    sample = clips.sample(clips.test, a.n, seed=SEED)
    real_idx = sample["real"]
    other_of = dict(zip(real_idx, np.roll(real_idx, 1)))      # remix partner: another real test clip

    rows, t0 = [], time.time()
    pool = ThreadPoolExecutor(8)
    for c, idx in sample.items():
        for i in idx:
            x, _ = load_audio(clips.meta.path[i])
            other = load_audio(clips.meta.path[other_of[i]])[0] if c == "real" else None
            conds = {**CONDITIONS, **(EDITS if c == "real" else {})}
            inputs = {"clean": x, "yt": x if c == "real" else youtube_like(x, sr_of[clips.cap[i]])}
            for inp in ("clean", "yt"):
                outs = list(pool.map(lambda k, xi=inputs[inp], cs=conds, o=other: cs[k](xi, SR, o), conds))
                use = [d for d, v in DETECTORS.items() if v == inp]
                if "D0_logistic" in use or "NMF_zeroshot" in use:
                    fps = np.stack([fakeprint(to_sr(y, sr_y)) for y, sr_y in outs])
                for d in use:
                    if d == "D0_logistic":
                        s = dets[d].clf.decision_function(fps)
                    elif d == "NMF_zeroshot":
                        s = nmf.score(fps)
                    else:
                        s = raw_logits(dets[d], outs)
                    rows += [dict(gen=c, caption_id=clips.cap[i], cond=k, detector=d, input=inp, score=float(v))
                             for k, v in zip(conds, np.ravel(s))]
        print(f"{c}: {len(idx)} klipów, {(time.time() - t0) / 60:.1f} min")
    raw = pd.DataFrame(rows)
    raw.to_csv(raw_path, index=False)
    res = summarise(raw, thr)
    for r in res:
        extra = f", TPR {r['TPR_all'][0]:.2f}" if "TPR_all" in r else ""
        print(f"{r['detector']:15s} {r['cond']:16s} AUC {r['AUC_all'][0]:.3f}{extra}, FPR {r['FPR'][0]:.2f}")
    save("robustness", res, device=a.device, raw=rel(raw_path), n_per_class=a.n, thresholds=thr, seed=SEED,
         detectors=DETECTORS, conditions=list(CONDITIONS), edits=list(EDITS), ffmpeg=ffmpeg_version(),
         minutes=round((time.time() - t0) / 60, 1))
