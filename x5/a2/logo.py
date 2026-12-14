"""A2: leave-one-generator-out (LOGO) on a multiclass detector, and whether its confusions follow the fakeprints.

    python -m x5.a2 logo --detector D1 --tag yt --device mps      # D1 on the YouTube-codec fakes (5 trainings)
    python -m x5.a2 logo --detector D0                            # the same for the logistic criterion (seconds)

For each generator g, x5.train_detector --multiclass --holdout g trains a detector on real + the other 4 generators
(train split). Its test clips of g are assigned to one of those 5 classes. Then (x5.a2.similarity, as in notebook
step 7): Spearman between the share of g's clips sent to h and the cosine of the mean fakeprints of g and h (raw and
narrow component), and the exact permutation test over the 120 labellings of the generators.
Refuting result fixed in the plan: confusions do not follow fakeprint similarity, or the held-out generator mostly
goes to real. A training whose result json exists is not repeated (--retrain repeats it).
Saves results/experiments/logo_<detector>[_<tag>].json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .. import train_detector
from ..data import GENS, RESULTS
from .similarity import pairs_table, permutation_test, similarity_matrices, to_real

ARCH = {"D0": "D0_logistic", "D1": "D1_cnn", "D3": "D3_resnet18"}


def main(argv=None):
    from ..a1.common import AUDIO_CACHE, AUDIO_CACHE_YT, FP_CACHE, FP_CACHE_YT, Clips, ffmpeg_version, rel, save
    from ..signal.fakeprint import FP_FREQS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=list(ARCH), default="D1")
    ap.add_argument("--tag", default=None, help="yt: fake'i po kodeku YouTube (cache *_yt.npy)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default=RESULTS)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--cache-record", default=None, help="codec_cache.json opisujący użyty cache *_yt (sha256)")
    a = ap.parse_args(argv)

    gens, out = list(GENS), Path(a.out)
    yt = a.tag == "yt"
    conf, held = {}, []
    for g in gens:
        name = f"train_{a.detector}_multi_without_{g}" + (f"_{a.tag}" if a.tag else "")
        path = out / f"{name}.json"
        if a.retrain or not path.exists():
            args = ["--detector", a.detector, "--multiclass", "--holdout", g, "--device", a.device, "--out", str(out),
                    "--fp-cache", str(FP_CACHE_YT if yt else FP_CACHE),
                    "--audio-cache", str(AUDIO_CACHE_YT if yt else AUDIO_CACHE)]
            args += ["--tag", a.tag] if a.tag else []
            args += ["--epochs", str(a.epochs)] if a.epochs else []
            train_detector.main(args)
        res = json.loads(path.read_text())
        conf[g] = res["result"]["confusion"][g]
        auc = next(r for r in res["result"]["test"] if r["gen"] == g)
        held.append(dict(gen=g, auc_real_vs_held_out=[auc["auc"], auc["auc_lo"], auc["auc_hi"]],
                         val_balanced_accuracy=res["result"]["val_balanced_accuracy"],
                         run=rel(path), commit=res["run_manifest"]["commit"]))

    clips = Clips()
    X = np.load(FP_CACHE, mmap_mode="r")                    # generator fingerprint: clean train fakeprints, as in step 7
    sim, sim_n = similarity_matrices(X, clips.cls, clips.train, ["real", *gens], FP_FREQS)
    pairs = pairs_table(conf, gens, sim, sim_n)
    perm = permutation_test(pairs, gens, sim, sim_n)
    real = to_real(conf, gens)
    for g in gens:
        print(f"{g:18s} → " + ", ".join(f"{h.split('_')[-1]} {v:.2f}" for h, v in conf[g].items()))
    for p in perm:
        print(f"{p['similarity']:17s} ρ = {p['rho']:.2f} (p = {p['p_perm_rho']:.3f}), top-1 {p['top1']} "
              f"(p = {p['p_perm_top1']:.3f})")
    det = ARCH[a.detector] + (f"_{a.tag}" if a.tag else "")
    save(f"logo_{det}", dict(confusion=conf, to_real=real, held_out=held, pairs=pairs.to_dict("records"),
                             permutation=perm, similarity=dict(raw=sim.round(4).to_dict(), narrow=sim_n.round(4).to_dict())),
         device=a.device, detector=det, similarity_from=rel(FP_CACHE), ffmpeg=ffmpeg_version() if yt else None,
         audio_cache=rel(AUDIO_CACHE_YT if yt else AUDIO_CACHE),
         audio_cache_sha256=(json.loads(Path(a.cache_record).read_text())["result"]["files"].get(rel(AUDIO_CACHE_YT))
                             if yt and a.cache_record else None),
         refuting="confusions do not follow fakeprint similarity, or the held-out generator mostly goes to real")
