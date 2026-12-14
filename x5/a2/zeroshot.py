"""A2: zero-shot detector and clustering on fakeprints, after [ZeroShot26] (Afchar & Hennequin 2026, Sec. 3.3–3.4).

    python -m x5.a2 zeroshot

No labels are used to fit. NMF factorises the fakeprints of the train split (real and generated clips together,
unlabelled): X ≈ HW, X in [0,1]^(n×d), f = 20 atoms, elastic-net penalty on H and W. Detection score of a clip:
r = ||HW − H(W∗G)||₂, where G is a Gaussian along frequency: the part of the reconstruction that sits in narrow peaks.
Real music should reconstruct from smooth atoms (r low), generated music from peaky atoms (r high). The threshold is a
quantile of r on real clips only (validation split): 95 % (our frozen threshold, 5 % FPR), and the paper's 90 % and 99 %.
Clustering: each clip goes to its strongest atom (NMF as clustering, Sec. 3.4) and, separately, HDBSCAN on the
normalised activations with min_cluster_size = n / (5f) (Sec. 4.2); purity = share of the majority class per cluster.

Not given in the paper, chosen here: λ (alpha 1e-4, l1_ratio 0.5 in scikit-learn's NMF), Gaussian sigma 3 bins with
the paper's radius of 10 bins, nndsvda initialisation. Differences from the paper: 16 kHz audio, so the band is our
1–7 kHz fakeprint (x5.signal.fakeprint), not 3–15 kHz; at most 1000 train clips per class in the fit. No UMAP: it is only
used for the figure in the paper.
Saves results/experiments/zeroshot_nmf.json and the model in results/osoba2/zeroshot_nmf.joblib (outside git).
"""
import argparse
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

N_COMPONENTS = 20
ALPHA, L1_RATIO = 1e-4, 0.5
SIGMA_BINS, RADIUS_BINS = 3.0, 10
FIT_PER_CLASS = 1000
FPRS = (0.10, 0.05, 0.01)


class ZeroShotNMF:
    """NMF on fakeprints; score = norm of the high-pass part of the reconstruction (no labels anywhere)."""

    def __init__(self, n_components=N_COMPONENTS, alpha=ALPHA, l1_ratio=L1_RATIO, sigma=SIGMA_BINS,
                 radius=RADIUS_BINS, seed=0, max_iter=1000):
        from sklearn.decomposition import NMF
        self.nmf = NMF(n_components, init="nndsvda", alpha_W=alpha, alpha_H="same", l1_ratio=l1_ratio,
                       max_iter=max_iter, random_state=seed)
        self.sigma, self.radius = sigma, radius

    def fit(self, X):
        self.nmf.fit(np.clip(np.asarray(X, np.float32), 0, None))
        W = self.nmf.components_
        self.W_hp = W - gaussian_filter1d(W, self.sigma, axis=1, truncate=self.radius / self.sigma, mode="nearest")
        return self

    def activations(self, X):
        return self.nmf.transform(np.clip(np.asarray(X, np.float32), 0, None))

    def score(self, X=None, H=None):
        """r = ||H (W − W∗G)||₂ per clip (higher: more of the clip sits in narrow peaks)."""
        H = self.activations(X) if H is None else H
        return np.linalg.norm(H @ self.W_hp, axis=1)

    def atom_peakiness(self):
        """Share of each atom's energy in its narrow part (to name 'peaky' and 'smooth' atoms)."""
        W = self.nmf.components_
        return (self.W_hp ** 2).sum(1) / ((W ** 2).sum(1) + 1e-12)


def purity(labels, clusters):
    """Clusters (−1 = noise, left out) → list of dict(size, majority, purity) and the size-weighted mean purity."""
    import pandas as pd
    d = pd.DataFrame(dict(y=labels, c=clusters))
    d = d[d.c >= 0]
    rows = []
    for c, g in d.groupby("c"):
        vc = g.y.value_counts()
        rows.append(dict(cluster=int(c), size=int(len(g)), majority=str(vc.index[0]), purity=float(vc.iloc[0] / len(g)),
                         composition={str(k): int(v) for k, v in vc.items()}))
    rows.sort(key=lambda r: -r["size"])
    mean = float(sum(r["size"] * r["purity"] for r in rows) / max(1, sum(r["size"] for r in rows)))
    return rows, mean


def main(argv=None):
    import joblib
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    from ..a1.common import CACHE, FP_CACHE, SEED, Clips, rel, save
    from ..data import GENS
    from ..evaluation import evaluate

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-per-class", type=int, default=FIT_PER_CLASS)
    a = ap.parse_args(argv)

    clips = Clips()
    X = np.load(FP_CACHE, mmap_mode="r")
    r = np.random.default_rng(SEED)
    fit_idx = np.sort(np.concatenate([r.choice(np.flatnonzero(clips.train & (clips.cls == c)),
                                               min(a.fit_per_class, int((clips.train & (clips.cls == c)).sum())),
                                               replace=False) for c in np.unique(clips.cls)]))
    t0 = time.time()
    model = ZeroShotNMF(seed=SEED).fit(X[fit_idx])
    print(f"NMF: {len(fit_idx)} fakeprintów, {model.nmf.n_iter_} iteracji, {time.time() - t0:.0f} s")
    joblib.dump(model, CACHE / "zeroshot_nmf.joblib")

    ev = np.flatnonzero(clips.val | clips.test)
    H = np.zeros((len(clips), N_COMPONENTS), np.float32)
    H[ev] = model.activations(X[ev])
    score = np.full(len(clips), np.nan)
    score[ev] = model.score(H=H[ev])
    real_val = score[clips.val & (clips.cls == "real")]
    thr = {f"fpr_{f:.2f}": float(np.quantile(real_val, 1 - f)) for f in FPRS}

    gens = list(GENS)
    det_rows = {k: evaluate("NMF_zeroshot", score, clips.y, clips.cls, clips.cap, t, clips.test, gens)
                for k, t in thr.items()}
    for row in det_rows["fpr_0.05"]:
        print(f"  {row['gen']:18s} AUC {row['AUC'][0]:.3f} TPR {row['TPR'][0]:.2f} FPR {row['FPR'][0]:.2f}")

    te = np.flatnonzero(clips.test)
    lab = clips.cls[te]
    argmax = H[te].argmax(1)
    Hn = H[te] / (np.linalg.norm(H[te], axis=1, keepdims=True) + 1e-12)
    mcs = max(2, len(te) // (5 * N_COMPONENTS))
    hdb = HDBSCAN(min_cluster_size=mcs, copy=True).fit_predict(Hn)
    clusters = {}
    for name, c in [("argmax_atom", argmax), ("hdbscan", hdb)]:
        rows, mean = purity(lab, c)
        keep = c >= 0
        clusters[name] = dict(mean_purity=mean, n_clusters=len(rows), noise_share=float(1 - keep.mean()),
                              ari=float(adjusted_rand_score(lab[keep], c[keep])),
                              nmi=float(normalized_mutual_info_score(lab[keep], c[keep])), clusters=rows)
        print(f"{name}: {len(rows)} klastrów, czystość {mean:.2f}, ARI {clusters[name]['ari']:.2f}, "
              f"szum {clusters[name]['noise_share']:.2f}")

    peaky = model.atom_peakiness()
    atom_use = {str(c): np.bincount(argmax[lab == c], minlength=N_COMPONENTS).tolist() for c in np.unique(lab)}
    save("zeroshot_nmf", dict(thresholds=thr, detection=det_rows, clustering=clusters,
                              atoms=dict(peakiness=peaky.round(4).tolist(), test_clips_per_atom_by_class=atom_use),
                              fit=dict(n=len(fit_idx), n_iter=int(model.nmf.n_iter_),
                                       reconstruction_err=float(model.nmf.reconstruction_err_))),
         fp_cache=rel(FP_CACHE), n_components=N_COMPONENTS, alpha=ALPHA, l1_ratio=L1_RATIO, sigma_bins=SIGMA_BINS,
         radius_bins=RADIUS_BINS, fit_per_class=a.fit_per_class, hdbscan_min_cluster_size=mcs,
         model=rel(CACHE / "zeroshot_nmf.joblib"))
