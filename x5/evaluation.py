"""Ocena detektorów (protokół z Oh26 i Park26): próg zamrożony na walidacji, AUC, TPR i FPR per generator,
przedziały bootstrap po opisie MusicCaps. Ten sam kod co w notebooks/experiments.ipynb (krok 3 i 6).

    from x5.evaluation import frozen_threshold, evaluate, clip_scale, logit
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from .common.stats import bootstrap_ci

N_BOOT = 1000


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def frozen_threshold(p_val, y_val, fpr=0.05):
    """Próg, przy którym udział `fpr` walidacyjnych klipów real jest oznaczony jako wygenerowany."""
    p_val, y_val = np.asarray(p_val), np.asarray(y_val)
    return float(np.quantile(p_val[y_val == 0], 1 - fpr))


def boot(stat, idx, groups, n=N_BOOT):
    """Bootstrap po opisach statystyki liczonej na indeksach wierszy (stat dostaje tablicę indeksów)."""
    idx = np.asarray(idx)
    return bootstrap_ci(idx.astype(float), np.asarray(groups)[idx], stat=lambda v: stat(v.astype(int)), n=n)


def evaluate(name, p, y, cls, groups, thr, mask, gens, n=N_BOOT):
    """Wiersz na generator g: real vs g na wierszach z `mask`, AUC, TPR i FPR przy progu `thr`, każdy z (wartość, lo, hi)."""
    p, y, cls = np.asarray(p, float), np.asarray(y), np.asarray(cls)
    rows = []
    for g in gens:
        m = mask & np.isin(cls, ["real", g]) & ~np.isnan(p)
        idx, f, r = np.flatnonzero(m), np.flatnonzero(m & (y == 1)), np.flatnonzero(m & (y == 0))
        rows.append(dict(detector=name, gen=g, n_real=len(r), n_fake=len(f),
                         AUC=boot(lambda i: roc_auc_score(y[i], p[i]), idx, groups, n),
                         TPR=boot(lambda i: float((p[i] >= thr).mean()), f, groups, n),
                         FPR=boot(lambda i: float((p[i] >= thr).mean()), r, groups, n)))
    return rows


def clip_scale(v):
    """Mediana |logit a − logit b| po parach różnych klipów: o ile wynik różni się między dwoma klipami."""
    v = np.asarray(v, float)
    return float(np.median(np.abs(v[:, None] - v[None, :])[np.triu_indices(len(v), 1)]))
