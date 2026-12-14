"""A2: czy pomyłki pominiętego generatora idą za podobieństwem fakeprintów (kod z notebooka, krok 7).

Dla każdego generatora g detektor wieloklasowy uczony bez g przypisuje klipy testowe g do klas treningowych. Udział
klipów g przypisanych do generatora h porównuje się (Spearman, 20 par) z kosinusem średnich fakeprintów g i h: surowych
oraz ich wąskiej składowej (fakeprint − mediana 15 Hz), w której zostają tylko piki dekodera. Kontrola: wszystkie
120 permutacji etykiet generatorów (test dokładny), dla ρ i dla trafień top-1.
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import median_filter

NARROW_HZ = 15.0


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def similarity_matrices(X, cls, mask, classes, freqs):
    """Kosinusy średnich fakeprintów klas (wiersze `mask`): surowych i wąskiej składowej."""
    mean = {c: X[mask & (cls == c)].mean(0) for c in classes}
    k = int(NARROW_HZ / (freqs[1] - freqs[0])) | 1
    narrow = {c: v - median_filter(v, k) for c, v in mean.items()}
    sim = pd.DataFrame([[cos(mean[a], mean[b]) for b in classes] for a in classes], classes, classes)
    sim_n = pd.DataFrame([[cos(narrow[a], narrow[b]) for b in classes] for a in classes], classes, classes)
    return sim, sim_n


def pairs_table(conf, gens, sim, sim_n):
    """conf[g][h] = udział klipów testowych pominiętego g przypisanych do h → wiersz na parę (g, h), h ≠ g."""
    return pd.DataFrame([dict(held_out=g, to=h, share=float(conf[g].get(h, 0.0) or 0.0), sim=float(sim.loc[g, h]),
                              sim_narrow=float(sim_n.loc[g, h])) for g in gens for h in gens if h != g])


def top1_agreement(pairs, M, perm, gens):
    """Dla ilu pominiętych generatorów najczęstsza pomyłka wśród generatorów to generator najbardziej podobny."""
    k = 0
    for g in gens:
        share = pairs[pairs.held_out == g].set_index("to").share
        sims = pd.Series({h: M.loc[perm[g], perm[h]] for h in gens if h != g})
        k += int(share.idxmax() == sims.idxmax())
    return k


def permutation_test(pairs, gens, sim, sim_n):
    """Spearman ρ i trafienia top-1 wobec wszystkich permutacji etykiet generatorów (p = udział permutacji ≥ obserwacji)."""
    rows = []
    for name, M in [("raw fakeprint", sim), ("narrow component", sim_n)]:
        def sim_of(perm, M=M):
            return [M.loc[perm[a], perm[b]] for a, b in zip(pairs.held_out, pairs.to)]
        ident = {g: g for g in gens}
        rho_obs = stats.spearmanr(pairs.share, sim_of(ident)).statistic
        top_obs = top1_agreement(pairs, M, ident, gens)
        null = np.array([(stats.spearmanr(pairs.share, sim_of(perm)).statistic, top1_agreement(pairs, M, perm, gens))
                         for perm in (dict(zip(gens, p)) for p in itertools.permutations(gens))])
        rows.append(dict(similarity=name, rho=float(rho_obs), p_perm_rho=float(np.mean(null[:, 0] >= rho_obs - 1e-12)),
                         top1=f"{top_obs}/{len(gens)}", p_perm_top1=float(np.mean(null[:, 1] >= top_obs)),
                         n_perm=len(null)))
    return rows


def to_real(conf, gens):
    """Udział klipów pominiętego generatora przypisanych do klasy real (warunek obalający z planu: większość)."""
    return {g: float(conf[g].get("real", 0.0) or 0.0) for g in gens}
