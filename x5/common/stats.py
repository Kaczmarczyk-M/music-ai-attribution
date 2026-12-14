"""K6 + K7 (Osoba 2): przedziały ufności bootstrap i zapis wyników z manifestem.

Ten sam kod co w notebooku notebooks/X5_osoba2_lab.ipynb. Nie zmieniać sygnatur bez uzgodnienia z zespołem.

    from x5.common.stats import bootstrap_ci, vs_control, save_result
"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def bootstrap_ci(values, groups=None, stat=np.mean, n=2000, alpha=0.05, seed=0):
    """(wartość, dolna granica, górna granica). Losowane są całe grupy (caption_id),
    bo klipy z tym samym opisem są skorelowane."""
    values = np.asarray(values, float)
    groups = np.arange(len(values)) if groups is None else np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    r = np.random.default_rng(seed)
    boots = [stat(values[np.concatenate([idx[g] for g in r.choice(ug, len(ug))])]) for _ in range(n)]
    return float(stat(values)), *map(float, np.quantile(boots, [alpha / 2, 1 - alpha / 2]))


def vs_control(a, b, groups=None, **kw):
    """Sparowana różnica a − b z przedziałem bootstrap (np. notch na pikach − notch przesunięty)."""
    return bootstrap_ci(np.asarray(a) - np.asarray(b), groups, **kw)


def diff_of_means_ci(a, a_groups, b, b_groups, n=2000, alpha=0.05, seed=0):
    """mean(a) − mean(b) dla dwóch niezależnych prób (np. klipy fake i klipy real) z przedziałem bootstrap:
    w każdym losowaniu osobno losowane są grupy (caption_id) próby a i próby b. Zwraca (wartość, lo, hi)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ga, gb = np.asarray(a_groups), np.asarray(b_groups)
    ua, ub = np.unique(ga), np.unique(gb)
    ia = {g: np.flatnonzero(ga == g) for g in ua}
    ib = {g: np.flatnonzero(gb == g) for g in ub}
    r = np.random.default_rng(seed)
    boots = [a[np.concatenate([ia[g] for g in r.choice(ua, len(ua))])].mean()
             - b[np.concatenate([ib[g] for g in r.choice(ub, len(ub))])].mean() for _ in range(n)]
    return float(a.mean() - b.mean()), *map(float, np.quantile(boots, [alpha / 2, 1 - alpha / 2]))


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def save_result(name, obj, inputs=None, out_dir="results/osoba2", seed=0, device="cpu"):
    """K7: zapisuje results/<...>/<name>.json = {result, run_manifest}. Każda liczba w artykule ma pochodzić z takiego pliku."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "brak-git"
    man = dict(name=name, time=time.strftime("%Y-%m-%d %H:%M"), seed=seed, commit=commit, device=device,
               machine=platform.platform(), python=sys.version.split()[0], inputs=inputs or {})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(dict(result=obj, run_manifest=man), indent=2, default=str))
    return path
