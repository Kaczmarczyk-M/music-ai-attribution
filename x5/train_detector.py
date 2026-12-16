"""Jeden skrypt treningowy dla D0 i D1 z flagami --classes i --holdout (wymóg z „Podziału pracy”).

Przykłady (z katalogu głównego repo):
    python -m x5.train_detector --detector D0                                   # pełny D0 (jak w notebooku)
    python -m x5.train_detector --detector D0 --holdout TTM05_Mustango          # D0 bez Mustango (A2, LOGO)
    python -m x5.train_detector --detector D1 --device mps                      # pełny D1, ~10 GB cache okien
    python -m x5.train_detector --detector D1 --max-per-class 50 --epochs 1     # szybki test działania
    python -m x5.train_detector --detector D1 --device mps --tag yt \
        --audio-cache results/osoba2/audio_win5s_from2.5s_yt.npy               # D1 na fake'ach po kodeku YouTube
    python -m x5.train_detector --detector D3 --device mps --tag yt \
        --audio-cache results/osoba2/audio_win5s_from2.5s_yt.npy               # D3 (ResNet18) tak samo

--classes  klasy brane pod uwagę (domyślnie real + 5 generatorów)
--holdout  klasy wyłączone z train i val; w teście są, więc wynik pokazuje uogólnienie na nieznany generator
--tag      dopisek do nazwy modelu i wyniku (np. yt dla cache po kodeku), żeby nie nadpisać modelu bazowego
--multiclass  detektor wieloklasowy (A2): klasy = --classes bez --holdout, strata CrossEntropy, najlepsza epoka po
           zbalansowanej accuracy na val. Wynik zawiera macierz pomyłek na teście: dla każdej klasy (także pominiętej)
           udział jej klipów przypisanych do każdej klasy treningowej. p(fake) = 1 − p(real) daje AUC jak wyżej.
    python -m x5.train_detector --detector D1 --multiclass --holdout TTM05_Mustango --device mps --tag yt \
        --audio-cache results/osoba2/audio_win5s_from2.5s_yt.npy
Wynik: model w --out oraz <run>.json (K7) z AUC na val i AUC per generator na test.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .common.stats import bootstrap_ci, save_result
from .data import CLASSES, DATA_ROOT, RESULTS, SR, load_audio, load_meta
from .detectors import D1_CFG, LogisticFakeprint, SpecDetector, d1_window
from .signal.fakeprint import FP_FREQS, fakeprint


def _parallel_map(fn, items, desc):
    from joblib import Parallel, delayed
    t0 = time.time()
    out = Parallel(n_jobs=-1)(delayed(fn)(x) for x in items)
    print(f"{desc}: {len(out)} klipów, {time.time() - t0:.0f} s")
    return out


def _fp_of(path):
    return fakeprint(load_audio(path, SR)[0])


def _win_of(path):
    return d1_window(load_audio(path, SR)[0])


def features_D0(meta, full_meta_len, fp_cache):
    """Fakeprinty: z cache notebooka (wiersze = pełna meta), jeśli pasuje; inaczej liczone."""
    if fp_cache and Path(fp_cache).exists():
        X = np.load(fp_cache, mmap_mode="r")
        if X.shape == (full_meta_len, len(FP_FREQS)):
            return np.asarray(X[meta.index.to_numpy()])
        print(f"cache {fp_cache} ma kształt {X.shape}, nie pasuje do meta: liczę od nowa")
    return np.stack(_parallel_map(_fp_of, meta.path, "fakeprinty")).astype(np.float32)


def windows_D1(meta, full_meta_len, audio_cache):
    """Okna audio D1: z cache notebooka (memmap, wiersze = pełna meta) albo liczone w pamięci."""
    if audio_cache and Path(audio_cache).exists():
        A = np.load(audio_cache, mmap_mode="r")
        if A.shape[0] == full_meta_len:
            return A, meta.index.to_numpy()
        print(f"cache {audio_cache} nie pasuje do meta: liczę okna w pamięci")
    if len(meta) > 3000:
        raise SystemExit("Pełny trening D1 bez cache okien zająłby >10 GB RAM: podaj --audio-cache "
                         "(utworzy go notebook) albo --max-per-class.")
    return np.stack(_parallel_map(_win_of, meta.path, "okna D1")), np.arange(len(meta))


def train_spec(det, A, rows, y, train, val, cfg):
    """D1 i D3. Ta sama pętla co w notebooku: zbalansowane epoki, losowe 3 s z okna 5 s, AdamW, najlepsza epoka po val AUC.
    Detektor wieloklasowy (det.n_out > 1, y = indeks klasy): train_spec_multi."""
    if det.n_out > 1:
        return train_spec_multi(det, A, rows, y, train, val, cfg)
    import torch
    import torch.nn as nn
    r = np.random.default_rng(cfg["SEED"])
    torch.manual_seed(cfg["SEED"])
    idx_real, idx_fake = np.flatnonzero(train & (y == 0)), np.flatnonzero(train & (y == 1))
    val_idx = np.flatnonzero(val)
    crop, n_win = int(cfg["CROP_S"] * SR), A.shape[1]
    opt = torch.optim.AdamW(det.net.parameters(), lr=cfg["LR"], weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state = -1.0, None
    for ep in range(cfg["EPOCHS"]):
        n = min(len(idx_real), len(idx_fake))
        ep_idx = np.concatenate([r.choice(idx_real, n, replace=False), r.choice(idx_fake, n, replace=False)])
        r.shuffle(ep_idx)
        det.net.train()
        losses = []
        for i in range(0, len(ep_idx), cfg["BATCH"]):
            b = np.sort(ep_idx[i:i + cfg["BATCH"]])
            off = r.integers(0, n_win - crop + 1, len(b))
            xb = np.stack([A[rows[j], o:o + crop] for j, o in zip(b, off)]).astype(np.float32)
            xb = torch.as_tensor(xb, device=det.device)
            yb = torch.as_tensor(y[b], dtype=torch.float32, device=det.device)
            loss = loss_fn(det.net(det.spec(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        det.net.eval()
        auc = roc_auc_score(y[val_idx], det.predict_windows(A[rows[val_idx]]))
        print(f"{det.name} epoka {ep + 1}/{cfg['EPOCHS']}: loss {np.mean(losses):.4f}, val AUC {auc:.4f}")
        if auc > best:
            best, best_state = auc, {k: v.detach().clone() for k, v in det.net.state_dict().items()}
    det.net.load_state_dict(best_state)
    return best


def train_spec_multi(det, A, rows, y, train, val, cfg):
    """Jak train_spec, ale dla n_out klas: w epoce tyle samo klipów z każdej klasy, CrossEntropy, najlepsza epoka po
    zbalansowanej accuracy na val. y: indeks klasy 0..n_out-1 (wiersze spoza train/val mogą mieć -1)."""
    import torch
    import torch.nn as nn
    r = np.random.default_rng(cfg["SEED"])
    torch.manual_seed(cfg["SEED"])
    by_class = [np.flatnonzero(train & (y == k)) for k in range(det.n_out)]
    assert all(len(ix) for ix in by_class), "każda klasa treningowa musi mieć klipy w train"
    val_idx = np.flatnonzero(val)
    crop, n_win = int(cfg["CROP_S"] * SR), A.shape[1]
    opt = torch.optim.AdamW(det.net.parameters(), lr=cfg["LR"], weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state = -1.0, None
    for ep in range(cfg["EPOCHS"]):
        n = min(len(ix) for ix in by_class)
        ep_idx = np.concatenate([r.choice(ix, n, replace=False) for ix in by_class])
        r.shuffle(ep_idx)
        det.net.train()
        losses = []
        for i in range(0, len(ep_idx), cfg["BATCH"]):
            b = np.sort(ep_idx[i:i + cfg["BATCH"]])
            off = r.integers(0, n_win - crop + 1, len(b))
            xb = np.stack([A[rows[j], o:o + crop] for j, o in zip(b, off)]).astype(np.float32)
            xb = torch.as_tensor(xb, device=det.device)
            yb = torch.as_tensor(y[b], dtype=torch.long, device=det.device)
            loss = loss_fn(det.net(det.spec(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        det.net.eval()
        bacc = balanced_accuracy_score(y[val_idx], det.predict_windows(A[rows[val_idx]]).argmax(1))
        print(f"{det.name} epoka {ep + 1}/{cfg['EPOCHS']}: loss {np.mean(losses):.4f}, val balanced acc {bacc:.4f}")
        if bacc > best:
            best, best_state = bacc, {k: v.detach().clone() for k, v in det.net.state_dict().items()}
    det.net.load_state_dict(best_state)
    return best


def confusion(proba, cls, test, labels, classes):
    """Dla każdej klasy z `classes` (także pominiętej): udział jej klipów testowych przypisanych do każdej z `labels`."""
    pred = np.asarray(labels)[np.asarray(proba).argmax(1)]
    out = {}
    for c in classes:
        m = test & (cls == c)
        out[c] = {lab: float((pred[m] == lab).mean()) if m.any() else None for lab in labels}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=["D0", "D1", "D3"], required=True)
    ap.add_argument("--classes", nargs="+", default=CLASSES)
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--out", default=RESULTS)
    ap.add_argument("--fp-cache", default=RESULTS / "X_fakeprint_nfft16384_win200_1000-7000.npy")
    ap.add_argument("--audio-cache", default=RESULTS / "audio_win5s_from2.5s.npy")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=D1_CFG["EPOCHS"])
    ap.add_argument("--max-per-class", type=int, default=None, help="tylko do szybkich testów")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--multiclass", action="store_true", help="detektor wieloklasowy (A2)")
    a = ap.parse_args(argv)

    assert "real" in a.classes, "potrzebna klasa real"
    assert not set(a.holdout) - set(a.classes), "--holdout musi być podzbiorem --classes"
    full = load_meta(a.data_root)                               # pełna meta = kolejność wierszy w cache
    meta = full[full.cls.isin(a.classes)]
    if a.max_per_class:
        import pandas as pd
        meta = pd.concat([d.sample(min(len(d), a.max_per_class), random_state=a.seed) for _, d in meta.groupby("cls")])
    meta = meta.sort_index()
    cls, split = meta.cls.to_numpy(), meta.split.to_numpy()
    y = (cls != "real").astype(int)
    seen = ~np.isin(cls, a.holdout)
    train, val, test = (split == "train") & seen, (split == "val") & seen, split == "test"
    labels = [c for c in a.classes if c not in a.holdout]          # klasy wyjścia detektora wieloklasowego
    y_cls = np.array([labels.index(c) if c in labels else -1 for c in cls])
    tag = "_".join(["without"] + a.holdout) if a.holdout else "all"
    if a.multiclass:
        tag = "multi_" + tag
    if set(a.classes) != set(CLASSES):
        tag += "_classes-" + "-".join(c.split("_")[0] for c in a.classes if c != "real")
    if a.max_per_class:
        tag += f"_n{a.max_per_class}"
    if a.tag:
        tag += f"_{a.tag}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{a.detector} {tag}: train {train.sum()}, val {val.sum()}, test {test.sum()} klipów")

    if a.detector == "D0":
        X = features_D0(meta, len(full), a.fp_cache)
        det = LogisticFakeprint(LogisticFakeprint.new_classifier())
        if a.multiclass:
            det.clf.fit(X[train], y_cls[train])
            proba = det.clf.predict_proba(X)
            p = 1 - proba[:, labels.index("real")]
        else:
            det.clf.fit(X[train], y[train])
            p = det.predict_fp(X)
        model_path = out / f"D0_logistic_{tag}.joblib"
        import joblib
        joblib.dump(det.clf, model_path)
    else:
        cfg = dict(D1_CFG, EPOCHS=a.epochs, SEED=a.seed)
        A, rows = windows_D1(meta, len(full), a.audio_cache)
        import torch
        torch.manual_seed(a.seed)                               # przed utworzeniem sieci: obejmuje wagi początkowe
        det = SpecDetector(a.device, cfg=cfg, arch="cnn" if a.detector == "D1" else "resnet18",
                           n_out=len(labels) if a.multiclass else 1)
        t0 = time.time()
        train_spec(det, A, rows, y_cls if a.multiclass else y, train, val, cfg)
        print(f"trening {det.name}: {(time.time() - t0) / 60:.1f} min")
        p = np.concatenate([det.predict_windows(np.asarray(A[r])) for r in np.array_split(rows, max(1, len(rows) // 512))])
        if a.multiclass:
            proba, p = p, 1 - p[:, labels.index("real")]
        model_path = out / f"{det.name}_{tag}.pt"
        torch.save(det.net.state_dict(), model_path)

    groups = meta.caption_id.to_numpy()
    res = dict(val_auc=float(roc_auc_score(y[val], p[val])), test=[])
    if a.multiclass:
        res["labels"] = labels
        res["val_balanced_accuracy"] = float(balanced_accuracy_score(y_cls[val], proba[val].argmax(1)))
        res["confusion"] = confusion(proba, cls, test, labels, a.classes)
        for c, row in res["confusion"].items():
            print(f"  test {c:18s} {'(holdout) ' if c in a.holdout else ''}→ " +
                  ", ".join(f"{k.split('_')[-1]} {v:.2f}" for k, v in row.items() if v))
    for g in [c for c in a.classes if c != "real"]:
        m = test & np.isin(cls, ["real", g])
        idx = np.flatnonzero(m)
        auc = bootstrap_ci(idx.astype(float), groups[idx],
                           stat=lambda v: roc_auc_score(y[v.astype(int)], p[v.astype(int)]), n=500)
        res["test"].append(dict(gen=g, held_out=g in a.holdout, auc=auc[0], auc_lo=auc[1], auc_hi=auc[2],
                                n_fake=int((m & (y == 1)).sum()), n_real=int((m & (y == 0)).sum())))
        print(f"  test {g:18s} {'(holdout) ' if g in a.holdout else ''}AUC {auc[0]:.3f} [{auc[1]:.3f}, {auc[2]:.3f}]")
    print(f"val AUC {res['val_auc']:.4f}; model: {model_path}")
    save_result(f"train_{a.detector}_{tag}", res, out_dir=out, seed=a.seed, device=a.device,
                inputs=dict(classes=a.classes, holdout=a.holdout, model=str(model_path.name), multiclass=a.multiclass,
                            max_per_class=a.max_per_class, epochs=a.epochs if a.detector != "D0" else None,
                            audio_cache=str(a.audio_cache) if a.detector != "D0" else None))


if __name__ == "__main__":
    main()
