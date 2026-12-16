"""Dane FakeMusicCaps: klasy, podział, wczytywanie audio (ten sam przepis co w notebooku Osoby 2).

Struktura danych: data/FakeMusicCaps/<klasa>/<caption_id>.wav (pobieranie: data/README.md).
Dane w innym miejscu (np. na Google Drive): zmienna środowiskowa X5_DATA_ROOT=<katalog z podkatalogami klas>.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("X5_DATA_ROOT", ROOT / "data" / "FakeMusicCaps"))
CONTRACTS = ROOT / "contracts"
RESULTS = ROOT / "results" / "osoba2"

SR = 16_000            # FakeMusicCaps: 16 kHz mono; klipy real (YouTube, 44,1/48 kHz) są resamplowane
BAND = (1_000, 7_000)  # pasmo analizy fakeprintu [Fourier25 §4.3]

# f_lat = f_out / ∏ stride; piki dekonwolucji leżą na wielokrotnościach f_lat.
# 🟧 K2 (Osoba 1): f_lat czytane z contracts/peaks/<gen>.json (pole f_lat_hz; źródła w polu source).
GEN_NAMES = [
    "TTM01_MusicGen",      # EnCodec 32 kHz, ×640 → 50 Hz
    "TTM02_MusicLDM",      # HiFi-GAN 16 kHz, ×160 → 100 Hz
    "TTM03_AudioLDM2",     # HiFi-GAN 16 kHz, ×160 → 100 Hz
    "TTM04_StableAudio",   # VAE Oobleck 44,1 kHz, ×2048 → 21,533 Hz
    "TTM05_Mustango",      # HiFi-GAN 16 kHz, ×160 → 100 Hz
]


def f_lat_from_contract(gen, contracts=CONTRACTS):
    """K2: f_lat_hz z contracts/peaks/<gen>.json. Brak pliku to błąd: bez f_lat generator wypadłby z testów po cichu."""
    path = contracts / "peaks" / f"{gen}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}: brak kontraktu K2 z f_lat_hz dla {gen}")
    return float(json.loads(path.read_text())["f_lat_hz"])


GENS = {g: dict(f_lat=f_lat_from_contract(g)) for g in GEN_NAMES}
CLASSES = ["real"] + list(GENS)


def split_of(caption_id):
    """Zastępnik K1: train/val/test = 70/10/20 z hasha opisu (te same opisy zawsze w tym samym splicie)."""
    h = int(hashlib.md5(caption_id.encode()).hexdigest(), 16) % 10
    return "train" if h <= 6 else "val" if h == 7 else "test"


def load_meta(data_root=DATA_ROOT, classes=CLASSES, splits_csv=CONTRACTS / "splits.csv", with_sr=False,
              clean=True):
    """Tabela klipów: cls, caption_id, path, split (+ sr_native). Kolejność wierszy jak w notebooku
    (sortowanie po cls, caption_id), więc pasuje do cache fakeprintów X i do predictions.csv.
    🟪 K1 (Osoba 3): jeśli istnieje contracts/splits.csv (kolumny caption_id, split), używany jest on.

    clean (domyślnie): pomija kopie „<id> 2.wav” (bajtowo identyczne z <id>.wav) i fake'i, których opis nie ma klipu
    real. Zostaje 5237 klipów na klasę, 31 422 wiersze. Lista usuniętych plików: data/removed_clips.txt."""
    data_root = Path(data_root)
    rows = []
    copies = re.compile(r"(.+) \d+")
    real_ids = {p.stem for p in (data_root / "real").glob("*.wav")} if clean else set()
    for cls in classes:
        d = data_root / cls
        if not d.exists():
            raise FileNotFoundError(f"Brak katalogu klasy: {d}")
        paths = sorted(d.glob("*.wav"))
        if clean:
            stems = {p.stem for p in paths}
            paths = [p for p in paths if not ((c := copies.fullmatch(p.stem)) and c.group(1) in stems)]
            if cls != "real" and real_ids:
                paths = [p for p in paths if p.stem in real_ids]
        rows += [dict(cls=cls, caption_id=p.stem, path=p) for p in paths]
    meta = pd.DataFrame(rows, columns=["cls", "caption_id", "path"])
    if meta.empty:
        raise RuntimeError(f"Nie znaleziono plików WAV w {data_root}")
    meta = meta.sort_values(["cls", "caption_id"]).reset_index(drop=True)
    if splits_csv is not None and Path(splits_csv).exists():
        s = pd.read_csv(splits_csv).drop_duplicates("caption_id").set_index("caption_id").split
        meta["split"] = meta.caption_id.map(s)
        assert meta.split.notna().all(), "splits.csv nie obejmuje wszystkich klipów"
    else:
        meta["split"] = meta.caption_id.map(split_of)
    assert meta.groupby("caption_id").split.nunique().max() <= 1, "przeciek opisów między splitami"
    if with_sr:
        import librosa
        meta["sr_native"] = meta.path.map(librosa.get_samplerate)
    return meta


def load_audio(path, sr=SR):
    """Mono, resampling do `sr`. Zwraca (audio float32, natywna Fs pliku)."""
    import librosa
    x, _ = librosa.load(path, sr=sr, mono=True)  # nigdy sr=None
    return x.astype(np.float32), librosa.get_samplerate(path)


def to_sr(x, sr_in, sr_out=SR):
    """Sygnał w pamięci (np. po przekodowaniu) do częstotliwości detektora."""
    x = np.asarray(x, np.float32)
    assert x.ndim == 1, "oczekiwane mono"
    if sr_in == sr_out:
        return x
    import librosa
    return librosa.resample(x, orig_sr=sr_in, target_sr=sr_out).astype(np.float32)
