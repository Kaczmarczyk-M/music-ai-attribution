"""Dane FakeMusicCaps: klasy, podział, wczytywanie audio (ten sam przepis co w notebooku Osoby 2).

Struktura danych: data/FakeMusicCaps/<klasa>/<caption_id>.wav (pobieranie: data/README.md).
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "FakeMusicCaps"
CONTRACTS = ROOT / "contracts"
RESULTS = ROOT / "results" / "osoba2"

SR = 16_000            # FakeMusicCaps: 16 kHz mono; klipy real (YouTube, 44,1/48 kHz) są resamplowane
BAND = (1_000, 7_000)  # pasmo analizy fakeprintu [Fourier25 §4.3]

# f_lat = f_out / ∏ stride; piki dekonwolucji leżą na wielokrotnościach f_lat.
# 🟧 K2 (Osoba 1): wartości do weryfikacji; Mustango ≈ 100 Hz (rodzina AudioLDM), jeszcze niepotwierdzone.
GENS = {
    "TTM01_MusicGen":    dict(f_lat=50.0),           # Encodec 32 kHz, stride 640
    "TTM02_MusicLDM":    dict(f_lat=100.0),          # HiFi-GAN 16 kHz, hop 160
    "TTM03_AudioLDM2":   dict(f_lat=100.0),          # VAE + HiFi-GAN 16 kHz
    "TTM04_StableAudio": dict(f_lat=44100 / 2048),   # VAE 44,1 kHz, ×2048 → 21,533 Hz
    "TTM05_Mustango":    dict(f_lat=None),           # do ustalenia (K2)
}
CLASSES = ["real"] + list(GENS)


def split_of(caption_id):
    """Zastępnik K1: train/val/test = 70/10/20 z hasha opisu (te same opisy zawsze w tym samym splicie)."""
    h = int(hashlib.md5(caption_id.encode()).hexdigest(), 16) % 10
    return "train" if h <= 6 else "val" if h == 7 else "test"


def load_meta(data_root=DATA_ROOT, classes=CLASSES, splits_csv=CONTRACTS / "splits.csv", with_sr=False,
              drop_copies=False):
    """Tabela klipów: cls, caption_id, path, split (+ sr_native). Kolejność wierszy jak w notebooku
    (sortowanie po cls, caption_id), więc pasuje do cache fakeprintów X i do predictions.csv.
    🟪 K1 (Osoba 3): jeśli istnieje contracts/splits.csv (kolumny caption_id, split), używany jest on.

    drop_copies: pomija pliki „<id> 2.wav” (kopie macOS, bajtowo identyczne z <id>.wav; lokalnie 147 w real).
    Domyślnie False, bo cache i wyniki w results/osoba2 policzono razem z nimi (wpływ na AUC/FPR < 0,01, data/README.md)."""
    data_root = Path(data_root)
    rows = []
    for cls in classes:
        d = data_root / cls
        if not d.exists():
            raise FileNotFoundError(f"Brak katalogu klasy: {d}")
        paths = sorted(d.glob("*.wav"))
        if drop_copies:
            stems = {p.stem for p in paths}
            paths = [p for p in paths if not (re.fullmatch(r"(.+) \d+", p.stem) and
                                              re.fullmatch(r"(.+) \d+", p.stem).group(1) in stems)]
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
