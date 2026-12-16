"""Wspólne rzeczy poleceń A1: ścieżki, tabela klipów, podziały, zapis wyników z manifestem."""
import subprocess
from pathlib import Path

import numpy as np

from ..common.stats import save_result
from ..data import CLASSES, ROOT, load_meta

OUT = ROOT / "results" / "experiments"          # wyniki A1 (te same co w notebooks/experiments.ipynb)
CACHE = ROOT / "results" / "osoba2"              # modele i duże cache (*.npy poza gitem, data/README.md)
SEED = 0
FFMPEG = "9.0.2"    # jedna wersja dla całego A1: wynik kodeków zależy od wersji ffmpeg

AUDIO_CACHE = CACHE / "audio_win5s_from2.5s.npy"            # okna D1 (5 s od 2,5 s, 16 kHz), wiersze = meta
AUDIO_CACHE_YT = CACHE / "audio_win5s_from2.5s_yt.npy"      # to samo, fake'i po kodeku YouTube (x5.codec)
FP_CACHE = CACHE / "X_fakeprint_nfft16384_win200_1000-7000.npy"
FP_CACHE_YT = CACHE / "X_fakeprint_nfft16384_win200_1000-7000_yt.npy"


def rel(path):
    """Ścieżka względem katalogu głównego repo (do manifestów)."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def save(name, obj, device="cpu", **inputs):
    """results/experiments/<name>.json z manifestem (commit, seed, urządzenie, wejścia)."""
    path = save_result(name, obj, inputs=inputs, out_dir=OUT, seed=SEED, device=device)
    print(f"zapisano {rel(path)}")
    return path


def ffmpeg_version():
    out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout
    return out.split(" Copyright")[0]


def require_ffmpeg():
    """Przerywa, zanim polecenie A1 policzy albo nadpisze cokolwiek inną wersją ffmpeg niż FFMPEG."""
    found = ffmpeg_version()
    if found.split()[2] != FFMPEG:
        raise RuntimeError(f"A1 liczymy z ffmpeg {FFMPEG}, a w PATH jest „{found}”. Ustaw w PATH wersję {FFMPEG} albo "
                           "zmień FFMPEG w x5/a1/common.py i przelicz całe A1 (make a1).")
    return found


class Clips:
    """Tabela klipów w kolejności cache (load_meta) z tablicami, których używają wszystkie kroki A1."""

    def __init__(self, data_root=None, with_real_sr=False):
        kw = {} if data_root is None else dict(data_root=data_root)
        self.meta = load_meta(**kw)
        if with_real_sr:
            import soundfile as sf
            real = self.meta.cls == "real"
            self.meta.loc[real, "sr_native"] = [sf.info(p).samplerate for p in self.meta.path[real]]
        self.cls = self.meta.cls.to_numpy()
        self.cap = self.meta.caption_id.to_numpy()
        self.y = (self.cls != "real").astype(int)
        self.train, self.val, self.test = [(self.meta.split == s).to_numpy() for s in ("train", "val", "test")]

    def __len__(self):
        return len(self.meta)

    def sample(self, mask, n_per_class, seed=SEED, classes=CLASSES):
        """Te same klipy co w notebooku: dla każdej klasy po kolei n losowych wierszy z maski (jeden generator)."""
        r = np.random.default_rng(seed)
        return {c: np.sort(r.choice(np.flatnonzero(mask & (self.cls == c)), n_per_class, replace=False))
                for c in classes}
