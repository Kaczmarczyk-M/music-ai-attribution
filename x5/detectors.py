"""K4 (Osoba 2): detektory z jednym interfejsem predict_proba(wave, sr) → p(fake).

    from x5.detectors import load
    D0 = load("D0")                     # regresja logistyczna na fakeprincie
    D1 = load("D1", device="mps")       # CNN na log-STFT (7,81 Hz/bin)
    D2 = load("D2")                     # SONICS SpecTTTra-α 5 s (fork z poprawką resamplingu)
    p = D1.predict_proba(wave, sr)      # dowolna Fs: resampling do 16 kHz w środku

Wagi D0 i D1 leżą w results/osoba2/ (trening: python -m x5.train_detector).
D1 ma też wejście spektrogramowe (D1.spec, D1.net) do atrybucji (IG, Grad-CAM, Occlusion; Captum też zadziała).
Kod jest skopiowany z notebooks/X5_osoba2_lab.ipynb; wyniki w results/ policzył notebook.
"""
from pathlib import Path

import numpy as np

from .data import RESULTS, SR, to_sr
from .fakeprint_v0 import FP_FREQS, fakeprint   # 🟧 K5: podmienić na x5.signal od Osoby 1


class Detector:
    name = "base"

    def predict(self, audio, sr=SR) -> float:
        raise NotImplementedError

    def predict_proba(self, wave, sr=SR) -> float:
        """Interfejs z „Podziału pracy”: mono numpy, dowolna Fs → p(fake) w [0, 1]."""
        return self.predict(wave, sr)


# ---------------------------------------------------------------- D0
class LogisticFakeprint(Detector):
    """D0: StandardScaler + LogisticRegression(C=1, class_weight='balanced') na fakeprincie [Fourier25]."""
    name = "D0_logistic"
    freqs = FP_FREQS

    def __init__(self, clf):
        self.clf = clf

    @classmethod
    def from_file(cls, path=RESULTS / "D0_logistic.joblib"):
        import joblib
        obj = joblib.load(path)
        return cls(obj[1] if isinstance(obj, tuple) else obj)   # logo_D0_without_<g>.joblib = (wieloklasowy, binarny)

    @staticmethod
    def new_classifier(C=1.0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))

    def predict_fp(self, fps):
        return self.clf.predict_proba(np.atleast_2d(fps))[:, 1]

    def predict(self, audio, sr=SR) -> float:
        return float(self.predict_fp(fakeprint(to_sr(audio, sr)))[0])

    @property
    def weights(self):
        """Wagi w jednostkach fakeprintu (po cofnięciu standaryzacji), indeksowane jak FP_FREQS."""
        sc, lr = self.clf[0], self.clf[-1]
        return lr.coef_[0] / sc.scale_


# ---------------------------------------------------------------- D1
D1_CFG = dict(
    N_FFT=2048, HOP=512,          # 7,81 Hz/bin < f_lat/2 dla wszystkich generatorów
    WIN_S=5.0, WIN_START_S=2.5,   # stałe okno 5 s (jak D2)
    CROP_S=3.0,                   # trening na losowych 3 s z tego okna
    EPOCHS=8, BATCH=32, LR=1e-3, SEED=0,
)


def d1_window(x, sr=SR, cfg=D1_CFG):
    """Okno wejściowe D1: WIN_S sekund od WIN_START_S (krótszy klip: koniec nagrania + zera)."""
    n, s = int(cfg["WIN_S"] * sr), int(cfg["WIN_START_S"] * sr)
    s = max(0, min(s, len(x) - n))
    x = x[s:s + n]
    return np.pad(x, (0, n - len(x))).astype(np.float32)


def _spec_cnn(ch=(16, 32, 64, 128, 256)):
    import torch.nn as nn

    class SpecCNN(nn.Module):
        """CNN w stylu [Afchar24]: 5 bloków conv3×3-BN-ReLU-maxpool, global average pooling, 2 warstwy FC."""

        def __init__(self):
            super().__init__()
            layers, c_in = [], 1
            for c in ch:
                layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
                c_in = c
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Linear(c_in, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, s):  # s: [B, 1, F, T]
            return self.head(self.features(s).mean((-2, -1))).squeeze(-1)

    return SpecCNN()


class SpecDetector(Detector):
    """D1: CNN na liniowym log-STFT. Wejście sieci to spektrogram [B, 1, F, T] (spec), więc atrybucje liczy się na nim."""
    name = "D1_cnn"

    def __init__(self, device="cpu", cfg=D1_CFG, weights=None):
        import torch
        self.torch, self.cfg, self.device = torch, cfg, torch.device(device)
        self.n_fft, self.hop = cfg["N_FFT"], cfg["HOP"]
        self.freqs = np.fft.rfftfreq(self.n_fft, 1 / SR)
        self.window = torch.hann_window(self.n_fft, device=self.device)
        self.net = _spec_cnn().to(self.device)
        if weights is not None:
            self.net.load_state_dict(torch.load(weights, map_location=self.device))
        self.net.eval()

    def spec(self, audio):
        """audio [B, N] (tensor na device) → znormalizowany log-|STFT| [B, 1, F, T] (top_db = 80 per klip)."""
        torch = self.torch
        S = torch.stft(audio, self.n_fft, self.hop, window=self.window, return_complex=True).abs()
        db = 20 * torch.log10(S + 1e-7)
        db = torch.maximum(db, db.amax((-2, -1), keepdim=True) - 80)
        db = (db - db.mean((-2, -1), keepdim=True)) / (db.std((-2, -1), keepdim=True) + 1e-6)
        return db[:, None]

    def logits(self, windows):
        with self.torch.no_grad():
            x = self.torch.as_tensor(np.asarray(windows, np.float32), device=self.device)
            return self.net(self.spec(x)).cpu().numpy()

    def predict(self, audio, sr=SR) -> float:
        w = d1_window(to_sr(audio, sr))
        return float(1 / (1 + np.exp(-self.logits(w[None])[0])))

    def predict_windows(self, windows, batch_size=64):
        """Zbiorczo dla gotowych okien d1_window [N, WIN_S·SR]."""
        out = [self.logits(windows[i:i + batch_size]) for i in range(0, len(windows), batch_size)]
        return 1 / (1 + np.exp(-np.concatenate(out)))


# ---------------------------------------------------------------- D2
SONICS = dict(GIT_URL="https://github.com/PatrykJanSozanski/sonics", BRANCH="fix/resample-audio-to-config-rate",
              CKPT="awsaf49/sonics-spectttra-alpha-5s")


class SonicsDetector(Detector):
    """D2: SpecTTTra z SONICS. Wymaga forka z poprawką resamplingu:
    pip install --no-deps "git+https://github.com/PatrykJanSozanski/sonics@fix/resample-audio-to-config-rate"
    Wejście jak w ewaluacji SONICS: mono 16 kHz, 5 s, normalizacja std. Przy pierwszym użyciu pobiera checkpoint z HF."""
    name = "D2_spectttra"

    def __init__(self, ckpt=SONICS["CKPT"], device="cpu"):
        import torch
        from sonics import HFAudioClassifier
        from sonics.utils.dataset import AudioDataset
        self.torch, self.device = torch, device
        self.model = HFAudioClassifier.from_pretrained(ckpt).to(device).eval()
        a = self.model.config.audio
        self.sr, self.max_len = int(a.sample_rate), int(a.max_time * a.sample_rate)
        self._ds = AudioDataset([], [], max_len=self.max_len, random_sampling=False, train=False, sample_rate=self.sr)

    def prepare(self, audio, sr):
        x = to_sr(audio, sr, self.sr)
        x = self._ds.crop_or_pad(x, self.max_len, random_sampling=False)
        return x / max(float(np.std(x)), 1e-6)

    def predict(self, audio, sr=SR) -> float:
        x = self.torch.from_numpy(self.prepare(audio, sr)).float()[None].to(self.device)
        with self.torch.no_grad():
            return float(self.torch.sigmoid(self.model(x)).item())


# ---------------------------------------------------------------- fabryka
def load(name, device="cpu", results=RESULTS, weights=None):
    """name: D0 | D1 | D2 (albo pełne nazwy D0_logistic, D1_cnn, D2_spectttra). weights: inny plik wag (np. model bez g)."""
    key = name.split("_")[0].upper()
    results = Path(results)
    if key == "D0":
        return LogisticFakeprint.from_file(weights or results / "D0_logistic.joblib")
    if key == "D1":
        return SpecDetector(device, weights=weights or results / f"D1_cnn_nfft{D1_CFG['N_FFT']}_hop{D1_CFG['HOP']}.pt")
    if key == "D2":
        return SonicsDetector(device=device)
    raise ValueError(f"nieznany detektor: {name}")
