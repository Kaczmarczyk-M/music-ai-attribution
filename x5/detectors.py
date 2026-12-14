"""K4 (Osoba 2): detektory z jednym interfejsem predict_proba(wave, sr) → p(fake).

    from x5.detectors import load
    D0 = load("D0")                     # regresja logistyczna na fakeprincie
    D1 = load("D1", device="mps")       # CNN na log-STFT (7,81 Hz/bin)
    D2 = load("D2")                     # SONICS SpecTTTra-α 5 s (fork z poprawką resamplingu)
    D1y = load("D1_cnn_yt")             # D1 trenowany na fake'ach po kodeku YouTube (x5.codec)
    D3 = load("D3_resnet18_yt")         # ResNet18 na tym samym STFT, też po kodeku YouTube
    p = D1.predict_proba(wave, sr)      # dowolna Fs: resampling do 16 kHz w środku

Wagi D0, D1 i D3 leżą w results/osoba2/ (trening: python -m x5.train_detector).
D1 i D3 mają wejście spektrogramowe (det.spec, det.net) do atrybucji (x5.attribution).
"""
from pathlib import Path

import numpy as np

from .data import RESULTS, SR, to_sr
from .signal.fakeprint import FP_FREQS, fakeprint   # K5 (Osoba 1)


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


def _spec_cnn(ch=(16, 32, 64, 128, 256), n_out=1):
    import torch.nn as nn

    class SpecCNN(nn.Module):
        """CNN w stylu [Afchar24]: 5 bloków conv3×3-BN-ReLU-maxpool, global average pooling, 2 warstwy FC.
        n_out = 1: jeden logit p(fake); n_out > 1: logity klas (A2, detektor wieloklasowy)."""

        def __init__(self):
            super().__init__()
            layers, c_in = [], 1
            for c in ch:
                layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
                c_in = c
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Linear(c_in, 64), nn.ReLU(), nn.Linear(64, n_out))

        def forward(self, s):  # s: [B, 1, F, T] → [B] (n_out = 1) albo [B, n_out]
            out = self.head(self.features(s).mean((-2, -1)))
            return out.squeeze(-1) if n_out == 1 else out

    return SpecCNN()


def _resnet18(n_out=1):
    """D3: ResNet18 jak w FMC24 (bez wag ImageNet, 1 kanał wejścia, 1 logit), ale na tym samym STFT co D1.
    FMC24 używa n_fft = 512 (31 Hz na bin), co nie rozdziela pików co 50 Hz; tutaj wspólna siatka 7,81 Hz na bin."""
    import timm
    import torch.nn as nn

    class ResNet18Spec(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = timm.create_model("resnet18", pretrained=False, in_chans=1, num_classes=n_out)

        def forward(self, s):  # s: [B, 1, F, T]
            out = self.body(s)
            return out.squeeze(-1) if n_out == 1 else out

    return ResNet18Spec()


ARCHS = {"cnn": _spec_cnn, "resnet18": _resnet18}


class SpecDetector(Detector):
    """D1 (arch="cnn") i D3 (arch="resnet18"): sieć na liniowym log-STFT. Wejście sieci to spektrogram [B, 1, F, T]
    (spec), więc atrybucje liczy się na nim. Oba detektory mają tę samą siatkę (x5.grid)."""
    name = "D1_cnn"

    def __init__(self, device="cpu", cfg=D1_CFG, weights=None, arch="cnn", name=None, n_out=1):
        import torch
        self.torch, self.cfg, self.device, self.arch, self.n_out = torch, cfg, torch.device(device), arch, n_out
        self.name = name or ("D1_cnn" if arch == "cnn" else f"D3_{arch}")
        self.n_fft, self.hop = cfg["N_FFT"], cfg["HOP"]
        self.freqs = np.fft.rfftfreq(self.n_fft, 1 / SR)
        self.window = torch.hann_window(self.n_fft, device=self.device)
        self.net = ARCHS[arch](n_out=n_out).to(self.device)
        if weights is not None:
            self.net.load_state_dict(torch.load(weights, map_location=self.device))
        self.net.eval()

    def cam_layer(self, net=None):
        """Warstwa dla Grad-CAM: ostatnia konwolucja CNN (jak w notebooku), wyjście ostatniego bloku ResNet."""
        net = net or self.net
        if self.arch == "resnet18":
            return net.body.layer4
        from .attribution import last_conv
        return last_conv(net)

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
        """Zbiorczo dla gotowych okien d1_window [N, WIN_S·SR]: p(fake) [N], a dla n_out > 1 softmax [N, n_out]."""
        out = np.concatenate([self.logits(windows[i:i + batch_size]) for i in range(0, len(windows), batch_size)])
        if self.n_out == 1:
            return 1 / (1 + np.exp(-out))
        e = np.exp(out - out.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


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
# Detektory spektrogramowe: nazwa → (architektura, plik wag w results/osoba2). Sufiks _yt: trening na fake'ach po kodeku
# YouTube (x5.codec), czyli bez różnicy kodeka między klasami.
SPEC_MODELS = {
    "D1_cnn": ("cnn", f"D1_cnn_nfft{D1_CFG['N_FFT']}_hop{D1_CFG['HOP']}.pt"),
    "D1_cnn_yt": ("cnn", "D1_cnn_all_yt.pt"),
    "D3_resnet18_yt": ("resnet18", "D3_resnet18_all_yt.pt"),
}


def load(name, device="cpu", results=RESULTS, weights=None):
    """name: D0 | D1 | D2 albo pełna nazwa (D0_logistic, D1_cnn, D1_cnn_yt, D3_resnet18_yt, D2_spectttra).
    weights: inny plik wag (np. model bez generatora g)."""
    results = Path(results)
    full = {"D0": "D0_logistic", "D1": "D1_cnn", "D2": "D2_spectttra", "D3": "D3_resnet18_yt"}.get(name.upper(), name)
    if full == "D0_logistic":
        return LogisticFakeprint.from_file(weights or results / "D0_logistic.joblib")
    if full in SPEC_MODELS:
        arch, file = SPEC_MODELS[full]
        return SpecDetector(device, weights=weights or results / file, arch=arch, name=full)
    if full == "D2_spectttra":
        return SonicsDetector(device=device)
    raise ValueError(f"nieznany detektor: {name}")
