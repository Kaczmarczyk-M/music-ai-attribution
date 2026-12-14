"""Wspólne fixture'y testów części A: mały syntetyczny FakeMusicCaps i sieci na CPU."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from x5.data import CLASSES, GENS, SR, split_of  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg nie jest w PATH")


def caption_ids(n_per_split=(8, 3, 4)):
    """Opisy dobrane tak, żeby podział z hasha dał co najmniej n train, val i test."""
    want, got, k = dict(zip(("train", "val", "test"), n_per_split)), [], 0
    count = dict.fromkeys(want, 0)
    while any(count[s] < want[s] for s in want):
        cap = f"cap{k:04d}"
        s = split_of(cap)
        if count[s] < want[s]:
            got.append(cap)
            count[s] += 1
        k += 1
    return got


def fake_clip(gen, seed, seconds=8.0):
    """Szum muzykopodobny + grzebień słabych tonów na k·f_lat generatora (sztuczne piki dekodera)."""
    r = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = 0.05 * r.standard_normal(len(t))
    f_lat = GENS[gen]["f_lat"]
    for f in np.arange(f_lat, 7_000, f_lat):
        x += 0.002 * np.sin(2 * np.pi * f * t + r.uniform(0, 2 * np.pi))
    return x.astype(np.float32)


def real_clip(seed, seconds=8.0):
    return (0.05 * np.random.default_rng(seed).standard_normal(int(seconds * SR))).astype(np.float32)


@pytest.fixture(scope="session")
def tiny_fmc(tmp_path_factory):
    """Katalog <klasa>/<caption_id>.wav: te same opisy w każdej klasie, jak w FakeMusicCaps."""
    root = tmp_path_factory.mktemp("FakeMusicCaps")
    caps = caption_ids()
    for ci, c in enumerate(CLASSES):
        (root / c).mkdir()
        for k, cap in enumerate(caps):
            x = real_clip(1000 * ci + k) if c == "real" else fake_clip(c, 1000 * ci + k)
            sf.write(root / c / f"{cap}.wav", x, SR, subtype="FLOAT")
    return root
