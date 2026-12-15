"""Cache okien D1 i fakeprintów, w których fake'i przeszły przez kodek YouTube (x5.codec).

    X5_DATA_ROOT=<FakeMusicCaps> python -m x5.a1 codec-cache [--jobs 8]

Wiersze real są skopiowane bez zmian z istniejących cache (już przeszły przez YouTube). Wiersze fake to
x5.codec.youtube_like całego 10-sekundowego klipu, a potem to samo co w cache bazowym: okno d1_window i fakeprint.
Kodek działa na całym klipie, więc okno 5 s nie ma artefaktów brzegowych kodera.
Zapisuje results/osoba2/*_yt.npy (poza gitem) i results/experiments/codec_cache.json.
"""
import argparse
import hashlib
import time

import numpy as np
from joblib import Parallel, delayed

from ..codec import CODEC_OF_SR, KBPS, native_sr_by_caption, youtube_like
from ..data import load_audio
from ..detectors import d1_window
from ..signal.fakeprint import FP_FREQS, fakeprint
from .common import AUDIO_CACHE, AUDIO_CACHE_YT, FP_CACHE, FP_CACHE_YT, Clips, rel, require_ffmpeg, save


def _one(i, path, native_sr):
    y = youtube_like(load_audio(path)[0], native_sr)
    return i, d1_window(y), fakeprint(y)


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="tylko pierwsze N klipów fake (test działania)")
    a = ap.parse_args(argv)

    ffmpeg = require_ffmpeg()
    clips = Clips(with_real_sr=True)
    meta = clips.meta
    A0, X0 = np.load(AUDIO_CACHE, mmap_mode="r"), np.load(FP_CACHE, mmap_mode="r")
    assert A0.shape[0] == X0.shape[0] == len(meta), "cache bazowe nie pasują do tabeli klipów"
    assert X0.shape[1] == len(FP_FREQS)

    sr_of = native_sr_by_caption(meta)
    fake = np.flatnonzero(clips.cls != "real")[: a.limit]
    A = np.lib.format.open_memmap(AUDIO_CACHE_YT, mode="w+", dtype=np.float32, shape=A0.shape)
    X = np.lib.format.open_memmap(FP_CACHE_YT, mode="w+", dtype=np.float32, shape=X0.shape)
    real = np.flatnonzero(clips.cls == "real")
    A[real], X[real] = A0[real], X0[real]

    t0, done = time.time(), 0
    jobs = (delayed(_one)(i, meta.path[i], sr_of[meta.caption_id[i]]) for i in fake)
    for i, w, fp in Parallel(n_jobs=a.jobs, return_as="generator_unordered", batch_size=16)(jobs):
        A[i], X[i] = w, fp
        done += 1
        if done % 2000 == 0:
            el = time.time() - t0
            print(f"{done}/{len(fake)} klipów fake, {el / 60:.1f} min, zostało ~{el / done * (len(fake) - done) / 60:.0f} min")
    A.flush()
    X.flush()
    elapsed = time.time() - t0

    srs = np.array([sr_of[c] for c in clips.cap[fake]])
    real_srs = meta.sr_native[real].astype(int).to_numpy()
    has_real = np.isin(clips.cap[fake], clips.cap[real])
    save("codec_cache", dict(
        n_fake=int(len(fake)), seconds=round(elapsed),
        fake_by_native_sr={int(s): int((srs == s).sum()) for s in CODEC_OF_SR},
        real_by_native_sr={int(s): int((real_srs == s).sum()) for s in CODEC_OF_SR},
        fake_with_real_caption=float(has_real.mean()),
        files={rel(p): sha256(p) for p in (AUDIO_CACHE_YT, FP_CACHE_YT)} if a.limit is None else "test run",
    ), codec={str(k): v for k, v in CODEC_OF_SR.items()}, kbps=KBPS, ffmpeg=ffmpeg,
        base_caches=[rel(AUDIO_CACHE), rel(FP_CACHE)], limit=a.limit)
