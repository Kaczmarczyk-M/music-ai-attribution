"""Przekodowanie klipów fake tak, jak przeszły przez YouTube klipy real (kontrola skrótu przez kodek, A1).

Klipy real z MusicCaps pobrano z YouTube: 44,1 kHz to strumień AAC (itag 140, 128 kbps), 48 kHz to Opus
(itag 251, ok. 130 kbps VBR). Klipy fake to czyste WAV-y 16 kHz. Detektor może więc odróżniać klasy po śladach
kodeka zamiast po pikach dekodera. Tutaj każdy fake przechodzi tę samą drogę co real:

    16 kHz → resampling do natywnej Fs → koder (AAC albo Opus, 128 kbps) → dekoder → resampling do 16 kHz

Natywna Fs fake'a to Fs klipu real o tym samym caption_id (ytid), więc w obrębie jednego opisu real i fake mają ten sam
kodek. Opisy bez klipu real dostają Fs losowaną z hasha caption_id z proporcją jak wśród real.

    from x5.codec import youtube_like, native_sr_by_caption
    y = youtube_like(x, native_sr=48_000)     # x: mono 16 kHz → mono 16 kHz po Opusie
"""
import hashlib

import numpy as np

from .data import SR, to_sr
from .signal.interventions import transcode

KBPS = 128
CODEC_OF_SR = {44_100: "aac", 48_000: "opus"}   # YouTube: itag 140 (AAC 44,1 kHz), itag 251 (Opus 48 kHz)


def youtube_like(x, native_sr, sr=SR, kbps=KBPS):
    """Mono `x` w Fs `sr` → to samo nagranie po kodeku YouTube dla `native_sr`, z powrotem w Fs `sr`. Długość zostaje."""
    if native_sr not in CODEC_OF_SR:
        raise ValueError(f"nieznana natywna Fs {native_sr}; dozwolone: {sorted(CODEC_OF_SR)}")
    up = to_sr(np.asarray(x, np.float32), sr, native_sr)
    y, sr_y = transcode(up, native_sr, codec=CODEC_OF_SR[native_sr], kbps=kbps)
    y = to_sr(y, sr_y, sr)
    n = len(x)
    return np.pad(y[:n], (0, max(0, n - len(y)))).astype(np.float32)


def _hash_unit(text):
    """Liczba z [0, 1) z hasha md5 tekstu: stała między uruchomieniami i maszynami."""
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16) / 16**8


def native_sr_by_caption(meta):
    """caption_id → natywna Fs dla wszystkich opisów w meta (kolumny cls, caption_id, sr_native dla wierszy real).

    Opis z klipem real bierze jego Fs. Pozostałe opisy: 48 kHz z prawdopodobieństwem równym udziałowi 48 kHz wśród real,
    rozstrzygane hashem caption_id (bez generatora liczb losowych, więc wynik nie zależy od kolejności wierszy)."""
    real = meta[meta.cls == "real"]
    if real.sr_native.isna().any():
        raise ValueError("brak sr_native dla części klipów real")
    known = real.drop_duplicates("caption_id").set_index("caption_id").sr_native.astype(int).to_dict()
    p48 = float((real.sr_native == 48_000).mean())
    out = {}
    for cap in meta.caption_id.unique():
        out[cap] = known.get(cap, 48_000 if _hash_unit(cap) < p48 else 44_100)
    return out
