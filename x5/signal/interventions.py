"""K3 (Osoba 1): audio interventions for Part A, Explanation (A1), behind one function.

    from x5.signal.interventions import apply
    y, sr_y = apply("notch", x, sr, freqs=peaks)               # peak notch; the shifted grid gives the control notch
    y, sr_y = apply("transcode", x, sr, codec="mp3", kbps=64)  # mp3, aac, opus
    y, sr_y = apply("speed", x, sr, factor=0.9)
    y, sr_y = apply("wav16", x, sr)                            # re-encoding alone: 16-bit WAV round-trip
    y, sr_y = apply("gain", x, sr, db=-6.0)

Every intervention takes mono audio and returns (audio float32, sr). The rate can change (Opus decodes at 48 kHz),
so pass the returned sr on to the detector, which resamples (x5.data.to_sr). The length is kept, except for speed.
Tests: python tests/test_interventions.py (the codecs need ffmpeg on the PATH).
"""
import io
import subprocess

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import median_filter

from ..data import to_sr

NOTCH_HZ = 1.0     # half-width of the flattened region around each frequency (a cosine taper covers another NOTCH_HZ)
FLOOR_HZ = 15.0    # median window that defines the local background a peak is lowered to
CODEC_KBPS = 64
CODECS = {"mp3": ["-c:a", "libmp3lame", "-f", "mp3"], "aac": ["-c:a", "aac", "-f", "adts"],
          "opus": ["-c:a", "libopus", "-f", "ogg"]}


def notch(x, sr, freqs, half=NOTCH_HZ, floor_hz=FLOOR_HZ):
    """Flattens peaks in the spectrum of the whole clip (10 s → 0.1 Hz per bin). Within ±half Hz of each frequency the
    magnitude is lowered to the local background (median over floor_hz), the phase is kept. Flattening rather than
    zeroing avoids deep holes that would themselves change the fakeprint and remove energy of the music."""
    if len(freqs) == 0:
        raise ValueError("notch: no frequencies given")
    x = np.asarray(x, np.float64)
    Xf, f = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / sr)
    mag = np.abs(Xf)
    floor = median_filter(mag, size=int(floor_hz / (f[1] - f[0])) | 1, mode="nearest")
    pk = np.sort(np.asarray(freqs))
    i = np.clip(np.searchsorted(pk, f), 1, len(pk) - 1)
    d = np.minimum(np.abs(f - pk[i - 1]), np.abs(f - pk[i]))  # distance to the nearest peak
    w = np.where(d < half, 1.0, np.where(d < 2 * half, 0.5 + 0.5 * np.cos(np.pi * (d - half) / half), 0.0))
    new = mag * (1 - w) + np.minimum(mag, floor) * w          # only lowers, never raises
    return np.fft.irfft(Xf * new / (mag + 1e-12), n=len(x)).astype(np.float32), sr


def _ffmpeg(args, data):
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", *args, "pipe:1"],
                          input=data, capture_output=True, check=True).stdout


def transcode(x, sr, codec, kbps=CODEC_KBPS):
    """Encode and decode with ffmpeg. Returns the decoded rate (Opus decodes at 48 kHz). The codec delay is found by
    cross-correlation and removed, so that the detector window shows the same audio as before."""
    wav = io.BytesIO()
    sf.write(wav, x, sr, format="WAV", subtype="FLOAT")
    y, sr_y = sf.read(io.BytesIO(_ffmpeg(["-f", "wav"], _ffmpeg(["-b:a", f"{kbps}k", *CODECS[codec]], wav.getvalue()))),
                      dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    ref, cmp_ = np.asarray(x[:sr], np.float64), to_sr(y, sr_y, sr)[:sr + sr // 4].astype(np.float64)
    lag = int(np.argmax(signal.correlate(cmp_, ref, mode="valid", method="fft")))   # 0–0.25 s
    n = int(round(len(x) / sr * sr_y))
    y = y[int(round(lag / sr * sr_y)):][:n]
    return np.pad(y, (0, n - len(y))).astype(np.float32), sr_y


def speed(x, sr, factor):
    """Playback at ×factor, like tape (tempo and pitch): the peaks move to f · factor."""
    import librosa
    return librosa.resample(np.asarray(x, np.float32), orig_sr=int(round(sr * factor)), target_sr=sr), sr


def wav16(x, sr):
    """Write to a 16-bit WAV and read it back: re-encoding alone, without any filter."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, np.float32), sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return sf.read(buf, dtype="float32")[0], sr


def gain(x, sr, db):
    """Volume change by `db` decibels, in floating point (no clipping)."""
    return (np.asarray(x, np.float32) * np.float32(10 ** (db / 20))).astype(np.float32), sr


INTERVENTIONS = {"notch": notch, "transcode": transcode, "speed": speed, "wav16": wav16, "gain": gain}


def apply(name, audio, sr, **params):
    """Runs the intervention `name` on mono `audio` at rate `sr` and returns (audio float32, sr)."""
    if name not in INTERVENTIONS:
        raise ValueError(f"unknown intervention {name!r}; available: {', '.join(INTERVENTIONS)}")
    if np.ndim(audio) != 1:
        raise ValueError(f"expected mono audio (1-D), got shape {np.shape(audio)}")
    return INTERVENTIONS[name](audio, sr, **params)
