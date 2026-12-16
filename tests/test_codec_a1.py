import numpy as np
import pandas as pd
import pytest

from tests.conftest import needs_ffmpeg
from x5.a1.__main__ import COMMANDS, main
from x5.a1.interventions import NOTCHES, jobs_for
from x5.a1.notch_did import notch_rows, outcome
from x5.codec import CODEC_OF_SR, native_sr_by_caption, youtube_like
from x5.data import GENS, SR


@needs_ffmpeg
@pytest.mark.parametrize("native_sr", sorted(CODEC_OF_SR))
def test_youtube_like_keeps_length_and_content(native_sr):
    t = np.arange(4 * SR) / SR
    r = np.random.default_rng(0)
    # obwiednia i szum: sam sinus jest okresowy, więc wyrównanie opóźnienia kodeka byłoby niejednoznaczne
    x = (0.3 * np.sin(2 * np.pi * 440 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
         + 0.02 * r.standard_normal(len(t))).astype(np.float32)
    y = youtube_like(x, native_sr)
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.mean((y - x) ** 2) / np.mean(x**2) < 0.02


def test_youtube_like_rejects_unknown_rate():
    with pytest.raises(ValueError):
        youtube_like(np.zeros(SR, np.float32), 32_000)


def test_native_sr_by_caption():
    meta = pd.DataFrame(dict(cls=["real", "real", "TTM01_MusicGen", "TTM01_MusicGen", "TTM01_MusicGen"],
                             caption_id=["a", "b", "a", "b", "c"],
                             sr_native=[44_100, 48_000, np.nan, np.nan, np.nan]))
    sr = native_sr_by_caption(meta)
    assert sr["a"] == 44_100 and sr["b"] == 48_000 and sr["c"] in CODEC_OF_SR
    assert native_sr_by_caption(meta.iloc[::-1]) == sr          # nie zależy od kolejności wierszy


def test_native_sr_needs_real_rates():
    meta = pd.DataFrame(dict(cls=["real"], caption_id=["a"], sr_native=[np.nan]))
    with pytest.raises(ValueError):
        native_sr_by_caption(meta)


def test_jobs_real_get_every_grid():
    real = jobs_for("real")
    assert {g for k, g in real if k in NOTCHES} == set(GENS)
    assert len([1 for k, _ in real if k not in NOTCHES]) == 6
    fake = jobs_for("TTM01_MusicGen")
    assert {g for _, g in fake} == {"TTM01_MusicGen"} and len(fake) == 8


def test_notch_did_subtracts_real_control():
    rows = []
    for c, base in (("TTM01_MusicGen", 10.0), ("real", 4.0)):
        for k in range(20):
            for interv, d in (("notch_peaks", base + 0.1 * k), ("notch_shifted", 0.0)):
                rows.append(dict(detector="D0_logistic", input="clean", gen=c, grid="TTM01_MusicGen",
                                 caption_id=f"c{k}", interv=interv, dlogit=d, logit0=2.0 * k, flip=False))
    r = notch_rows(pd.DataFrame(rows))[0]
    assert np.isclose(r["did"][0], 6.0) and r["did"][1] < 6.0 < r["did"][2] + 1e-9
    assert r["clip_scale"] == 12.0                                 # mediana |2a − 2b| dla a, b z 0..19
    assert r["peaks_matter"] and not r["beyond_clip_scale"]


def test_outcome_table():
    assert outcome(True, True, False) == "uses the peaks, and the map shows it"
    assert outcome(False, True, False) == "uses the peaks, the map hides it"
    assert outcome(True, False, False) == "the map shows a correlate, not the cause"
    assert outcome(False, False, True) == "uses another frequency-dependent feature"


def test_cli_help(capsys):
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in COMMANDS)
    assert main(["nope"]) == 2


def test_a1_rejects_other_ffmpeg_version(monkeypatch):
    from x5.a1 import common
    monkeypatch.setattr(common, "ffmpeg_version", lambda: f"ffmpeg version {common.FFMPEG}")
    assert common.require_ffmpeg().endswith(common.FFMPEG)
    monkeypatch.setattr(common, "ffmpeg_version", lambda: "ffmpeg version 7.1.1")
    with pytest.raises(RuntimeError, match="7.1.1"):
        common.require_ffmpeg()
