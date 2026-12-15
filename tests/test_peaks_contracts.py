"""K2: spójność plików contracts/peaks/<gen>.json (dawniej komórka „Contract tests” w notebooku, sekcja 2).

Sprawdza pliki, nie prawdziwość stride'ów: te potwierdzają linki w polu "source" każdego kontraktu
i test na danych w notebooku („Are the predicted peaks in the data?”).
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from x5.data import BAND, GENS, SR
from x5.signal.peaks import peaks_from_file, predicted_peaks

ROOT = Path(__file__).resolve().parents[1]

DECODERS = {  # generator: (częstotliwość wyjścia dekodera w Hz, stride'y upsamplingu); źródła w polu "source" kontraktu
    "TTM01_MusicGen": (32_000, [8, 5, 4, 4]),       # EnCodec, ×640
    "TTM02_MusicLDM": (16_000, [5, 4, 2, 2, 2]),    # HiFi-GAN, ×160
    "TTM03_AudioLDM2": (16_000, [5, 4, 2, 2, 2]),   # HiFi-GAN, ×160
    "TTM04_StableAudio": (44_100, [2, 4, 4, 8, 8]),  # Oobleck VAE, ×2048
    "TTM05_Mustango": (16_000, [5, 4, 2, 2, 2]),    # HiFi-GAN, ×160
}


def test_every_generator_covered():
    assert set(DECODERS) == set(GENS)


def test_known_f_lat():
    assert 32_000 / math.prod(DECODERS["TTM01_MusicGen"][1]) == 50.0
    assert 44_100 / math.prod(DECODERS["TTM04_StableAudio"][1]) == 21.533203125  # nie 21,5


@pytest.mark.parametrize("gen", sorted(DECODERS))
def test_contract(gen):
    f_out, strides = DECODERS[gen]
    fl = f_out / math.prod(strides)
    pk = peaks_from_file(gen)
    assert pk is not None, f"brak contracts/peaks/{gen}.json"
    assert GENS[gen]["f_lat"] == fl
    assert np.allclose(pk, fl * np.arange(1, len(pk) + 1), rtol=0, atol=1e-9), "piki nie leżą na k · f_lat"
    assert pk[-1] <= SR / 2 < pk[-1] + fl, "siatka nie kończy się przy Nyquiście"
    on, off = predicted_peaks(gen), predicted_peaks(gen, shift=0.5)
    assert len(on) and on.min() >= BAND[0] and on.max() <= BAND[1], "piki poza pasmem analizy"
    assert np.allclose(np.min(np.abs(off[:, None] - pk[None]), axis=1), fl / 2), "przesunięta siatka nie jest w połowie"


def test_files_match_generator_script():
    check = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_peaks_contracts.py"), "--check"],
                           capture_output=True, text=True)
    assert check.returncode == 0, check.stdout + check.stderr
