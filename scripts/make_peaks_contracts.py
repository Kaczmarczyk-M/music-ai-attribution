"""K2 (Osoba 1): kontrakty pików contracts/peaks/<gen>.json dla 5 generatorów FakeMusicCaps.

    python scripts/make_peaks_contracts.py            # zapis do contracts/peaks/
    python scripts/make_peaks_contracts.py --check    # tylko sprawdzenie, czy pliki w repo są aktualne

f_lat = f_out / ∏ stride dekodera; piki dekonwolucji leżą na k · f_lat [Fourier25 §3].
FakeMusicCaps ma 16 kHz, więc piki zapisujemy do Nyquista (8 kHz). Pasmo analizy (np. 1–7 kHz) wybiera czytający.
Format pliku: f_lat_hz, source (lista {what, url}; linki z przypiętym commitem), peaks (lista {freq_hz}).
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "contracts" / "peaks"
NYQUIST_HZ = 16_000 / 2   # FakeMusicCaps: wszystkie klipy resamplowane do 16 kHz

FMC = "https://github.com/polimi-ispl/FakeMusicCaps/blob/cd80fa3363c761f6b129c0a7a7a57257d75f11c5/data_generation"
HIFIGAN = "vocoder HiFi-GAN: upsample_rates [5,4,2,2,2], sampling_rate 16000 → f_lat = 16000/160"

GENERATORS = {
    "TTM01_MusicGen": dict(f_out=32_000, strides=[8, 5, 4, 4], source=[
        ("MusicGen medium: dekoder EnCodec 32 kHz, upsampling_ratios [8,5,4,4] → f_lat = 32000/640",
         "https://huggingface.co/facebook/musicgen-medium/blob/d3bd7b00761b78ad7a8a05145ee31e7832e9916c/config.json#L73-L97"),
        ("FakeMusicCaps generuje z facebook/musicgen-medium (transformers), potem resampling 32 → 16 kHz",
         f"{FMC}/MusicGenFakeMusicCaps.py#L22"),
    ]),
    "TTM02_MusicLDM": dict(f_out=16_000, strides=[5, 4, 2, 2, 2], source=[
        (HIFIGAN,
         "https://huggingface.co/ucsd-reach/musicldm/blob/b8135e32e6b85e752c513d2e2ad44269e46024f7/vocoder/config.json#L32-L49"),
        ("FakeMusicCaps generuje z ucsd-reach/musicldm (diffusers MusicLDMPipeline)",
         f"{FMC}/MusicLDM_FakeMusicCaps.py#L23-L24"),
    ]),
    "TTM03_AudioLDM2": dict(f_out=16_000, strides=[5, 4, 2, 2, 2], source=[
        (HIFIGAN,
         "https://huggingface.co/cvssp/audioldm2-music/blob/0019cb0bd4d314accff72aee1c3abd6f22929ba5/vocoder/config.json#L32-L49"),
        ("FakeMusicCaps generuje z cvssp/audioldm2-music (diffusers AudioLDM2Pipeline)",
         f"{FMC}/AudioLDM2_FakeMusicCaps.py#L27-L28"),
    ]),
    "TTM04_StableAudio": dict(f_out=44_100, strides=[2, 4, 4, 8, 8], source=[
        ("Stable Audio Open §2.1: dekoder VAE = 5 bloków z transponowanymi konwolucjami ze stride, latent 21,5 Hz przy 44,1 kHz",
         "https://arxiv.org/html/2407.14358v2#S2.SS1"),
        ("VAE Oobleck Stability: strides [2,4,4,8,8], downsampling_ratio 2048, sample_rate 44100 → f_lat = 44100/2048 "
         "(vae/config.json checkpointu jest za bramką HF)",
         "https://github.com/Stability-AI/stable-audio-tools/blob/3241adba4fc2a85cf5b29d9eb68d42f40a28e820/"
         "stable_audio_tools/configs/model_configs/autoencoders/stable_audio_2_0_vae.json#L4-L34"),
        ("FakeMusicCaps generuje z stabilityai/stable-audio-open-1.0 (diffusers StableAudioPipeline), "
         "potem resampling 44,1 → 16 kHz",
         f"{FMC}/StableAudioOpen_FakeMusicCaps.py#L28"),
    ]),
    "TTM05_Mustango": dict(f_out=16_000, strides=[5, 4, 2, 2, 2], source=[
        (HIFIGAN,
         "https://github.com/AMAAI-Lab/mustango/blob/22348841584467cae584b0e7864327b379925e01/audioldm/hifigan/utilities.py#L9-L29"),
        ("inferencja: latent → mel → vocoder → fala",
         "https://github.com/AMAAI-Lab/mustango/blob/22348841584467cae584b0e7864327b379925e01/mustango.py#L201-L202"),
        ("FakeMusicCaps generuje z declare-lab/mustango",
         f"{FMC}/Mustango_FakeMusicCaps.py#L25"),
    ]),
}


def f_lat(gen):
    g = GENERATORS[gen]
    return g["f_out"] / math.prod(g["strides"])


def peaks(gen, f_max=NYQUIST_HZ):
    """k · f_lat dla k = 1, 2, … do f_max włącznie."""
    fl = f_lat(gen)
    return [k * fl for k in range(1, math.floor(f_max / fl) + 1)]


def render(gen):
    """Treść pliku: JSON z wcięciem 2, a piki po jednym w linii (czytelny diff)."""
    head = json.dumps({"f_lat_hz": f_lat(gen),
                       "source": [{"what": w, "url": u} for w, u in GENERATORS[gen]["source"]]},
                      ensure_ascii=False, indent=2)
    rows = ",\n".join(f'    {{"freq_hz": {json.dumps(p)}}}' for p in peaks(gen))
    return head[:-2] + ',\n  "peaks": [\n' + rows + "\n  ]\n}\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="nie zapisuje; kod wyjścia 1, gdy plik różni się od wygenerowanego")
    args = ap.parse_args()

    stale = []
    for gen in GENERATORS:
        path, text = args.out / f"{gen}.json", render(gen)
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(path)
            continue
        args.out.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"{path}: f_lat = {f_lat(gen)} Hz, {len(peaks(gen))} pików")
    if stale:
        print("Nieaktualne kontrakty K2:", *stale, sep="\n  ")
        sys.exit(1)
    if args.check:
        print("Kontrakty K2 aktualne.")


if __name__ == "__main__":
    main()
