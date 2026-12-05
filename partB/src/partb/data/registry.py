"""Rejestr plików do pobrania: adres, sha256, rozmiar, licencja i miejsce w raw/.

Wartości pochodzą z pobrania i sprawdzenia na serwerze 4.12.2026. Pliki z Hugging Face mają
sha256 równe identyfikatorowi LFS. Lakh nie publikuje sumy kontrolnej, więc sha256 policzono
po pobraniu, a rozmiar zgadza się z nagłówkiem Content-Length.

Adres musi zaczynać się od https://. Wyjątek to pozycja z allow_insecure_http=True. Ma go tylko Lakh:
hog.ee.columbia.edu podaje plik po http, a połączenie https zrywa na uzgadnianiu TLS, sprawdzone 5.12.2026.
Integralność chroni wtedy przypięte sha256 i rozmiar, sprawdzane przed przeniesieniem pliku do raw/.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

HF_CLAMP3 = "https://huggingface.co/sander-wood/clamp3"
HF_XLMR = "https://huggingface.co/FacebookAI/xlm-roberta-base"
XLMR_REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
HF_DATTRI = "https://huggingface.co/datasets/trais-lab/dattri-benchmark"
DATTRI_BASE = f"{HF_DATTRI}/resolve/main/maestro_musictransformer"
CLAMP3_COMMIT = "9016d2b0c8d12d1aa79c2e0ab201e6822bdc83a8"
CLAMP3_C2_FILE = (
    "weights_clamp3_c2_h_size_768_t_model_FacebookAI_xlm-roberta-base_t_length_128_a_size_768"
    "_a_layers_12_a_length_128_s_size_768_s_layers_12_p_size_64_p_length_512.pth"
)
MAESTRO_DERIVED = "brak licencji na karcie HF, pochodna MAESTRO, więc CC BY-NC-SA 4.0"


@dataclass(frozen=True)
class Asset:
    """Jeden plik do pobrania. dest to ścieżka względna wobec raw/."""

    name: str
    url: str
    sha256: str
    size_bytes: int
    license: str
    license_url: str
    dest: str
    needed_for: str
    allow_insecure_http: bool = False


def _xlmr(suffix: str, filename: str, sha256: str, size_bytes: int, needed_for: str) -> Asset:
    return Asset(
        name=f"xlm_roberta_base_{suffix}",
        url=f"{HF_XLMR}/resolve/{XLMR_REVISION}/{filename}",
        sha256=sha256,
        size_bytes=size_bytes,
        license="MIT",
        license_url=HF_XLMR,
        dest=f"clamp3/xlm-roberta-base/{filename}",
        needed_for=needed_for,
    )


def _dattri(name: str, path: str, sha256: str, size_bytes: int, needed_for: str) -> Asset:
    return Asset(
        name=name,
        url=f"{DATTRI_BASE}/{path}?download=true",
        sha256=sha256,
        size_bytes=size_bytes,
        license=MAESTRO_DERIVED,
        license_url=HF_DATTRI,
        dest=f"dattri_benchmark/{path}",
        needed_for=needed_for,
    )


ASSETS: tuple[Asset, ...] = (
    Asset(
        name="lakh_clean_midi",
        url="http://hog.ee.columbia.edu/craffel/lmd/clean_midi.tar.gz",
        sha256="de1bb64cbc0cf35545a05b5c3e786aa6890cfa144edffc4b827ff41bf8c33dc5",
        size_bytes=234283029,
        license="CC BY 4.0",
        license_url="https://colinraffel.com/projects/lmd/#license",
        dest="lakh/clean_midi.tar.gz",
        needed_for="dane części B: train, val i held-out",
        # Serwer nie obsługuje https, opis w docstringu modułu. Plik sprawdza przypięte sha256.
        allow_insecure_http=True,
    ),
    Asset(
        name="clamp3_code",
        url=f"https://codeload.github.com/sanderwood/clamp3/tar.gz/{CLAMP3_COMMIT}",
        sha256="e0bca323061189908eadea24f8b50534bf9899865a778e1039c308ff91d4679c",
        size_bytes=711663,
        license="MIT",
        license_url=f"https://github.com/sanderwood/clamp3/blob/{CLAMP3_COMMIT}/LICENSE",
        dest=f"clamp3/clamp3-{CLAMP3_COMMIT}.tar.gz",
        needed_for="embeddingi CLaMP 3 i konwersja MIDI do MTF",
    ),
    Asset(
        name="clamp3_c2_weights",
        url=f"{HF_CLAMP3}/resolve/355625cc1c6f73726bbcd0eb9276ac7152d56426/{CLAMP3_C2_FILE}",
        sha256="e6fb0d139b24a1ec20836bb65bd652303d570ea9af2cddb20a1fc161421d64af",
        size_bytes=2518324732,
        license="MIT",
        license_url=HF_CLAMP3,
        dest=f"clamp3/weights/{CLAMP3_C2_FILE}",
        needed_for="embeddingi CLaMP 3 dla MIDI: checkpoint C2",
    ),
    _xlmr(
        "model_safetensors",
        "model.safetensors",
        "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb",
        1115567652,
        "CLaMP3Model ładuje XLM-R przed wczytaniem wag C2",
    ),
    _xlmr(
        "config_json",
        "config.json",
        "d66ed8cd4f2a93b358c245e50736fa389ed4f35c0bae7aad0b32abb20c62b579",
        615,
        "architektura modelu tekstowego CLaMP 3",
    ),
    _xlmr(
        "sentencepiece",
        "sentencepiece.bpe.model",
        "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
        5069051,
        "AutoTokenizer w extract_clamp3.py",
    ),
    _xlmr(
        "tokenizer_json",
        "tokenizer.json",
        "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
        9096718,
        "AutoTokenizer w extract_clamp3.py",
    ),
    _xlmr(
        "tokenizer_config",
        "tokenizer_config.json",
        "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
        25,
        "AutoTokenizer w extract_clamp3.py",
    ),
    Asset(
        name="maestro_v2_midi",
        url="https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0/maestro-v2.0.0-midi.zip",
        sha256="ec2cc9d94886c6b376db1eaa2b8ad1ce62ff9f0a28b3744782b13163295dadf3",
        size_bytes=59243107,
        license="CC BY-NC-SA 4.0",
        license_url="https://magenta.tensorflow.org/datasets/maestro",
        dest="dattri_benchmark/maestro-v2.0.0-midi.zip",
        needed_for="B0: dane treningowe benchmarku dattri",
    ),
    _dattri(
        "dattri_generated_music",
        "generated_music.zip",
        "119f81aeaf6fb915037b92260211a36942eed0865f91c0b14860802cdaeab948",
        94154,
        "B0: 178 wygenerowanych utworów testowych",
    ),
    _dattri(
        "dattri_maestro_mt_models_full",
        "maestro_musictransformer_full.zip",
        "63999749487c33464982d9811cb7d66ae52e35101b073f66d291b6f39e4a1b57",
        2446567487,
        "B0: 50 checkpointów MusicTransformer na pełnym zbiorze",
    ),
    _dattri(
        "dattri_maestro_mt_models_half",
        "maestro_musictransformer_half.zip",
        "2fdb74d09836b08af4ab5040688b13669a821dac78a58b2d7c161833ffbb6361",
        2445391057,
        "B0: 50 modeli LDS, każdy na losowej połowie zbioru",
    ),
    _dattri(
        "dattri_maestro_lds_indices",
        "lds/indices_lds.pt",
        "efcf6980c210f9e4a25a88c58b13ac96cb2c0b4ef6d55a51f02a7374a44412b5",
        1001200,
        "B0: indeksy treningowe 50 podzbiorów LDS",
    ),
    _dattri(
        "dattri_maestro_lds_targets",
        "lds/target_values_lds.pt",
        "3abce0fb92f0c0f842a0e6d91b6f054898147bae49e8ce892bcad41360ba063d",
        36814,
        "B0: wartości docelowe LDS na 178 utworach testowych",
    ),
)


def validate_assets(assets: tuple[Asset, ...]) -> None:
    """Sprawdza unikalność nazw i ścieżek, format sha256, rozmiar, bezpieczeństwo dest i schemat adresu."""
    names = [asset.name for asset in assets]
    dests = [asset.dest for asset in assets]
    if len(set(names)) != len(names) or len(set(dests)) != len(dests):
        raise ValueError("rejestr: nazwy i ścieżki dest muszą być unikalne")
    for asset in assets:
        dest = PurePosixPath(asset.dest)
        if dest.is_absolute() or ".." in dest.parts or not asset.dest:
            raise ValueError(
                f"rejestr {asset.name}: dest musi być ścieżką względną bez .., jest {asset.dest!r}"
            )
        if not SHA256_PATTERN.fullmatch(asset.sha256):
            raise ValueError(f"rejestr {asset.name}: sha256 musi mieć 64 znaki hex małymi literami")
        if asset.size_bytes <= 0:
            raise ValueError(f"rejestr {asset.name}: rozmiar musi być dodatni")
        allowed = ("https://", "http://") if asset.allow_insecure_http else ("https://",)
        if not asset.url.startswith(allowed):
            raise ValueError(
                f"rejestr {asset.name}: adres musi zaczynać się od {' albo '.join(allowed)}. "
                "http:// tylko z allow_insecure_http=True"
            )


def asset_names(assets: tuple[Asset, ...] | None = None) -> tuple[str, ...]:
    """Nazwy pozycji rejestru w kolejności rejestru."""
    return tuple(asset.name for asset in (ASSETS if assets is None else assets))


def get_asset(name: str, assets: tuple[Asset, ...] | None = None) -> Asset:
    """Pozycja rejestru po nazwie. Nieznana nazwa daje ValueError z listą dozwolonych."""
    pool = ASSETS if assets is None else assets
    for asset in pool:
        if asset.name == name:
            return asset
    raise ValueError(f"nieznany plik {name!r}. Dozwolone: {', '.join(asset_names(pool))}")


validate_assets(ASSETS)
