"""Ścieżki części B.

Domyślnie wszystko leży w katalogu partB/. Zmienne środowiskowe PARTB_DATA_DIR i PARTB_RUNS_DIR
przenoszą dane i przebiegi gdzie indziej, np. na większy dysk.
"""

import os
from pathlib import Path

PARTB_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PARTB_ROOT / "configs"


def data_dir() -> Path:
    """Katalog danych: raw, interim i processed."""
    return Path(os.environ.get("PARTB_DATA_DIR", PARTB_ROOT / "data")).resolve()


def raw_dir() -> Path:
    """Pobrane pliki. Po weryfikacji sumy są tylko do odczytu."""
    return data_dir() / "raw"


def interim_dir() -> Path:
    """Pliki pośrednie, np. rozpakowane archiwum. Można je odtworzyć z raw."""
    return data_dir() / "interim"


def processed_dir() -> Path:
    """Gotowe tokeny, lista utworów i manifest z hashami."""
    return data_dir() / "processed"


def results_dir() -> Path:
    """Wyniki analiz w repozytorium: b1, b2, b3 i gate."""
    return PARTB_ROOT / "results"


def runs_dir() -> Path:
    """Przebiegi treningowe: jeden podkatalog na przebieg."""
    return Path(os.environ.get("PARTB_RUNS_DIR", PARTB_ROOT / "runs")).resolve()
