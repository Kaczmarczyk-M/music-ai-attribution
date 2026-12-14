"""Gotowy przebieg: manifest.json i model.pt o sha256 z manifestu.

Każdy odczyt gotowego przebiegu idzie przez verified_manifest. Generowanie, log p, GradCos i analizy
nie użyją więc modelu, który nie zgadza się z manifestem. Kolejka pyta model_matches, bo przerwany
przebieg to dla niej zwykły stan, a nie błąd. Moduł nie importuje torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from partb import paths
from partb.fileio import file_sha256, read_json_object


def run_dir_from_arg(run: str | Path) -> Path:
    """Katalog przebiegu z opcji --run. Napis z / albo ścieżka bezwzględna to ścieżka, inaczej run_id."""
    text = str(run)
    return Path(text) if ("/" in text or Path(text).is_absolute()) else paths.runs_dir() / text


def model_matches(run_dir: Path, manifest: Mapping[str, Any]) -> bool:
    """True, gdy model.pt przebiegu istnieje i ma sha256 z pola model_sha256 manifestu."""
    model_path = Path(run_dir) / "model.pt"
    return model_path.is_file() and file_sha256(model_path) == manifest.get("model_sha256")


def verified_manifest(run_dir: Path) -> dict[str, Any]:
    """Manifest ukończonego przebiegu, którego model.pt ma sha256 z manifestu.

    Brak manifest.json to FileNotFoundError. Brak model.pt albo inny sha256 to ValueError.
    """
    manifest_path = Path(run_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{run_dir}: brak manifest.json, przebieg nie jest ukończony")
    manifest = read_json_object(manifest_path)
    if not model_matches(run_dir, manifest):
        raise ValueError(
            f"{Path(run_dir) / 'model.pt'}: brak pliku albo sha256 inny niż model_sha256 "
            f"{manifest.get('model_sha256')} z manifestu, przebieg jest uszkodzony"
        )
    return manifest
