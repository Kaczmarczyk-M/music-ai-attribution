"""Katalog benchmarku w układzie, którego oczekuje dattri.benchmark.load.load_benchmark.

load_benchmark pobiera pliki z sieci, gdy brakuje katalogu benchmark/maestro_musictransformer.
create_maestro_datasets pobiera MAESTRO, gdy brakuje katalogu przetworzonych danych, i plik
generated_music.zip, gdy go nie ma. Ten moduł buduje cały układ z lokalnych kopii, więc żadne
pobieranie nie rusza. Do GradDot i GradCos wystarczy checkpoint 0 z models_full, tak jak
w experiments/benchmark_result_mt.py. Katalog models_half zostaje pusty.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from b0.settings import BENCH_IDENTIFIER

LOG = logging.getLogger(__name__)

RAW_FILES = (
    "maestro-v2.0.0-midi.zip",
    "maestro_musictransformer_full.zip",
    "generated_music.zip",
    "lds/indices_lds.pt",
    "lds/target_values_lds.pt",
)
CHECKPOINT_MEMBERS = ("0/model_weights_0.pt", "0/indices.txt")
LAYOUT_FILE = "layout.json"


@dataclass(frozen=True)
class BenchPaths:
    """Ścieżki w katalogu benchmarku, który przekazujemy do load_benchmark jako download_path."""

    root: Path

    @property
    def benchmark(self) -> Path:
        """Katalog benchmark/maestro_musictransformer."""
        return self.root / "benchmark" / BENCH_IDENTIFIER

    @property
    def models_full(self) -> Path:
        """Checkpointy trenowane na pełnym zbiorze."""
        return self.benchmark / "models_full"

    @property
    def models_half(self) -> Path:
        """Checkpointy z połowy zbioru. Tu pusty katalog."""
        return self.benchmark / "models_half"

    @property
    def lds(self) -> Path:
        """Indeksy podzbiorów i wartości docelowe LDS."""
        return self.benchmark / "lds"

    @property
    def dataset(self) -> Path:
        """Katalog danych, który load_benchmark podaje do create_maestro_datasets."""
        return self.root / "dataset"

    @property
    def processed(self) -> Path:
        """MAESTRO po preprocessingu dattri."""
        return self.dataset / "maestro-v2.0.0-processed"

    @property
    def generated(self) -> Path:
        """Wygenerowane utwory, zbiór testowy benchmarku."""
        return self.dataset / "generated_music"


def check_member(name: str) -> None:
    """Odrzuca nazwę w archiwum, która wychodzi poza katalog docelowy."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or name.startswith("\\"):
        raise ValueError(f"niebezpieczna nazwa w archiwum: {name!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract(archive: Path, dest: Path, members: tuple[str, ...] | None = None) -> None:
    """Rozpakowuje wybrane albo wszystkie pliki przez katalog tymczasowy i jedną zmianę nazwy."""
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zf:
        names = list(members) if members is not None else [i.filename for i in zf.infolist()]
        for name in names:
            check_member(name)
            zf.extract(name, tmp)
    tmp.rename(dest)


def _prepare_models(raw: Path, paths: BenchPaths) -> None:
    if not paths.models_full.exists():
        _extract(raw / "maestro_musictransformer_full.zip", paths.models_full, CHECKPOINT_MEMBERS)
    paths.models_half.mkdir(parents=True, exist_ok=True)
    paths.lds.mkdir(parents=True, exist_ok=True)
    for name in ("indices_lds.pt", "target_values_lds.pt"):
        if not (paths.lds / name).exists():
            shutil.copyfile(raw / "lds" / name, paths.lds / name)


def _prepare_generated(raw: Path, paths: BenchPaths) -> None:
    paths.dataset.mkdir(parents=True, exist_ok=True)
    if not (paths.dataset / "generated_music.zip").exists():
        shutil.copyfile(raw / "generated_music.zip", paths.dataset / "generated_music.zip")
    if not paths.generated.exists():
        _extract(raw / "generated_music.zip", paths.generated)


def _prepare_maestro(raw: Path, paths: BenchPaths) -> None:
    """Rozpakowanie MAESTRO v2 i preprocessing funkcją prep_maestro_midi z dattri."""
    from dattri.benchmark.models.MusicTransformer.dataset.preprocess_midi import prep_maestro_midi

    if paths.processed.exists():
        return
    unzip_dir = paths.dataset / "maestro-v2.0.0"
    if not unzip_dir.exists():
        _extract(raw / "maestro-v2.0.0-midi.zip", paths.dataset / "maestro-unzip")
        (paths.dataset / "maestro-unzip" / "maestro-v2.0.0").rename(unzip_dir)
        shutil.rmtree(paths.dataset / "maestro-unzip")
    tmp = paths.processed.with_name(paths.processed.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    LOG.info("preprocessing MAESTRO do %s", tmp)
    if not prep_maestro_midi(str(unzip_dir), str(tmp)):
        raise RuntimeError(f"prep_maestro_midi z dattri nie przetworzył {unzip_dir}")
    tmp.rename(paths.processed)


def prepare(raw: Path, bench: Path) -> dict[str, Any]:
    """Buduje układ benchmarku w bench z plików w raw i zwraca opis z sha256 wejść."""
    paths = BenchPaths(bench)
    info_path = bench / LAYOUT_FILE
    if info_path.exists():
        check_ready(bench)
        return json.loads(info_path.read_text(encoding="utf-8"))
    missing = [name for name in RAW_FILES if not (raw / name).is_file()]
    if missing:
        raise FileNotFoundError(f"brak plików wejściowych w {raw}: {missing}")
    bench.mkdir(parents=True, exist_ok=True)
    _prepare_models(raw, paths)
    _prepare_generated(raw, paths)
    _prepare_maestro(raw, paths)
    info = {
        "raw_dir": str(raw),
        "checkpoint": str(paths.models_full / "0" / "model_weights_0.pt"),
        "sha256": {name: _sha256(raw / name) for name in RAW_FILES},
        "checkpoint_sha256": _sha256(paths.models_full / "0" / "model_weights_0.pt"),
    }
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    check_ready(bench)
    return info


def check_ready(bench: Path) -> None:
    """Sprawdza, że load_benchmark niczego nie pobierze. Inaczej błąd z poleceniem prepare."""
    paths = BenchPaths(bench)
    needed = (
        paths.models_full / "0" / "model_weights_0.pt",
        paths.models_half,
        paths.lds / "indices_lds.pt",
        paths.lds / "target_values_lds.pt",
        paths.processed / "train",
        paths.generated,
        paths.dataset / "generated_music.zip",
    )
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError(f"niepełny katalog benchmarku, uruchom najpierw prepare. Brak: {missing}")
