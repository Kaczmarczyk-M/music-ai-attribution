"""Gotowe przebiegi do analizy: manifest, model ze zgodnym sha256 i sprawdzenie rodzaju przebiegu.

read_run czyta manifest.json przebiegu i porównuje sha256 model.pt. check_same_provenance pilnuje,
żeby porównywane przebiegi miały tę samą konfigurację, dane, kod treningu i urządzenie.
check_specs sprawdza rodzaj przebiegów bramki: ziarno i liczbę usuniętych utworów.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from partb.fileio import file_sha256, read_json_object

SAME_FIELDS = ("config_hash", "data_manifest_sha256", "code_sha256", "device")


@dataclass(frozen=True)
class RunInfo:
    """Gotowy przebieg: model ze zgodnym sha256 i specyfikacja z manifestu."""

    run_id: str
    run_dir: Path
    model_sha256: str
    seed: int
    removed: tuple[int, ...]
    provenance: Mapping[str, Any]


def read_run(run_dir: Path) -> RunInfo:
    """Czyta manifest przebiegu. model.pt musi mieć sha256 z manifestu."""
    manifest = read_json_object(Path(run_dir) / "manifest.json")
    expected = manifest.get("model_sha256")
    actual = file_sha256(Path(run_dir) / "model.pt")
    if actual != expected:
        raise ValueError(f"{run_dir}: model.pt ma sha256 {actual}, a manifest model_sha256 {expected}")
    spec = manifest.get("spec")
    if not isinstance(spec, Mapping):
        raise ValueError(f"{run_dir}: manifest bez specyfikacji przebiegu")
    return RunInfo(
        run_id=str(manifest.get("run_id")),
        run_dir=Path(run_dir),
        model_sha256=actual,
        seed=int(spec["seed"]),
        removed=tuple(int(unit) for unit in spec.get("removed", [])),
        provenance={key: manifest.get(key) for key in SAME_FIELDS},
    )


def check_same_provenance(runs: Sequence[RunInfo]) -> None:
    """Wszystkie przebiegi mają tę samą konfigurację, dane, kod treningu i urządzenie."""
    first = runs[0]
    for run in runs[1:]:
        for key in SAME_FIELDS:
            if run.provenance.get(key) != first.provenance.get(key):
                raise ValueError(
                    f"{run.run_id}: {key} {run.provenance.get(key)} różni się od "
                    f"{first.run_id}: {first.provenance.get(key)}"
                )


def _expect(run: RunInfo, seed: int, n_removed: int) -> None:
    if run.seed != seed or len(run.removed) != n_removed:
        raise ValueError(
            f"{run.run_id}: ziarno {run.seed} i {len(run.removed)} usuniętych utworów, "
            f"oczekiwano ziarna {seed} i {n_removed} usuniętych"
        )


def check_specs(
    base: RunInfo,
    repeat: RunInfo,
    alt: RunInfo,
    randoms: Sequence[RunInfo],
    *,
    train_seed: int,
    seed_alt: int,
    k: int,
) -> None:
    """Każdy przebieg bramki ma specyfikację swojego rodzaju, opis w docstringu modułu."""
    if seed_alt == train_seed:
        raise ValueError(f"seed_alt {seed_alt} jest równe train.seed, s1 nie mierzy szumu ziarna")
    _expect(base, train_seed, 0)
    _expect(repeat, train_seed, 0)
    _expect(alt, seed_alt, 0)
    for run in randoms:
        _expect(run, train_seed, k)
