"""Pamięć podręczna wyników na plik w formacie JSONL, z której prepare wznawia pracę.

Proces główny dopisuje po jednym wierszu na wynik i od razu go wypycha na dysk.
Po awarii może zostać ucięty tylko ostatni wiersz. Odczyt go pomija, a następny zapis
najpierw obcina go do ostatniego pełnego wiersza. Uszkodzony wiersz w środku pliku to błąd.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from partb.data.fsio import canonical_json

logger = logging.getLogger(__name__)

KEY = "sha256"


def read_records(path: Path, key: str = KEY) -> dict[str, dict[str, Any]]:
    """Rekordy z pliku według pola key. Brak pliku daje pusty słownik."""
    source = Path(path)
    if not source.exists():
        return {}
    lines = source.read_text(encoding="utf-8").split("\n")
    records: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as err:
            if number == len(lines):
                logger.warning("%s: ucięty ostatni wiersz pominięty, zostanie policzony ponownie", source)
                continue
            raise ValueError(
                f"{source}:{number}: uszkodzony wiersz. Usuń plik, wyniki policzą się od nowa"
            ) from err
        if not isinstance(record, dict) or key not in record:
            raise ValueError(f"{source}:{number}: wiersz bez pola {key}")
        records[record[key]] = record
    return records


def _drop_partial_tail(path: Path) -> None:
    """Obcina plik do ostatniego pełnego wiersza, jeśli nie kończy się znakiem nowej linii."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    keep = data.rfind(b"\n") + 1
    with path.open("r+b") as handle:
        handle.truncate(keep)


def append_records(path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Dopisuje rekordy po kolei. Każdy wiersz trafia na dysk, zanim przyjdzie następny wynik."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    _drop_partial_tail(target)
    written = 0
    with target.open("a", encoding="utf-8") as handle:
        try:
            for record in records:
                handle.write(canonical_json(dict(record)) + "\n")
                handle.flush()
                written += 1
        finally:
            handle.flush()
            os.fsync(handle.fileno())
    return written
