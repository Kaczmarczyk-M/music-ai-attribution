"""Zbiera wyniki przebiegów B0 w jeden plik results/b0/b0.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from b0.layout import LAYOUT_FILE
from b0.settings import ARIA_TABLE1

RUN_KEYS = ("run", "method", "projection", "lds_mean", "lds_sem", "lds_median", "n_test", "n_nan")


def load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    """Wyniki przebiegów z katalogu, posortowane po nazwie. Pusty katalog to błąd."""
    paths = sorted(p for p in runs_dir.glob("*.json") if p.name != LAYOUT_FILE)
    if not paths:
        raise FileNotFoundError(f"brak wyników przebiegów *.json w {runs_dir}")
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def summary_row(run: dict[str, Any]) -> dict[str, Any]:
    """Wiersz porównania z ARIA dla jednego przebiegu."""
    row = {key: run[key] for key in RUN_KEYS}
    aria = ARIA_TABLE1.get(run["method"])
    row["fixed_windows"] = run["settings"]["fixed_windows"]
    row["aria_table1"] = aria
    row["diff_vs_aria"] = None if aria is None else round(run["lds_mean"] - aria, 4)
    row["seconds_attribute"] = run["seconds_attribute"]
    row["peak_gpu_mem_gib"] = run["peak_gpu_mem_gib"]
    return row


def device_label(run: dict[str, Any]) -> str:
    """Urządzenie przebiegu: nazwa GPU albo cpu."""
    device = run.get("settings", {}).get("device", "?")
    gpu = run["versions"].get("gpu", "brak")
    return f"{device}, {gpu}" if device.startswith("cuda") else device


def build_report(runs: list[dict[str, Any]], layout_info: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    """Raport B0: tabela porównania, pełne przebiegi, wejścia z sha256, wersje i uwagi."""
    return {
        "step": "B0",
        "benchmark": "dattri 0.3.0, maestro_musictransformer, LDS, checkpoint models_full/0",
        "aria_table1": dict(ARIA_TABLE1),
        "summary": [summary_row(run) for run in runs],
        "versions": {key: value for key, value in runs[0]["versions"].items() if key != "gpu"},
        "devices": {run["run"]: device_label(run) for run in runs},
        "inputs": layout_info,
        "notes": list(notes),
        "runs": runs,
    }


def write_report(runs_dir: Path, bench: Path, out: Path, notes: list[str]) -> dict[str, Any]:
    """Czyta przebiegi i layout.json, zapisuje raport do out i go zwraca."""
    layout_path = bench / LAYOUT_FILE
    if not layout_path.is_file():
        raise FileNotFoundError(f"brak {layout_path}, uruchom najpierw prepare")
    layout_info = json.loads(layout_path.read_text(encoding="utf-8"))
    report = build_report(load_runs(runs_dir), layout_info, notes)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
