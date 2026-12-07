"""Pomocnicze funkcje testów core.

Dane syntetyczne trzymają się kontraktu processed. Nic tu nie importuje partb.data.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from partb.config import Config

UNITS_COLUMNS = (
    "unit_id",
    "split",
    "row",
    "group_id",
    "artist",
    "title",
    "source_relpath",
    "source_sha256",
    "n_tokens_full",
)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
FIRST_TOKEN = 3
DEFAULT_UNITS = (("train", 8), ("val", 2), ("heldout", 2))


@dataclass(frozen=True)
class PartbEnv:
    """Katalogi danych i przebiegów ustawione przez fixture partb_env."""

    data_dir: Path
    runs_dir: Path

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


@dataclass(frozen=True)
class SyntheticProcessed:
    """Opis danych zapisanych przez write_processed."""

    directory: Path
    tokens: Mapping[str, np.ndarray]
    unit_ids: Mapping[str, tuple[int, ...]]
    vocab_size: int
    n_tokens: int


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unit_row(unit_id: int, split: str, row: int, n_tokens: int) -> dict[str, Any]:
    return {
        "unit_id": unit_id,
        "split": split,
        "row": row,
        "group_id": f"g{unit_id}",
        "artist": f"Artist {unit_id}",
        "title": f"Title, part {row}",
        "source_relpath": f"Artist {unit_id}/song_{row}.mid",
        "source_sha256": hashlib.sha256(str(unit_id).encode()).hexdigest(),
        "n_tokens_full": n_tokens + 10 * row,
    }


def write_manifest(directory: Path, names: tuple[str, ...]) -> None:
    """Manifest w formacie {"files": {nazwa: {"sha256": ...}}} plus pola opisowe."""
    manifest = {
        "files": {name: {"sha256": sha256_of(directory / name)} for name in names},
        "config": {"source": "synthetic"},
        "counts": {},
        "git_commit": None,
        "versions": {"numpy": np.__version__},
        "created_utc": "2026-12-04T00:00:00Z",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def write_processed(
    directory: Path,
    *,
    units: tuple[tuple[str, int], ...] = DEFAULT_UNITS,
    n_tokens: int = 32,
    vocab_size: int = 40,
    seed: int = 0,
) -> SyntheticProcessed:
    """Zapisuje pliki processed według kontraktu: .npy uint16, units.csv, vocab.json, manifest.json.

    unit_id nie jest równe numerowi wiersza, a wiersze units.csv są przemieszane. Dzięki temu test
    wykryje pomylenie unit_id z row albo poleganie na kolejności pliku CSV.
    """
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tokens: dict[str, np.ndarray] = {}
    unit_ids: dict[str, tuple[int, ...]] = {}
    rows: list[dict[str, Any]] = []
    offset = 0
    for split, count in units:
        array = rng.integers(FIRST_TOKEN, vocab_size, size=(count, n_tokens)).astype(np.uint16)
        np.save(directory / f"{split}.npy", array)
        ids = tuple(1000 + 7 * (offset + row) for row in range(count))
        offset += count
        tokens[split] = array
        unit_ids[split] = ids
        rows.extend(_unit_row(uid, split, row, n_tokens) for row, uid in enumerate(ids))
    shuffled = [rows[i] for i in rng.permutation(len(rows))]
    with (directory / "units.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(UNITS_COLUMNS))
        writer.writeheader()
        writer.writerows(shuffled)
    vocab = {"vocab_size": vocab_size, "pad_id": PAD_ID, "bos_id": BOS_ID, "eos_id": EOS_ID}
    (directory / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
    names = (*(f"{split}.npy" for split, _ in units), "units.csv", "vocab.json", "tokenizer.json")
    write_manifest(directory, names)
    return SyntheticProcessed(directory, tokens, unit_ids, vocab_size, n_tokens)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"nieobsługiwany typ w TOML: {value!r}")


def toml_text(sections: Mapping[str, Mapping[str, Any]]) -> str:
    """Prosty zapis płaskich sekcji do TOML na potrzeby testów."""
    lines: list[str] = []
    for name, values in sections.items():
        lines.append(f"[{name}]")
        lines.extend(f"{key} = {_toml_value(value)}" for key, value in values.items())
        lines.append("")
    return "\n".join(lines)


DESIGN_SECTIONS: Mapping[str, Mapping[str, Any]] = {
    "model": {
        "d_model": 256,
        "n_layer": 6,
        "n_head": 8,
        "block_size": 1024,
        "dropout": 0.0,
        "tie_embeddings": True,
    },
    "train": {
        "seed": 0,
        "epochs": 20,
        "batch_size": 16,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 100,
        "weight_decay": 0.1,
        "betas": [0.9, 0.95],
        "grad_clip": 0.0,
        "precision": "bf16",
        "compile": True,
        "sdpa_backend": "flash",
        "deterministic": True,
        "log_every": 50,
    },
    "eval": {"logp_batch_size": 16},
    "experiment": {
        "seed_alt": 1,
        "n_random": 20,
        "units_removed": 20,
        "n_generated": 100,
        "gen_length": 1024,
        "temperature": 1.0,
        "n_eval_pieces": 30,
        "pi_threshold": 2.35,
        "bootstrap_resamples": 10000,
        "bootstrap_seed": 20261204,
    },
}


def design_sections(**sections: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Pełne sekcje projektu eksperymentu z nadpisanymi kluczami. Kod nie ma wartości domyślnych."""
    merged = {name: dict(values) for name, values in DESIGN_SECTIONS.items()}
    for name, values in sections.items():
        merged = {**merged, name: {**merged.get(name, {}), **values}}
    return merged


def design_config(**sections: Mapping[str, Any]) -> Config:
    """Config z design_sections. partb.config importowany leniwie."""
    from partb.config import config_from_dict

    return config_from_dict(design_sections(**sections))


TINY_MODEL = {"d_model": 16, "n_layer": 2, "n_head": 2, "block_size": 16, "dropout": 0.0}
TINY_TRAIN = {
    "epochs": 1,
    "batch_size": 4,
    "warmup_steps": 2,
    "precision": "fp32",
    "log_every": 1,
}


def tiny_sections(**train_overrides: Any) -> dict[str, dict[str, Any]]:
    """Pełne sekcje małej konfiguracji: model d16 L2, okno 16, batch 4."""
    return design_sections(
        model=TINY_MODEL,
        train={**TINY_TRAIN, **train_overrides},
        eval={"logp_batch_size": 3},
        experiment={"gen_length": 16},
    )


def tiny_config(**train_overrides: Any) -> Config:
    """Mała konfiguracja jako obiekt Config. partb.config importowany leniwie."""
    from partb.config import config_from_dict

    return config_from_dict(tiny_sections(**train_overrides))


def write_tiny_config(path: Path, **train_overrides: Any) -> Path:
    path.write_text(toml_text(tiny_sections(**train_overrides)), encoding="utf-8")
    return path


def write_tiny_model(path: Path, vocab_size: int = 40, seed: int = 0) -> str:
    """Zapisuje wagi małego GPT z tiny_config pod path i zwraca sha256 pliku."""
    import torch

    from partb.model import GPT

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = GPT(tiny_config().model, vocab_size)
    torch.save(model.state_dict(), path)
    return sha256_of(path)
