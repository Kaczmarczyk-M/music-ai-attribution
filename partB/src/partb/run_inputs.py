"""Sprawdzenie wejścia przebiegu przed treningiem: dane processed i utwory do log p.

Kolejka i train wołają te funkcje, zanim powstanie katalog przebiegu. Brak danych albo zły plik
utworów kończy się więc krótkim błędem, a nie śladem z procesu treningu po kilku minutach.
"""

from __future__ import annotations

from pathlib import Path

from partb import paths
from partb.config import Config
from partb.dataset import load_vocab
from partb.evaluate import load_pieces, validate_pieces


def require_processed() -> Path:
    """Katalog processed z manifest.json. Bez niego FileNotFoundError z poleceniem do wykonania."""
    manifest = paths.processed_dir() / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"brak {manifest}. Dane nie są przygotowane. Najpierw uruchom make prepare, "
            'a przed nim make download ARGS="--only lakh_clean_midi"'
        )
    return manifest.parent


def check_pieces(pieces: Path, cfg: Config) -> None:
    """Utwory do log p względem vocab.json i konfiguracji. Sprawdzane przed treningiem, nie po nim."""
    tokens = load_pieces(pieces)
    vocab = load_vocab(require_processed() / "vocab.json")
    try:
        validate_pieces(
            tokens,
            vocab_size=vocab.vocab_size,
            bos_id=vocab.bos_id,
            pad_id=vocab.pad_id,
            max_length=cfg.model.block_size,
        )
    except ValueError as err:
        raise ValueError(f"{pieces}: {err}") from err
    if tokens.shape[1] != cfg.experiment.gen_length:
        raise ValueError(
            f"{pieces}: utwory mają {tokens.shape[1]} tokenów, a experiment.gen_length to "
            f"{cfg.experiment.gen_length}. Zapisz utwory bez BOS, po gen_length tokenów"
        )
