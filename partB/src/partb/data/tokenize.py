"""Tokenizacja REMI z MidiTok według [tokenizer] w configs/data.toml.

Reprezentacja: perkusja odpada, nuty pozostałych ścieżek idą do jednej ścieżki z programem 0.
REMI tokenizuje ją bez tokenów Program. Zapisane tokeny nie mają BOS ani EOS.
build_tokenizer sprawdza, że pola TokenizerConfig zainstalowanego MidiTok to dokładnie pola
z konfiguracji i że MidiTok niczego w niej po cichu nie zmienił.

Reprezentant grupy to pierwszy plik w kolejności rosnącej relpath, który się wczytał,
przeszedł progi [filter], dał się stokenizować i ma co najmniej E tokenów.
"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from symusic import Note, Score, Track

from partb.data.dedup import STATUS_LOAD_ERROR, STATUS_OK, ContentInfo, non_drum_notes
from partb.data.settings import FilterSettings, TokenizerSettings, remi_kwargs, tokenizer_config_kwargs
from partb.data.tokenizer_fields import TOKENIZER_FIELD_KINDS

logger = logging.getLogger(__name__)

STATUS_TOO_MANY_NOTES = "too_many_notes"
STATUS_TOO_LONG = "too_long"
STATUS_TOKENIZE_ERROR = "tokenize_error"
REPRESENTATION_VERSION = "partb-merged-non-drum-v1"
UINT16_LIMIT = 1 << 16
SPECIAL_NAMES = {"pad_id": "PAD_None", "bos_id": "BOS_None", "eos_id": "EOS_None"}


def load_miditok() -> ModuleType:
    """Import MidiTok bez torch.

    MidiTok przy imporcie ładuje torch, jeśli jest zainstalowany. Dane go nie potrzebują,
    a każdy proces roboczy płaciłby za to sekundami i pamięcią. Na czas importu wpis None
    w sys.modules blokuje torch. MidiTok łapie wtedy ImportError i pomija moduł pytorch_data.
    Potem wpis znika, więc późniejszy import torch działa normalnie.
    """
    loaded = sys.modules.get("miditok")
    if loaded is not None:
        return loaded
    if "torch" in sys.modules:
        return importlib.import_module("miditok")
    sys.modules["torch"] = None  # type: ignore[assignment]
    try:
        return importlib.import_module("miditok")
    finally:
        if sys.modules.get("torch", ...) is None:
            del sys.modules["torch"]


def field_mismatch(installed: set[str], configured: set[str]) -> str | None:
    """Opis różnicy między polami TokenizerConfig w MidiTok a polami w konfiguracji."""
    new = sorted(installed - configured)
    gone = sorted(configured - installed)
    problems = []
    if new:
        problems.append(f"nowe pola w MidiTok, brak ich w configs/data.toml: {', '.join(new)}")
    if gone:
        problems.append(f"pola z configs/data.toml, których MidiTok nie ma: {', '.join(gone)}")
    return "; ".join(problems) or None


def _check_installed_fields(miditok: ModuleType) -> None:
    params = inspect.signature(miditok.TokenizerConfig.__init__).parameters
    installed = {name for name in params if name not in ("self", "kwargs")}
    problem = field_mismatch(installed, set(TOKENIZER_FIELD_KINDS))
    if problem is not None:
        version = getattr(miditok, "__version__", "?")
        raise ValueError(f"MidiTok {version}: {problem}")


def _special(token: str) -> str:
    return token if "_" in token else f"{token}_None"


def _same(kind: str, actual: Any, expected: Any) -> bool:
    if kind == "int_list":
        return set(actual) == set(expected)
    if kind == "str_list":
        return [_special(t) for t in actual] == [_special(t) for t in expected]
    if kind == "time_signatures":
        return {k: list(v) for k, v in actual.items()} == {k: list(v) for k, v in expected.items()}
    return actual == expected


def effective_config_problems(config: Any, kwargs: Mapping[str, Any], remi: Mapping[str, Any]) -> list[str]:
    """Pola, które MidiTok ustawił inaczej, niż mówi konfiguracja."""
    problems = [
        f"{name}: w konfiguracji {kwargs[name]!r}, w MidiTok {getattr(config, name)!r}"
        for name, kind in TOKENIZER_FIELD_KINDS.items()
        if not _same(kind, getattr(config, name), kwargs[name])
    ]
    problems.extend(
        f"{name}: w konfiguracji {value!r}, w MidiTok {config.additional_params.get(name)!r}"
        for name, value in remi.items()
        if config.additional_params.get(name) != value
    )
    return problems


def build_tokenizer(settings: TokenizerSettings) -> Any:
    """Tokenizer REMI z konfiguracji. Każda rozbieżność z konfiguracją kończy się ValueError."""
    miditok = load_miditok()
    _check_installed_fields(miditok)
    kwargs = tokenizer_config_kwargs(settings)
    remi = remi_kwargs(settings)
    # TokenizerConfig może zmienić przekazane listy i słowniki w miejscu. Dostaje więc własną kopię,
    # a kwargs zostaje nietknięte do porównania z tym, co MidiTok faktycznie ustawił.
    config = miditok.TokenizerConfig(**tokenizer_config_kwargs(settings), **remi)
    tokenizer = getattr(miditok, settings.tokenization)(config)
    problems = effective_config_problems(tokenizer.config, kwargs, remi)
    if problems:
        raise ValueError("MidiTok zmienił konfigurację tokenizera: " + "; ".join(problems))
    return tokenizer


def merged_score(score: Score) -> Score:
    """Nowy Score z jedną ścieżką: nuty spoza perkusji posortowane po czasie, wysokości i długości."""
    notes = non_drum_notes(score)
    order = np.lexsort((notes["velocity"], notes["duration"], notes["pitch"], notes["time"]))
    merged = Score(score.ticks_per_quarter)
    merged.time_signatures = score.time_signatures.copy()
    merged.tempos = score.tempos.copy()
    merged.key_signatures = score.key_signatures.copy()
    track = Track(name="merged", program=0, is_drum=False)
    track.notes = Note.from_numpy(
        time=notes["time"][order].astype(np.int32),
        duration=notes["duration"][order].astype(np.int32),
        pitch=notes["pitch"][order].astype(np.int8),
        velocity=notes["velocity"][order].astype(np.int8),
    )
    merged.tracks.append(track)
    return merged


def token_ids(tokenizer: Any, score: Score) -> np.ndarray:
    """Id tokenów REMI scalonego utworu jako int64, bez BOS i EOS."""
    sequences = tokenizer.encode(merged_score(score))
    if isinstance(sequences, list):
        if len(sequences) != 1:
            raise ValueError(f"oczekiwano jednej sekwencji tokenów, jest {len(sequences)}")
        sequences = sequences[0]
    return np.asarray(sequences.ids, dtype=np.int64)


@dataclass(frozen=True)
class TokenCount:
    """Liczba tokenów całego pliku albo powód, dla którego jej nie ma."""

    sha256: str
    status: str
    n_tokens_full: int
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        """Słownik pól do zapisu w pamięci podręcznej JSONL."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TokenCount:
        """Odtwarza wynik ze słownika zapisanego przez to_dict."""
        return cls(**{key: data[key] for key in cls.__dataclass_fields__})


def count_tokens_bytes(data: bytes, sha256: str, tokenizer: Any) -> TokenCount:
    """Tokenizuje cały plik i zwraca liczbę tokenów. Błąd trafia do wyniku z typem i treścią."""
    try:
        score = Score.from_midi(data)
    except Exception as err:
        return TokenCount(sha256, STATUS_LOAD_ERROR, 0, f"{type(err).__name__}: {err}")
    try:
        ids = token_ids(tokenizer, score)
    except Exception as err:
        # MidiTok może rzucić dowolnym wyjątkiem na nietypowym pliku. Zapisujemy go przy pliku.
        logger.debug("tokenizacja %s: %s", sha256, err)
        return TokenCount(sha256, STATUS_TOKENIZE_ERROR, 0, f"{type(err).__name__}: {err}")
    return TokenCount(sha256, STATUS_OK, int(ids.size), None)


def count_tokens_file(path: Path, sha256: str, tokenizer: Any) -> TokenCount:
    """Liczba tokenów pliku z dysku, opis w count_tokens_bytes."""
    return count_tokens_bytes(Path(path).read_bytes(), sha256, tokenizer)


def first_tokens_bytes(data: bytes, tokenizer: Any, n_tokens: int) -> tuple[np.ndarray, int]:
    """Pierwsze n_tokens id jako uint16 i liczba tokenów całego pliku."""
    ids = token_ids(tokenizer, Score.from_midi(data))
    if ids.size < n_tokens:
        raise ValueError(f"plik ma {ids.size} tokenów, potrzeba co najmniej {n_tokens}")
    head = ids[:n_tokens]
    if head.size and (head.min() < 0 or head.max() >= UINT16_LIMIT):
        raise ValueError(f"id tokenu poza zakresem uint16: {int(head.min())}..{int(head.max())}")
    return head.astype(np.uint16), int(ids.size)


def token_filter_status(info: ContentInfo, limits: FilterSettings) -> str | None:
    """Powód pominięcia pliku przed tokenizacją albo None, gdy plik idzie do tokenizacji."""
    if info.status != STATUS_OK:
        return info.status
    if info.n_notes > limits.max_notes:
        return STATUS_TOO_MANY_NOTES
    if info.end_quarters > limits.max_quarters:
        return STATUS_TOO_LONG
    return None


def pick_representative(
    members: Sequence[str], counts: Mapping[str, int | None], min_tokens: int
) -> str | None:
    """Pierwszy relpath w kolejności rosnącej z co najmniej min_tokens tokenami albo None."""
    for relpath in sorted(members):
        count = counts.get(relpath)
        if count is not None and count >= min_tokens:
            return relpath
    return None


def vocab_info(tokenizer: Any) -> dict[str, int]:
    """Rozmiar słownika i id tokenów specjalnych do vocab.json."""
    size = len(tokenizer)
    if size > UINT16_LIMIT:
        raise ValueError(f"słownik ma {size} tokenów, uint16 mieści {UINT16_LIMIT}")
    return {"vocab_size": size, **{key: int(tokenizer[name]) for key, name in SPECIAL_NAMES.items()}}


def tokenizer_json_text(tokenizer: Any) -> str:
    """Tokenizer MidiTok jako JSON z posortowanymi kluczami. Odczyt: konstruktor REMI z argumentem params."""
    return json.dumps(tokenizer.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
