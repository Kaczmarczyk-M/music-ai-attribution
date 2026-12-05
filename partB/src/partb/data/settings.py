"""Konfiguracja danych części B z configs/data.toml.

Sekcje [source], [filter], [dedup], [units] i [split] to zamrożone dataclassy z wartościami
domyślnymi z kodu. Nieznany klucz albo zła wartość kończy się ValueError z nazwą klucza.
Sekcja [tokenizer] nie ma wartości domyślnych. Każde pole miditok.TokenizerConfig musi być
wpisane jawnie, bo MidiTok 3.1.0 zmienił wartości domyślne. Tekst "None" oznacza brak wartości.
"""

from __future__ import annotations

import tomllib
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path, PurePosixPath
from typing import Any

from partb.data.frozen import FrozenMap
from partb.data.fsio import sha256_json
from partb.data.registry import asset_names
from partb.data.tokenizer_fields import (
    NONE_TEXT,
    build_remi_params,
    build_tokenizer_config,
    to_miditok_kwargs,
)
from partb.paths import CONFIGS_DIR

DEFAULT_SETTINGS_PATH = CONFIGS_DIR / "data.toml"
MAX_SEED = 2**32 - 1
SUPPORTED_TOKENIZATIONS = ("REMI",)
TOKENIZER_KEYS = ("tokenization", "remi", "config")

Check = Callable[[Any], str | None]


def positive(value: int) -> str | None:
    """Opis błędu dla liczby niedodatniej albo None."""
    return None if value > 0 else "musi być większe od zera"


def unit_fraction(value: float) -> str | None:
    """Opis błędu dla wartości spoza przedziału od 0 do 1 albo None."""
    return None if 0.0 < value <= 1.0 else "musi spełniać 0 < wartość <= 1"


def seed_range(value: int) -> str | None:
    """Opis błędu dla ziarna spoza zakresu uint32 albo None."""
    return None if 0 <= value <= MAX_SEED else f"musi spełniać 0 <= ziarno <= {MAX_SEED}"


def known_asset(value: str) -> str | None:
    """Opis błędu dla nazwy spoza rejestru albo None."""
    names = asset_names()
    return None if value in names else f"nieznana pozycja rejestru, dozwolone: {', '.join(names)}"


def single_component(value: str) -> str | None:
    """Opis błędu dla ścieżki dłuższej niż jeden katalog albo None."""
    parts = PurePosixPath(value).parts
    if len(parts) == 1 and parts[0] not in (".", "..", "/") and "\\" not in value:
        return None
    return "musi być nazwą jednego katalogu"


def extension_list(values: tuple[str, ...]) -> str | None:
    """Opis błędu dla pustej listy albo rozszerzenia bez kropki, inaczej None."""
    if values and all(len(item) > 1 and item.startswith(".") for item in values):
        return None
    return "oczekiwano niepustej listy rozszerzeń zaczynających się od kropki"


def _param(default: Any, *checks: Check) -> Any:
    return field(default=default, metadata={"checks": checks})


@dataclass(frozen=True)
class SourceSettings:
    """Archiwum z rejestru i jego katalog główny."""

    asset: str = _param("lakh_clean_midi", known_asset)
    archive_root: str = _param("clean_midi", single_component)
    extensions: tuple[str, ...] = _param((".mid",), extension_list)


@dataclass(frozen=True)
class FilterSettings:
    """Progi dla nut spoza perkusji. Plik poza progami nie zostaje reprezentantem."""

    min_notes: int = _param(64, positive)
    max_notes: int = _param(200_000, positive)
    max_quarters: int = _param(20_000, positive)


@dataclass(frozen=True)
class DedupSettings:
    """Hash treści: rozdzielczość w krokach na ćwierćnutę i przesunięcie do pierwszej nuty.

    merge_artist_aliases łączy też grupy o tym samym tytule i tych samych słowach w nazwie artysty.
    near_duplicate_ngram i near_duplicate_threshold to reguła bliskich duplikatów z near_dup.
    """

    resolution: int = _param(24, positive)
    shift_to_first_onset: bool = _param(True)
    merge_artist_aliases: bool = _param(True)
    near_duplicate_ngram: int = _param(32, positive)
    near_duplicate_threshold: float = _param(0.5, unit_fraction)


@dataclass(frozen=True)
class UnitSettings:
    """E, czyli liczba tokenów REMI na utwór bez BOS."""

    tokens_per_unit: int = _param(4096, positive)


@dataclass(frozen=True)
class SplitSettings:
    """Ziarno i liczności podziału grup."""

    seed: int = _param(20261204, seed_range)
    n_train: int = _param(1000, positive)
    n_val: int = _param(100, positive)
    n_heldout: int = _param(400, positive)


@dataclass(frozen=True)
class TokenizerSettings:
    """Klasa tokenizera, parametry REMI i wszystkie pola TokenizerConfig po walidacji."""

    tokenization: str
    remi: FrozenMap
    config: FrozenMap


@dataclass(frozen=True)
class DataSettings:
    source: SourceSettings
    filter: FilterSettings
    dedup: DedupSettings
    tokenizer: TokenizerSettings
    units: UnitSettings
    split: SplitSettings


SIMPLE_SECTIONS: Mapping[str, type] = FrozenMap(
    {
        "source": SourceSettings,
        "filter": FilterSettings,
        "dedup": DedupSettings,
        "units": UnitSettings,
        "split": SplitSettings,
    }
)
SECTION_ORDER = ("source", "filter", "dedup", "tokenizer", "units", "split")


def _coerce(value: Any, expected: Any, key: str) -> Any:
    """Sprawdza typ wartości z TOML. bool nie przechodzi jako int i odwrotnie. int przechodzi jako float."""
    if typing.get_origin(expected) is tuple:
        item_type = typing.get_args(expected)[0]
        if not isinstance(value, list | tuple):
            raise ValueError(f"{key}: oczekiwano listy, jest {value!r}")
        return tuple(_coerce(item, item_type, f"{key}[{i}]") for i, item in enumerate(value))
    if expected is bool and isinstance(value, bool):
        return value
    if expected is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if expected is str and isinstance(value, str):
        return value
    if expected is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    raise ValueError(f"{key}: oczekiwano typu {expected.__name__}, jest {value!r}")


def _build_section(name: str, cls: type, raw: Any) -> Any:
    if not isinstance(raw, Mapping):
        raise ValueError(f"[{name}]: oczekiwano tabeli TOML, jest {raw!r}")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        listed = ", ".join(f"{name}.{key}" for key in unknown)
        raise ValueError(f"nieznany klucz: {listed}. Dozwolone: {', '.join(known)}")
    hints = typing.get_type_hints(cls)
    values: dict[str, Any] = {}
    for key, value in raw.items():
        full_key = f"{name}.{key}"
        coerced = _coerce(value, hints[key], full_key)
        for check in known[key].metadata.get("checks", ()):
            problem = check(coerced)
            if problem is not None:
                raise ValueError(f"{full_key}: {problem}, jest {coerced!r}")
        values[key] = coerced
    return cls(**values)


def _build_tokenizer(raw: Any) -> TokenizerSettings:
    if not isinstance(raw, Mapping):
        raise ValueError(f"[tokenizer]: oczekiwano tabeli TOML, jest {raw!r}")
    keys = set(raw)
    if keys != set(TOKENIZER_KEYS):
        raise ValueError(
            f"[tokenizer]: oczekiwano kluczy {', '.join(TOKENIZER_KEYS)}, jest {', '.join(sorted(keys))}"
        )
    tokenization = raw["tokenization"]
    if tokenization not in SUPPORTED_TOKENIZATIONS:
        raise ValueError(f"tokenizer.tokenization: dozwolone {', '.join(SUPPORTED_TOKENIZATIONS)}")
    return TokenizerSettings(
        tokenization=tokenization,
        remi=build_remi_params(raw["remi"]),
        config=build_tokenizer_config(raw["config"]),
    )


def settings_from_dict(raw: Mapping[str, Any]) -> DataSettings:
    """Buduje i waliduje konfigurację ze słownika sekcji, np. wczytanego z TOML."""
    unknown = sorted(set(raw) - set(SECTION_ORDER))
    if unknown:
        raise ValueError(f"nieznana sekcja [{unknown[0]}]. Dozwolone: {', '.join(SECTION_ORDER)}")
    if "tokenizer" not in raw:
        raise ValueError("brak sekcji [tokenizer]. Każde pole TokenizerConfig musi być wpisane jawnie")
    sections = {name: _build_section(name, cls, raw.get(name, {})) for name, cls in SIMPLE_SECTIONS.items()}
    built = DataSettings(tokenizer=_build_tokenizer(raw["tokenizer"]), **sections)
    if built.filter.max_notes < built.filter.min_notes:
        limits = f"max_notes={built.filter.max_notes}, min_notes={built.filter.min_notes}"
        raise ValueError(f"filter.max_notes nie może być mniejsze od filter.min_notes: {limits}")
    return built


def load_settings(path: Path | None = None) -> DataSettings:
    """Wczytuje TOML. Bez ścieżki czyta configs/data.toml."""
    source = DEFAULT_SETTINGS_PATH if path is None else Path(path)
    try:
        raw = tomllib.loads(source.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise ValueError(f"{source}: błąd składni TOML: {err}") from err
    try:
        return settings_from_dict(raw)
    except ValueError as err:
        raise ValueError(f"{source}: {err}") from err


def _plain(value: Any) -> Any:
    """Wartość w kształcie TOML: listy zamiast krotek, klucze tekstowe, "None" zamiast None."""
    if value is None:
        return NONE_TEXT
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    return value


def settings_to_dict(cfg: DataSettings) -> dict[str, Any]:
    """Słownik sekcji gotowy do JSON. settings_from_dict odtwarza z niego tę samą konfigurację."""
    result: dict[str, Any] = {}
    for name in SECTION_ORDER:
        section = getattr(cfg, name)
        result[name] = {f.name: _plain(getattr(section, f.name)) for f in fields(section)}
    return result


def settings_hash(cfg: DataSettings) -> str:
    """sha256 kanonicznego JSON pełnej konfiguracji."""
    return sha256_json(settings_to_dict(cfg))


def section_hash(cfg: DataSettings, *names: str, extra: Any = None) -> str:
    """sha256 wybranych sekcji i dodatkowych danych. Klucz pamięci podręcznej jednego etapu."""
    plain = settings_to_dict(cfg)
    return sha256_json({"sections": {name: plain[name] for name in names}, "extra": extra})


def tokenizer_config_kwargs(tokenizer: TokenizerSettings) -> dict[str, Any]:
    """Argumenty miditok.TokenizerConfig w typach MidiTok. Każde wywołanie daje nowe obiekty."""
    return to_miditok_kwargs(tokenizer.config)


def remi_kwargs(tokenizer: TokenizerSettings) -> dict[str, Any]:
    """Parametry dodatkowe REMI jako nowy słownik."""
    return dict(tokenizer.remi)
