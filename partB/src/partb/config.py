"""Konfiguracja eksperymentu części B z configs/experiment.toml.

Każda sekcja pliku to zamrożona dataclass: [model], [train], [eval] i [experiment].
Nieznany klucz, brakujący klucz albo zła wartość kończy się ValueError z nazwą klucza, np. train.lr.
Kod nie ma wartości domyślnych. Liczby eksperymentu są tylko w pliku TOML, więc usunięcie klucza
nie podmieni po cichu wartości. Hash liczony jest z pełnej konfiguracji.
"""

from __future__ import annotations

import math
import tomllib
import typing
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any

from partb.fileio import sha256_json
from partb.paths import CONFIGS_DIR

DEFAULT_CONFIG_PATH = CONFIGS_DIR / "experiment.toml"
SDPA_BACKENDS = ("math", "flash", "efficient", "cudnn")
PRECISIONS = ("bf16", "fp32")
MAX_SEED = 2**32 - 1

Check = Callable[[Any], str | None]


def positive(value: float) -> str | None:
    """Sprawdza, że liczba jest większa od zera."""
    return None if value > 0 else "musi być większe od zera"


def non_negative(value: float) -> str | None:
    """Sprawdza, że liczba nie jest ujemna."""
    return None if value >= 0 else "nie może być ujemne"


def seed_range(value: int) -> str | None:
    """Sprawdza, że ziarno mieści się w zakresie od 0 do MAX_SEED."""
    return None if 0 <= value <= MAX_SEED else f"musi spełniać 0 <= ziarno <= {MAX_SEED}"


def unit_interval(value: float) -> str | None:
    """Sprawdza, że liczba należy do przedziału od 0 włącznie do 1 wyłącznie."""
    return None if 0 <= value < 1 else "musi spełniać 0 <= x < 1"


def each_unit_interval(values: tuple[float, ...]) -> str | None:
    """Sprawdza, że każda liczba w krotce należy do przedziału od 0 włącznie do 1 wyłącznie."""
    return None if all(0 <= v < 1 for v in values) else "każda wartość musi spełniać 0 <= x < 1"


def one_of(*allowed: str) -> Check:
    """Buduje sprawdzenie, które przepuszcza tylko podane teksty."""

    def check(value: str) -> str | None:
        return None if value in allowed else f"dozwolone wartości: {', '.join(allowed)}"

    return check


def _param(*checks: Check) -> Any:
    """Pole bez wartości domyślnej z listą sprawdzeń wartości."""
    return field(metadata={"checks": checks})


@dataclass(frozen=True)
class ModelConfig:
    """Architektura GPT. Rozmiar słownika pochodzi z danych, nie z konfiguracji."""

    d_model: int = _param(positive)
    n_layer: int = _param(positive)
    n_head: int = _param(positive)
    block_size: int = _param(positive)
    dropout: float = _param(unit_interval)
    tie_embeddings: bool = _param()


@dataclass(frozen=True)
class TrainConfig:
    """Trening. compile i sdpa_backend główna sesja ustawia po pomiarach na GPU."""

    seed: int = _param(seed_range)
    epochs: int = _param(positive)
    batch_size: int = _param(positive)
    lr: float = _param(positive)
    min_lr: float = _param(non_negative)
    warmup_steps: int = _param(non_negative)
    weight_decay: float = _param(non_negative)
    betas: tuple[float, float] = _param(each_unit_interval)
    grad_clip: float = _param(non_negative)
    precision: str = _param(one_of(*PRECISIONS))
    compile: bool = _param()
    sdpa_backend: str = _param(one_of(*SDPA_BACKENDS))
    deterministic: bool = _param()
    log_every: int = _param(positive)


@dataclass(frozen=True)
class EvalConfig:
    """Liczenie log p utworów."""

    logp_batch_size: int = _param(positive)


@dataclass(frozen=True)
class ExperimentConfig:
    """Liczby z projektu eksperymentu: retreningi, generowanie i statystyka."""

    seed_alt: int = _param(seed_range)
    n_random: int = _param(positive)
    units_removed: int = _param(positive)
    n_generated: int = _param(positive)
    gen_length: int = _param(positive)
    temperature: float = _param(positive)
    n_eval_pieces: int = _param(positive)
    pi_threshold: float = _param(positive)
    bootstrap_resamples: int = _param(positive)
    bootstrap_seed: int = _param(seed_range)


@dataclass(frozen=True)
class Config:
    """Cała konfiguracja eksperymentu."""

    model: ModelConfig
    train: TrainConfig
    eval: EvalConfig
    experiment: ExperimentConfig


SECTIONS: Mapping[str, type] = MappingProxyType(
    {"model": ModelConfig, "train": TrainConfig, "eval": EvalConfig, "experiment": ExperimentConfig}
)


def _to_float(value: Any, key: str) -> float:
    try:
        number = float(value)
    except OverflowError as err:
        raise ValueError(f"{key}: liczba poza zakresem float: {value!r}") from err
    if not math.isfinite(number):
        raise ValueError(f"{key}: wartość musi być skończona, jest {value!r}")
    return number


def _coerce_tuple(value: Any, item_types: tuple[Any, ...], key: str) -> tuple[Any, ...]:
    if not isinstance(value, list | tuple) or len(value) != len(item_types):
        raise ValueError(f"{key}: oczekiwano listy {len(item_types)} wartości, jest {value!r}")
    pairs = zip(value, item_types, strict=True)
    return tuple(_coerce(item, item_type, f"{key}[{i}]") for i, (item, item_type) in enumerate(pairs))


def _coerce(value: Any, expected: Any, key: str) -> Any:
    """Sprawdza typ wartości z TOML. bool nie przechodzi jako int, int przechodzi jako float."""
    if typing.get_origin(expected) is tuple:
        return _coerce_tuple(value, typing.get_args(expected), key)
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    if expected is bool and isinstance(value, bool):
        return value
    if expected is int and is_number and isinstance(value, int):
        return value
    if expected is float and is_number:
        return _to_float(value, key)
    if expected is str and isinstance(value, str):
        return value
    name = getattr(expected, "__name__", str(expected))
    raise ValueError(f"{key}: oczekiwano typu {name}, jest {value!r}")


def _build_section(name: str, cls: type, raw: Any) -> Any:
    if not isinstance(raw, Mapping):
        raise ValueError(f"[{name}]: oczekiwano tabeli TOML, jest {raw!r}")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        listed = ", ".join(f"{name}.{key}" for key in unknown)
        raise ValueError(f"nieznany klucz: {listed}. Dozwolone: {', '.join(known)}")
    missing = [key for key in known if key not in raw]
    if missing:
        raise ValueError(f"brak klucza: {', '.join(f'{name}.{key}' for key in missing)}")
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


def _cross_checks(cfg: Config) -> None:
    model, train, experiment = cfg.model, cfg.train, cfg.experiment
    if model.d_model % model.n_head != 0:
        raise ValueError(
            f"model.n_head: d_model={model.d_model} musi być podzielne przez n_head={model.n_head}"
        )
    if train.min_lr > train.lr:
        raise ValueError(f"train.min_lr: {train.min_lr} nie może przekraczać train.lr={train.lr}")
    if experiment.gen_length > model.block_size:
        raise ValueError(
            f"experiment.gen_length: {experiment.gen_length} przekracza model.block_size={model.block_size}"
        )
    if experiment.n_eval_pieces > experiment.n_generated:
        raise ValueError(
            f"experiment.n_eval_pieces: {experiment.n_eval_pieces} przekracza "
            f"experiment.n_generated={experiment.n_generated}"
        )


def config_from_dict(raw: Mapping[str, Any]) -> Config:
    """Buduje i waliduje konfigurację ze słownika sekcji, np. wczytanego z TOML."""
    unknown = sorted(set(raw) - set(SECTIONS))
    if unknown:
        raise ValueError(f"nieznana sekcja [{unknown[0]}]. Dozwolone: {', '.join(SECTIONS)}")
    missing = [name for name in SECTIONS if name not in raw]
    if missing:
        raise ValueError(f"brak sekcji {', '.join(f'[{name}]' for name in missing)}")
    sections = {name: _build_section(name, cls, raw[name]) for name, cls in SECTIONS.items()}
    cfg = Config(**sections)
    _cross_checks(cfg)
    return cfg


def config_to_dict(cfg: Config) -> dict[str, dict[str, Any]]:
    """Słownik sekcji z listami zamiast krotek, gotowy do JSON."""
    return {
        name: {
            key: list(value) if isinstance(value, tuple) else value for key, value in asdict(section).items()
        }
        for name, section in ((name, getattr(cfg, name)) for name in SECTIONS)
    }


def config_hash(cfg: Config) -> str:
    """sha256 kanonicznego JSON pełnej konfiguracji."""
    return sha256_json(config_to_dict(cfg))


def with_overrides(cfg: Config, **sections: Mapping[str, Any]) -> Config:
    """Nowa konfiguracja ze zmienionymi kluczami. Przechodzi pełną walidację."""
    merged = config_to_dict(cfg)
    for name, values in sections.items():
        if name not in merged:
            raise ValueError(f"nieznana sekcja [{name}]. Dozwolone: {', '.join(SECTIONS)}")
        merged = {**merged, name: {**merged[name], **values}}
    return config_from_dict(merged)


def load_config(path: Path | None = None) -> Config:
    """Wczytuje TOML. Bez ścieżki czyta configs/experiment.toml."""
    source = DEFAULT_CONFIG_PATH if path is None else Path(path)
    try:
        raw = tomllib.loads(source.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise ValueError(f"{source}: błąd składni TOML: {err}") from err
    try:
        return config_from_dict(raw)
    except ValueError as err:
        raise ValueError(f"{source}: {err}") from err
