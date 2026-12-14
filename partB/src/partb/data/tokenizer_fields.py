"""Pola miditok.TokenizerConfig z MidiTok 3.1.1: rodzaj wartości, walidacja i konwersja.

Każde pole ma rodzaj, np. bool albo int_pair. Wartość z TOML przechodzi walidację i staje się
niezmienna: listy stają się krotkami, tabele obiektami FrozenMap. to_miditok_kwargs daje z tego
argumenty TokenizerConfig w typach, których oczekuje MidiTok. Test porównuje listę pól z sygnaturą
zainstalowanej wersji, więc nowe pole w MidiTok zatrzyma testy i program.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from partb.data.frozen import FrozenMap

NONE_TEXT = "None"
REQUIRED_SPECIAL_TOKENS = ("PAD", "BOS", "EOS")

_BOOL_FIELDS = (
    "use_velocities",
    "use_chords",
    "use_rests",
    "use_tempos",
    "use_time_signatures",
    "use_key_signatures",
    "use_sustain_pedals",
    "use_pitch_bends",
    "use_control_changes",
    "use_programs",
    "use_pitch_intervals",
    "use_pitchdrum_tokens",
    "chord_tokens_with_root_note",
    "log_tempos",
    "remove_duplicated_notes",
    "delete_equal_successive_tempo_changes",
    "sustain_pedal_duration",
    "delete_equal_successive_time_sig_changes",
    "one_token_stream_for_programs",
    "program_changes",
    "ac_polyphony_track",
    "ac_polyphony_bar",
    "ac_pitch_class_bar",
    "ac_note_density_track",
    "ac_note_density_bar",
    "ac_note_duration_bar",
    "ac_note_duration_track",
    "ac_repetition_track",
)
_INT_FIELDS = (
    "num_velocities",
    "control_change_n_bins",
    "num_tempos",
    "max_pitch_interval",
    "ac_polyphony_min",
    "ac_polyphony_max",
    "ac_note_density_track_min",
    "ac_note_density_track_max",
    "ac_note_density_bar_max",
    "ac_repetition_track_num_bins",
    "ac_repetition_track_num_consec_bars",
)
_OTHER_FIELDS = {
    "pitch_range": "int_pair",
    "tempo_range": "int_pair",
    "drums_pitch_range": "int_pair",
    "pitch_bend_range": "int_triple",
    "chord_unknown": "optional_int_pair",
    "use_note_duration_programs": "int_list",
    "control_change_numbers": "int_list",
    "programs": "int_list",
    "special_tokens": "str_list",
    "encode_ids_split": "str",
    "beat_res": "beat_res",
    "beat_res_rest": "beat_res",
    "chord_maps": "chord_maps",
    "time_signature_range": "time_signatures",
    "default_note_duration": "number",
    "pitch_intervals_max_time_dist": "number",
}
TOKENIZER_FIELD_KINDS: Mapping[str, str] = FrozenMap(
    {**dict.fromkeys(_BOOL_FIELDS, "bool"), **dict.fromkeys(_INT_FIELDS, "int"), **_OTHER_FIELDS}
)
REMI_FIELD_KINDS: Mapping[str, str] = FrozenMap(
    {"max_bar_embedding": "optional_int", "use_bar_end_tokens": "bool", "add_trailing_bars": "bool"}
)


def _fail(key: str, expected: str, value: Any) -> ValueError:
    return ValueError(f"{key}: oczekiwano {expected}, jest {value!r}")


def _bool(value: Any, key: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(key, "true albo false", value)
    return value


def _int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(key, "liczby całkowitej", value)
    return value


def _number(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise _fail(key, "skończonej liczby", value)
    return float(value)


def _str(value: Any, key: str) -> str:
    if not isinstance(value, str):
        raise _fail(key, "tekstu", value)
    return value


def _int_tuple(value: Any, key: str, length: int | None = None) -> tuple[int, ...]:
    if not isinstance(value, list | tuple) or (length is not None and len(value) != length):
        expected = f"listy {length} liczb całkowitych" if length else "listy liczb całkowitych"
        raise _fail(key, expected, value)
    return tuple(_int(item, f"{key}[{i}]") for i, item in enumerate(value))


def _str_tuple(value: Any, key: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise _fail(key, "listy tekstów", value)
    return tuple(_str(item, f"{key}[{i}]") for i, item in enumerate(value))


def _optional(convert: Callable[[Any, str], Any]) -> Callable[[Any, str], Any]:
    def wrapped(value: Any, key: str) -> Any:
        if value == NONE_TEXT:
            return None
        if isinstance(value, str):
            raise _fail(key, f'"{NONE_TEXT}" albo wartości', value)
        return convert(value, key)

    return wrapped


def _beat_res(value: Any, key: str) -> tuple[tuple[int, int, int], ...]:
    if not isinstance(value, list | tuple) or not value:
        raise _fail(key, "niepustej listy trójek [od, do, rozdzielczość]", value)
    triples = tuple(_int_tuple(item, f"{key}[{i}]", 3) for i, item in enumerate(value))
    for i, (start, end, resolution) in enumerate(triples):
        if not 0 <= start < end or resolution <= 0:
            raise ValueError(
                f"{key}[{i}]: wymagane 0 <= od < do i rozdzielczość > 0, jest {list(triples[i])}"
            )
    return triples


def _chord_maps(value: Any, key: str) -> FrozenMap:
    if not isinstance(value, Mapping):
        raise _fail(key, "tabeli nazwa = [interwały]", value)
    return FrozenMap((_str(name, key), _int_tuple(notes, f"{key}.{name}")) for name, notes in value.items())


def _time_signatures(value: Any, key: str) -> FrozenMap:
    if not isinstance(value, Mapping) or not value:
        raise _fail(key, "niepustej tabeli mianownik = [liczniki]", value)
    pairs = []
    for denominator, numerators in value.items():
        if not str(denominator).isdigit():
            raise _fail(f"{key}.{denominator}", "mianownika jako liczby", denominator)
        pairs.append((int(denominator), _int_tuple(numerators, f"{key}.{denominator}")))
    return FrozenMap(pairs)


CONVERTERS: Mapping[str, Callable[[Any, str], Any]] = FrozenMap(
    {
        "bool": _bool,
        "int": _int,
        "number": _number,
        "str": _str,
        "int_pair": lambda value, key: _int_tuple(value, key, 2),
        "int_triple": lambda value, key: _int_tuple(value, key, 3),
        "optional_int_pair": _optional(lambda value, key: _int_tuple(value, key, 2)),
        "optional_int": _optional(_int),
        "int_list": _int_tuple,
        "str_list": _str_tuple,
        "beat_res": _beat_res,
        "chord_maps": _chord_maps,
        "time_signatures": _time_signatures,
    }
)


def _convert_all(raw: Any, kinds: Mapping[str, str], prefix: str) -> FrozenMap:
    if not isinstance(raw, Mapping):
        raise ValueError(f"[{prefix}]: oczekiwano tabeli TOML, jest {raw!r}")
    missing = sorted(set(kinds) - set(raw))
    unknown = sorted(set(raw) - set(kinds))
    if missing:
        raise ValueError(f"[{prefix}]: brak pól {', '.join(missing)}. Każde pole musi być wpisane jawnie")
    if unknown:
        raise ValueError(f"[{prefix}]: nieznane pola {', '.join(unknown)}")
    return FrozenMap((name, CONVERTERS[kinds[name]](raw[name], f"{prefix}.{name}")) for name in kinds)


def _normalized_special(token: str) -> str:
    return token if "_" in token else f"{token}_None"


def build_tokenizer_config(raw: Any) -> FrozenMap:
    """Waliduje [tokenizer.config]. Wymaga każdego pola, PAD, BOS, EOS i use_programs = false."""
    config = _convert_all(raw, TOKENIZER_FIELD_KINDS, "tokenizer.config")
    present = {_normalized_special(token) for token in config["special_tokens"]}
    missing = [token for token in REQUIRED_SPECIAL_TOKENS if _normalized_special(token) not in present]
    if missing:
        raise ValueError(f"tokenizer.config.special_tokens: brak {', '.join(missing)}")
    if config["use_programs"]:
        raise ValueError(
            "tokenizer.config.use_programs: reprezentacja to jeden strumień bez tokenów Program, "
            "wymagane false"
        )
    return config


def build_remi_params(raw: Any) -> FrozenMap:
    """Waliduje [tokenizer.remi]: parametry dodatkowe REMI, wszystkie jawnie."""
    return _convert_all(raw, REMI_FIELD_KINDS, "tokenizer.remi")


def _to_miditok(kind: str, value: Any) -> Any:
    if kind == "beat_res":
        return {(start, end): resolution for start, end, resolution in value}
    if kind == "time_signatures":
        return {denominator: list(numerators) for denominator, numerators in value.items()}
    if kind == "chord_maps":
        return {name: tuple(notes) for name, notes in value.items()}
    if kind in ("int_list", "str_list"):
        return list(value)
    return value


def to_miditok_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Argumenty TokenizerConfig w typach MidiTok. Każde wywołanie daje nowe obiekty."""
    return {name: _to_miditok(kind, config[name]) for name, kind in TOKENIZER_FIELD_KINDS.items()}
