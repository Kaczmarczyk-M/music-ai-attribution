"""Testy wczytywania i walidacji configs/data.toml."""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import pytest

from partb.data import settings
from partb.data.tokenizer_fields import TOKENIZER_FIELD_KINDS
from tests.data.helpers import REPO_DATA_TOML, repo_settings_dict, settings_dict, toml_dumps


def test_repo_config_has_design_values() -> None:
    cfg = settings.load_settings()
    assert cfg.units.tokens_per_unit == 4096
    assert (cfg.split.seed, cfg.split.n_train, cfg.split.n_val, cfg.split.n_heldout) == (
        20261204,
        1000,
        100,
        400,
    )
    assert cfg.source.asset == "lakh_clean_midi"
    assert cfg.tokenizer.tokenization == "REMI"


def test_repo_config_has_near_duplicate_rule() -> None:
    cfg = settings.load_settings()
    assert (cfg.dedup.near_duplicate_ngram, cfg.dedup.near_duplicate_threshold) == (32, 0.5)


def test_integer_threshold_is_read_as_float() -> None:
    cfg = settings.settings_from_dict(settings_dict(dedup={"near_duplicate_threshold": 1}))
    assert cfg.dedup.near_duplicate_threshold == 1.0
    assert isinstance(cfg.dedup.near_duplicate_threshold, float)


def test_units_and_split_defaults_when_missing() -> None:
    raw = repo_settings_dict()
    del raw["units"], raw["split"]
    cfg = settings.settings_from_dict(raw)
    assert cfg.units == settings.UnitSettings(tokens_per_unit=4096)
    assert cfg.split == settings.SplitSettings(seed=20261204, n_train=1000, n_val=100, n_heldout=400)


def test_load_from_explicit_path(tmp_path: Path) -> None:
    path = tmp_path / "data.toml"
    path.write_text(toml_dumps(settings_dict(units={"tokens_per_unit": 1024})), encoding="utf-8")
    assert settings.load_settings(path).units.tokens_per_unit == 1024


def test_syntax_error_names_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("[units\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.toml"):
        settings.load_settings(path)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("units", "tokens_per_unit", True, "units.tokens_per_unit"),
        ("units", "tokens_per_unit", 0, "units.tokens_per_unit"),
        ("split", "seed", -1, "split.seed"),
        ("split", "n_val", 0, "split.n_val"),
        ("split", "n_train", 2.5, "split.n_train"),
        ("filter", "min_notes", 0, "filter.min_notes"),
        ("dedup", "shift_to_first_onset", 1, "dedup.shift_to_first_onset"),
        ("dedup", "resolution", 0, "dedup.resolution"),
        ("dedup", "merge_artist_aliases", "tak", "dedup.merge_artist_aliases"),
        ("dedup", "near_duplicate_ngram", 0, "dedup.near_duplicate_ngram"),
        ("dedup", "near_duplicate_threshold", 0, "dedup.near_duplicate_threshold"),
        ("dedup", "near_duplicate_threshold", 1.5, "dedup.near_duplicate_threshold"),
        ("dedup", "near_duplicate_threshold", True, "dedup.near_duplicate_threshold"),
        ("dedup", "near_duplicate_threshold", "0.5", "dedup.near_duplicate_threshold"),
        ("source", "extensions", ["mid"], "source.extensions"),
        ("source", "extensions", [], "source.extensions"),
        ("source", "archive_root", "../x", "source.archive_root"),
        ("source", "asset", "no_such_asset", "source.asset"),
    ],
)
def test_bad_values_name_the_key(section: str, key: str, value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        settings.settings_from_dict(settings_dict(**{section: {key: value}}))


def test_unknown_section_and_key_rejected() -> None:
    raw = repo_settings_dict()
    with pytest.raises(ValueError, match=r"\[model\]"):
        settings.settings_from_dict({**raw, "model": {}})
    with pytest.raises(ValueError, match="units.typo"):
        settings.settings_from_dict(settings_dict(units={"typo": 1}))


def test_max_notes_below_min_notes_rejected() -> None:
    with pytest.raises(ValueError, match="filter.max_notes"):
        settings.settings_from_dict(settings_dict(filter={"min_notes": 100, "max_notes": 50}))


def test_tokenizer_section_is_required() -> None:
    raw = repo_settings_dict()
    del raw["tokenizer"]
    with pytest.raises(ValueError, match=r"\[tokenizer\]"):
        settings.settings_from_dict(raw)


def test_every_tokenizer_field_is_required() -> None:
    raw = repo_settings_dict()
    del raw["tokenizer"]["config"]["use_time_signatures"]
    with pytest.raises(ValueError, match="use_time_signatures"):
        settings.settings_from_dict(raw)


def test_unknown_tokenizer_field_rejected() -> None:
    raw = repo_settings_dict()
    raw["tokenizer"]["config"]["use_magic"] = True
    with pytest.raises(ValueError, match="use_magic"):
        settings.settings_from_dict(raw)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("use_velocities", 1),
        ("num_velocities", True),
        ("pitch_range", [21]),
        ("beat_res", [[0, 4]]),
        ("beat_res", [[4, 0, 8]]),
        ("special_tokens", "PAD"),
        ("chord_unknown", "none"),
        ("time_signature_range", {"x": [4]}),
        ("chord_maps", {"maj": "0,4,7"}),
        ("default_note_duration", "0.5"),
    ],
)
def test_bad_tokenizer_values_rejected(key: str, value: object) -> None:
    raw = repo_settings_dict()
    raw["tokenizer"]["config"][key] = value
    with pytest.raises(ValueError, match=f"tokenizer.config.{key}"):
        settings.settings_from_dict(raw)


def test_representation_rules_enforced() -> None:
    raw = repo_settings_dict()
    raw["tokenizer"]["config"]["use_programs"] = True
    with pytest.raises(ValueError, match="use_programs"):
        settings.settings_from_dict(raw)
    raw = repo_settings_dict()
    raw["tokenizer"]["config"]["special_tokens"] = ["PAD", "EOS"]
    with pytest.raises(ValueError, match="BOS"):
        settings.settings_from_dict(raw)
    raw = repo_settings_dict()
    raw["tokenizer"]["tokenization"] = "TSD"
    with pytest.raises(ValueError, match="tokenizer.tokenization"):
        settings.settings_from_dict(raw)


def test_bad_remi_params_rejected() -> None:
    raw = repo_settings_dict()
    raw["tokenizer"]["remi"]["max_bar_embedding"] = "many"
    with pytest.raises(ValueError, match="tokenizer.remi.max_bar_embedding"):
        settings.settings_from_dict(raw)
    raw = repo_settings_dict()
    del raw["tokenizer"]["remi"]["add_trailing_bars"]
    with pytest.raises(ValueError, match="add_trailing_bars"):
        settings.settings_from_dict(raw)


def test_field_list_matches_installed_miditok() -> None:
    from partb.data.tokenize import load_miditok

    miditok = load_miditok()
    params = inspect.signature(miditok.TokenizerConfig.__init__).parameters
    installed = {name for name in params if name not in ("self", "kwargs")}
    assert installed == set(TOKENIZER_FIELD_KINDS)
    assert set(repo_settings_dict()["tokenizer"]["config"]) == installed


def test_settings_are_immutable() -> None:
    cfg = settings.load_settings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.units.tokens_per_unit = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        cfg.tokenizer.config["use_rests"] = True  # type: ignore[index]
    with pytest.raises(TypeError):
        cfg.tokenizer.config["chord_maps"]["maj"] = (0,)  # type: ignore[index]


def test_hash_is_stable_and_sensitive() -> None:
    first = settings.load_settings()
    second = settings.settings_from_dict(repo_settings_dict())
    assert settings.settings_hash(first) == settings.settings_hash(second)
    changed = settings.settings_from_dict(settings_dict(split={"seed": 1}))
    assert settings.settings_hash(changed) != settings.settings_hash(first)


def test_section_hash_ignores_other_sections() -> None:
    base = settings.load_settings()
    other_split = settings.settings_from_dict(settings_dict(split={"seed": 1}))
    other_dedup = settings.settings_from_dict(settings_dict(dedup={"resolution": 12}))
    assert settings.section_hash(base, "filter", "dedup") == settings.section_hash(
        other_split, "filter", "dedup"
    )
    assert settings.section_hash(base, "filter", "dedup") != settings.section_hash(
        other_dedup, "filter", "dedup"
    )


def test_settings_to_dict_round_trips() -> None:
    cfg = settings.load_settings()
    again = settings.settings_from_dict(settings.settings_to_dict(cfg))
    assert again == cfg
    assert settings.settings_hash(again) == settings.settings_hash(cfg)


def test_tokenizer_kwargs_use_miditok_types() -> None:
    kwargs = settings.tokenizer_config_kwargs(settings.load_settings().tokenizer)
    assert kwargs["beat_res"] == {(0, 4): 8, (4, 12): 4}
    assert kwargs["beat_res_rest"] == {(0, 1): 8, (1, 2): 4, (2, 12): 2}
    assert kwargs["time_signature_range"] == {8: [3, 12, 6], 4: [5, 6, 3, 2, 1, 4]}
    assert kwargs["chord_maps"]["7dom"] == (0, 4, 7, 10)
    assert kwargs["chord_unknown"] is None
    assert kwargs["pitch_range"] == (21, 109)
    assert kwargs["special_tokens"] == ["PAD", "BOS", "EOS"]
    assert kwargs["programs"] == list(range(-1, 128))
    assert set(kwargs) == set(TOKENIZER_FIELD_KINDS)
    remi = settings.remi_kwargs(settings.load_settings().tokenizer)
    assert remi == {"max_bar_embedding": None, "use_bar_end_tokens": False, "add_trailing_bars": False}


def test_repo_file_path_constant() -> None:
    assert settings.DEFAULT_SETTINGS_PATH == REPO_DATA_TOML
