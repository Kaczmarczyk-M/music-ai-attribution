"""Testy rejestru plików do pobrania."""

from __future__ import annotations

import dataclasses

import pytest

from partb.data import registry

REPORT_NAMES = {
    "lakh_clean_midi",
    "clamp3_code",
    "clamp3_c2_weights",
    "xlm_roberta_base_model_safetensors",
    "xlm_roberta_base_config_json",
    "xlm_roberta_base_sentencepiece",
    "xlm_roberta_base_tokenizer_json",
    "xlm_roberta_base_tokenizer_config",
    "maestro_v2_midi",
    "dattri_generated_music",
    "dattri_maestro_mt_models_full",
    "dattri_maestro_mt_models_half",
    "dattri_maestro_lds_indices",
    "dattri_maestro_lds_targets",
}


def test_registry_has_every_asset_from_download_report() -> None:
    assert set(registry.asset_names()) == REPORT_NAMES


def test_lakh_entry_matches_download_report() -> None:
    lakh = registry.get_asset("lakh_clean_midi")
    assert lakh.url == "http://hog.ee.columbia.edu/craffel/lmd/clean_midi.tar.gz"
    assert lakh.sha256 == "de1bb64cbc0cf35545a05b5c3e786aa6890cfa144edffc4b827ff41bf8c33dc5"
    assert lakh.size_bytes == 234283029
    assert lakh.license == "CC BY 4.0"
    assert lakh.dest == "lakh/clean_midi.tar.gz"


def test_only_lakh_is_allowed_plain_http() -> None:
    insecure = [asset.name for asset in registry.ASSETS if asset.allow_insecure_http]
    assert insecure == ["lakh_clean_midi"]
    assert all(asset.url.startswith("https://") for asset in registry.ASSETS if not asset.allow_insecure_http)


def test_https_entry_with_exception_is_still_valid() -> None:
    https = dataclasses.replace(registry.ASSETS[0], url="https://host/file", allow_insecure_http=True)
    registry.validate_assets((https,))


def test_xlmr_names_and_paths() -> None:
    tokenizer_config = registry.get_asset("xlm_roberta_base_tokenizer_config")
    assert tokenizer_config.dest == "clamp3/xlm-roberta-base/tokenizer_config.json"
    assert tokenizer_config.size_bytes == 25
    assert tokenizer_config.url.endswith("/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089/tokenizer_config.json")
    weights = registry.get_asset("clamp3_c2_weights")
    assert weights.dest.startswith("clamp3/weights/weights_clamp3_c2_") and weights.dest.endswith(".pth")


def test_assets_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        registry.ASSETS[0].url = "http://example.invalid"  # type: ignore[misc]


def test_unknown_asset_lists_valid_names() -> None:
    with pytest.raises(ValueError, match="lakh_clean_midi"):
        registry.get_asset("nope")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dest": "../escape.bin"}, "dest"),
        ({"dest": "/abs/path.bin"}, "dest"),
        ({"sha256": "ABC"}, "sha256"),
        ({"size_bytes": 0}, "rozmiar"),
        ({"url": "ftp://host/file"}, "http"),
        ({"url": "http://host/file", "allow_insecure_http": False}, "https"),
        ({"url": "ftp://host/file", "allow_insecure_http": True}, "http"),
    ],
)
def test_validation_rejects_bad_entries(change: dict[str, object], message: str) -> None:
    bad = dataclasses.replace(registry.ASSETS[0], **change)
    with pytest.raises(ValueError, match=message):
        registry.validate_assets((bad,))


def test_validation_rejects_duplicates() -> None:
    first = registry.ASSETS[0]
    with pytest.raises(ValueError, match="unikalne"):
        registry.validate_assets((first, first))
