"""Testy ładowania i walidacji configs/experiment.toml."""

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from partb import config
from tests.helpers import DESIGN_SECTIONS, design_config, design_sections, toml_text


def test_shipped_toml_matches_experiment_design() -> None:
    cfg = config.load_config()
    assert cfg.model == config.ModelConfig(
        d_model=256, n_layer=6, n_head=8, block_size=1024, dropout=0.0, tie_embeddings=True
    )
    assert cfg.train == config.TrainConfig(
        seed=0,
        epochs=10,
        batch_size=16,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=100,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        grad_clip=1.0,
        precision="bf16",
        compile=True,
        sdpa_backend="flash",
        deterministic=True,
        log_every=50,
    )
    assert cfg.eval == config.EvalConfig(logp_batch_size=16)
    assert cfg.experiment == config.ExperimentConfig(
        seed_alt=1,
        n_random=20,
        units_removed=20,
        n_generated=100,
        gen_length=1024,
        temperature=1.0,
        n_eval_pieces=30,
        pi_threshold=2.35,
        bootstrap_resamples=10000,
        bootstrap_seed=20261204,
    )


def test_shipped_toml_equals_test_design() -> None:
    assert config.DEFAULT_CONFIG_PATH.name == "experiment.toml"
    assert config.load_config() == design_config()


def test_code_has_no_default_values() -> None:
    for cls in (config.ModelConfig, config.TrainConfig, config.EvalConfig, config.ExperimentConfig):
        with pytest.raises(TypeError):
            cls()
    with pytest.raises(TypeError):
        config.Config()  # type: ignore[call-arg]


def test_config_is_frozen() -> None:
    cfg = design_config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.train.lr = 0.5  # type: ignore[misc]


@pytest.mark.parametrize(
    ("section", "key"), [(s, k) for s, values in DESIGN_SECTIONS.items() for k in values]
)
def test_missing_key_raises_with_its_name(section: str, key: str) -> None:
    raw = design_sections()
    raw[section] = {k: v for k, v in raw[section].items() if k != key}
    with pytest.raises(ValueError, match=rf"brak klucza.*{section}\.{key}"):
        config.config_from_dict(raw)


@pytest.mark.parametrize("section", list(DESIGN_SECTIONS))
def test_missing_section_raises_with_its_name(section: str) -> None:
    raw = {name: values for name, values in design_sections().items() if name != section}
    with pytest.raises(ValueError, match=rf"\[{section}\]"):
        config.config_from_dict(raw)


def test_toml_without_a_key_fails_to_load(tmp_path: Path) -> None:
    raw = design_sections()
    raw["train"] = {k: v for k, v in raw["train"].items() if k != "grad_clip"}
    path = tmp_path / "exp.toml"
    path.write_text(toml_text(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=r"exp\.toml.*train\.grad_clip"):
        config.load_config(path)


def test_unknown_key_raises_with_its_name() -> None:
    with pytest.raises(ValueError, match=r"train\.lrr"):
        config.config_from_dict(design_sections(train={"lrr": 0.1}))


def test_unknown_section_raises_with_its_name() -> None:
    with pytest.raises(ValueError, match="optim"):
        config.config_from_dict({**design_sections(), "optim": {"lr": 0.1}})


def test_section_must_be_a_table() -> None:
    with pytest.raises(ValueError, match="model"):
        config.config_from_dict({**design_sections(), "model": 5})


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("model", "d_model", 0),
        ("model", "n_layer", -1),
        ("model", "n_head", 7),
        ("model", "block_size", "1024"),
        ("model", "dropout", 1.0),
        ("model", "tie_embeddings", 1),
        ("train", "seed", -1),
        ("train", "seed", 2**32),
        ("train", "epochs", 0),
        ("train", "batch_size", True),
        ("train", "lr", -1.0),
        ("train", "lr", float("nan")),
        ("train", "min_lr", 0.5),
        ("train", "warmup_steps", -1),
        ("train", "weight_decay", -0.1),
        ("train", "betas", [0.9]),
        ("train", "betas", [0.9, 1.0]),
        ("train", "betas", "0.9,0.95"),
        ("train", "grad_clip", -1.0),
        ("train", "precision", "fp16"),
        ("train", "compile", "yes"),
        ("train", "sdpa_backend", "xformers"),
        ("train", "deterministic", 0),
        ("train", "log_every", 0),
        ("eval", "logp_batch_size", 0),
        ("experiment", "seed_alt", -3),
        ("experiment", "n_random", 0),
        ("experiment", "units_removed", 0),
        ("experiment", "n_generated", 0),
        ("experiment", "gen_length", 2048),
        ("experiment", "temperature", 0.0),
        ("experiment", "n_eval_pieces", 101),
        ("experiment", "pi_threshold", -1.0),
        ("experiment", "bootstrap_resamples", 0),
        ("experiment", "bootstrap_seed", -1),
    ],
)
def test_invalid_value_raises_with_key_name(section: str, key: str, value: object) -> None:
    with pytest.raises(ValueError, match=rf"{section}\.{key}"):
        config.config_from_dict(design_sections(**{section: {key: value}}))


@pytest.mark.parametrize("backend", ["math", "flash", "efficient", "cudnn"])
def test_all_sdpa_backends_are_accepted(backend: str) -> None:
    assert design_config(train={"sdpa_backend": backend}).train.sdpa_backend == backend


def test_int_is_accepted_for_float_field() -> None:
    cfg = design_config(train={"lr": 1, "min_lr": 0})
    assert cfg.train.lr == 1.0
    assert isinstance(cfg.train.lr, float)


def test_betas_list_becomes_tuple() -> None:
    assert design_config(train={"betas": [0.8, 0.9]}).train.betas == (0.8, 0.9)


def test_load_config_reads_toml(tmp_path: Path) -> None:
    path = tmp_path / "exp.toml"
    path.write_text(toml_text(design_sections(train={"lr": 0.002, "compile": True})), encoding="utf-8")
    cfg = config.load_config(path)
    assert cfg.train.lr == 0.002
    assert cfg.train.compile is True


def test_load_config_bad_toml_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "broken.toml"
    path.write_text("[train\nlr = ", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.toml"):
        config.load_config(path)


def test_dict_roundtrip() -> None:
    cfg = design_config(model={"d_model": 64, "n_head": 4}, train={"seed": 3})
    assert config.config_from_dict(config.config_to_dict(cfg)) == cfg


def test_config_hash_is_sha256_of_canonical_json() -> None:
    cfg = design_config()
    canonical = json.dumps(
        config.config_to_dict(cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    assert config.config_hash(cfg) == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_config_hash_is_stable_and_sensitive() -> None:
    base = config.config_hash(design_config())
    assert base == config.config_hash(config.load_config())
    assert base != config.config_hash(design_config(train={"lr": 2e-3}))
    assert base != config.config_hash(design_config(experiment={"n_random": 21}))


def test_with_overrides_returns_new_validated_config() -> None:
    cfg = design_config()
    changed = config.with_overrides(cfg, train={"sdpa_backend": "math", "compile": False})
    assert changed.train.sdpa_backend == "math"
    assert changed.train.compile is False
    assert cfg.train.sdpa_backend == "flash"
    with pytest.raises(ValueError, match=r"train\.sdpa_backend"):
        config.with_overrides(cfg, train={"sdpa_backend": "bad"})
    with pytest.raises(ValueError, match=r"model\.unknown"):
        config.with_overrides(cfg, model={"unknown": 1})


def test_grad_clip_zero_means_no_clipping() -> None:
    assert design_config(train={"grad_clip": 0.0}).train.grad_clip == 0.0
