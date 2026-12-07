"""Testy generowania utworów eksperymentu: komenda generate i funkcje z partb.generate."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from partb import generate, harness, logp_store
from partb.__main__ import build_parser, main
from partb.dataset import Vocab
from partb.evaluate import load_pieces, validate_pieces
from partb.fileio import file_sha256
from partb.model import GPT
from tests.helpers import BOS_ID, EOS_ID, PAD_ID, SyntheticProcessed, tiny_config, write_tiny_config

VOCAB = Vocab(vocab_size=40, pad_id=PAD_ID, bos_id=BOS_ID, eos_id=EOS_ID)
CPU = torch.device("cpu")
BLOCK = 16
SPECIALS = (PAD_ID, BOS_ID, EOS_ID)


def _model(seed: int = 0) -> GPT:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = GPT(tiny_config().model, VOCAB.vocab_size)
    return model.eval()


def _settings(**changes: object) -> generate.GenerateSettings:
    base = {"count": 7, "length": BLOCK, "temperature": 1.0, "seed": 5, "batch_size": 3}
    return generate.GenerateSettings(**{**base, **changes})


def _sample(model: GPT, **changes: object) -> np.ndarray:
    return generate.sample_pieces(model, VOCAB, _settings(**changes), CPU)


def _boost_specials(model: GPT) -> list[int]:
    """Podbija logity PAD, BOS i EOS tak, że bez maski model wybierałby tylko je. Zwraca długości wejść."""
    boost = torch.zeros(VOCAB.vocab_size)
    boost[list(SPECIALS)] = 1e4
    original = model.forward
    seen: list[int] = []

    def forward(idx: torch.Tensor) -> torch.Tensor:
        seen.append(int(idx.shape[1]))
        return original(idx) + boost

    model.forward = forward  # type: ignore[method-assign]
    return seen


def test_sample_pieces_shape_dtype_and_range() -> None:
    pieces = _sample(_model())
    assert pieces.shape == (7, BLOCK)
    assert pieces.dtype == np.uint16
    assert int(pieces.max()) < VOCAB.vocab_size


def test_sample_pieces_never_emit_special_tokens_even_when_model_prefers_them() -> None:
    model = _model()
    _boost_specials(model)
    pieces = _sample(model)
    assert not np.isin(pieces, SPECIALS).any()
    validate_pieces(
        torch.from_numpy(pieces.astype(np.int64)),
        vocab_size=VOCAB.vocab_size,
        bos_id=BOS_ID,
        pad_id=PAD_ID,
        max_length=BLOCK,
    )


def test_sample_pieces_context_starts_at_bos_and_never_exceeds_block_size() -> None:
    model = _model()
    seen = _boost_specials(model)
    _sample(model, count=3, batch_size=3)
    assert seen == list(range(1, BLOCK + 1))
    assert max(seen) <= model.block_size


def test_sample_pieces_first_token_is_predicted_from_bos_only() -> None:
    model = _model()
    contexts: list[torch.Tensor] = []
    original = model.forward

    def forward(idx: torch.Tensor) -> torch.Tensor:
        contexts.append(idx.clone())
        return original(idx)

    model.forward = forward  # type: ignore[method-assign]
    pieces = _sample(model, count=2, batch_size=2)
    assert contexts[0].tolist() == [[BOS_ID], [BOS_ID]]
    last = contexts[-1]
    assert last.shape == (2, BLOCK)
    assert last[:, 0].tolist() == [BOS_ID, BOS_ID]
    np.testing.assert_array_equal(last[:, 1:].numpy(), pieces[:, :-1])


def test_sample_pieces_same_seed_gives_same_pieces() -> None:
    first = _sample(_model())
    second = _sample(_model())
    np.testing.assert_array_equal(first, second)


def test_sample_pieces_different_seed_gives_different_pieces() -> None:
    assert not np.array_equal(_sample(_model(), seed=1), _sample(_model(), seed=2))


def test_sample_pieces_does_not_touch_global_rng() -> None:
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    _sample(_model())
    assert torch.equal(torch.rand(3), expected)


def test_sample_pieces_low_temperature_is_greedy_and_ignores_seed() -> None:
    first = _sample(_model(), temperature=1e-4, seed=1)
    second = _sample(_model(), temperature=1e-4, seed=2)
    np.testing.assert_array_equal(first, second)


def test_sample_pieces_keeps_model_mode() -> None:
    model = _model().train()
    _sample(model)
    assert model.training


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"length": BLOCK + 1}, "block_size"),
        ({"length": 0}, "length"),
        ({"count": 0}, "count"),
        ({"temperature": 0.0}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"batch_size": 0}, "batch_size"),
        ({"seed": -1}, "seed"),
    ],
)
def test_sample_pieces_rejects_bad_settings(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _sample(_model(), **changes)


def test_sample_pieces_rejects_vocab_that_does_not_match_model() -> None:
    wrong = Vocab(vocab_size=41, pad_id=PAD_ID, bos_id=BOS_ID, eos_id=EOS_ID)
    with pytest.raises(ValueError, match="vocab_size"):
        generate.sample_pieces(_model(), wrong, _settings(), CPU)


def test_sample_pieces_rejects_vocab_without_ordinary_tokens() -> None:
    only_specials = Vocab(vocab_size=3, pad_id=0, bos_id=1, eos_id=2)
    with torch.random.fork_rng(devices=[]):
        small = GPT(tiny_config().model, 3)
    with pytest.raises(ValueError, match="zwykłych tokenów"):
        generate.sample_pieces(small, only_specials, _settings(), CPU)


def _train(tmp_path: Path, run_id: str = "gen") -> tuple[Path, list[str]]:
    config = write_tiny_config(tmp_path / "tiny.toml")
    spec = tmp_path / f"{run_id}.json"
    spec.write_text(json.dumps({"run_id": run_id, "seed": 0}), encoding="utf-8")
    common = ["--config", str(config), "--device", "cpu"]
    assert main(["train", "--spec", str(spec), *common]) == 0
    return harness.paths.runs_dir() / run_id, common


def test_generate_command_writes_pieces_and_record(processed: SyntheticProcessed, tmp_path: Path) -> None:
    run_dir, common = _train(tmp_path)
    out = tmp_path / "out" / "generated.npy"
    assert main(["generate", "--run", "gen", "--out", str(out), "--seed", "11", *common]) == 0
    pieces = np.load(out, allow_pickle=False)
    assert pieces.shape == (100, BLOCK)
    assert pieces.dtype == np.uint16
    validate_pieces(
        load_pieces(out),
        vocab_size=processed.vocab_size,
        bos_id=BOS_ID,
        pad_id=PAD_ID,
        max_length=BLOCK,
    )
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["run_id"] == "gen"
    assert record["model_sha256"] == file_sha256(run_dir / "model.pt")
    assert record["model_sha256"] == json.loads((run_dir / "manifest.json").read_text())["model_sha256"]
    assert record["seed"] == 11
    assert record["temperature"] == 1.0
    assert (record["count"], record["length"]) == (100, BLOCK)
    assert record["pieces_sha256"] == file_sha256(out)
    assert record["torch_version"] == torch.__version__
    assert record["device"] == "cpu"
    assert not list(out.parent.glob(".*.tmp"))


def test_generate_command_is_reproducible_across_runs(processed: SyntheticProcessed, tmp_path: Path) -> None:
    _, common = _train(tmp_path)
    first, second, other = (tmp_path / name for name in ("a.npy", "b.npy", "c.npy"))
    assert main(["generate", "--run", "gen", "--out", str(first), "--seed", "3", *common]) == 0
    assert main(["generate", "--run", "gen", "--out", str(second), "--seed", "3", *common]) == 0
    assert main(["generate", "--run", "gen", "--out", str(other), "--seed", "4", *common]) == 0
    assert file_sha256(first) == file_sha256(second)
    assert file_sha256(first) != file_sha256(other)


def test_generate_command_default_seed_is_recorded(processed: SyntheticProcessed, tmp_path: Path) -> None:
    _, common = _train(tmp_path)
    out = tmp_path / "g.npy"
    assert main(["generate", "--run", "gen", "--out", str(out), *common]) == 0
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["seed"] == generate.DEFAULT_SEED


def test_generated_pieces_are_accepted_by_logp(processed: SyntheticProcessed, tmp_path: Path) -> None:
    run_dir, common = _train(tmp_path)
    out = tmp_path / "g.npy"
    assert main(["generate", "--run", "gen", "--out", str(out), *common]) == 0
    assert main(["logp", "--run", "gen", "--pieces", str(out), *common]) == 0
    assert logp_store.load_logp(run_dir, out).shape == (100,)


def test_generate_command_refuses_unfinished_run(
    processed: SyntheticProcessed, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (harness.paths.runs_dir() / "half").mkdir(parents=True)
    out = tmp_path / "g.npy"
    config = write_tiny_config(tmp_path / "tiny.toml")
    argv = ["generate", "--run", "half", "--out", str(out), "--config", str(config), "--device", "cpu"]
    assert main(argv) == 1
    assert "manifest" in capsys.readouterr().err
    assert not out.exists()


def test_generate_command_refuses_model_that_differs_from_manifest(
    processed: SyntheticProcessed, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir, common = _train(tmp_path)
    (run_dir / "model.pt").write_bytes(b"")
    out = tmp_path / "g.npy"
    assert main(["generate", "--run", "gen", "--out", str(out), *common]) == 1
    assert "model_sha256" in capsys.readouterr().err
    assert not out.exists()


def test_generate_command_does_not_overwrite_without_force(
    processed: SyntheticProcessed, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, common = _train(tmp_path)
    out = tmp_path / "g.npy"
    assert main(["generate", "--run", "gen", "--out", str(out), "--seed", "1", *common]) == 0
    before = file_sha256(out)
    assert main(["generate", "--run", "gen", "--out", str(out), "--seed", "2", *common]) == 1
    assert "--force" in capsys.readouterr().err
    assert file_sha256(out) == before
    assert main(["generate", "--run", "gen", "--out", str(out), "--seed", "2", "--force", *common]) == 0
    assert file_sha256(out) != before


def test_generate_command_default_out_is_interim_dir(
    processed: SyntheticProcessed, partb_env: object, tmp_path: Path
) -> None:
    args = build_parser().parse_args(["generate"])
    assert args.run == "base"
    assert args.out is None
    _, common = _train(tmp_path, run_id="base")
    assert main(["generate", *common]) == 0
    assert (generate.paths.interim_dir() / "generated.npy").is_file()
    assert (generate.paths.interim_dir() / "generated.json").is_file()


def test_generate_uses_experiment_section_numbers(processed: SyntheticProcessed, tmp_path: Path) -> None:
    run_dir, _ = _train(tmp_path)
    cfg = tiny_config()
    out = tmp_path / "g.npy"
    record = generate.generate_for_run(
        run_dir, cfg, out, options=generate.GenerateOptions(seed=1, batch_size=50, device=CPU)
    )
    assert (record["count"], record["length"], record["temperature"]) == (
        cfg.experiment.n_generated,
        cfg.experiment.gen_length,
        cfg.experiment.temperature,
    )
    assert record["batch_size"] == 50
