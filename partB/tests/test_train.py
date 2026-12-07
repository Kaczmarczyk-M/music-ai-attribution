"""Testy treningu: maskowanie usuniętych utworów, strata, kolejność batchy i determinizm."""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional

from partb import dataset, determinism, train
from partb.config import Config, with_overrides
from partb.model import GPT, state_sha256
from tests.helpers import sha256_of, tiny_config

VOCAB = dataset.Vocab(vocab_size=40, pad_id=0, bos_id=1, eos_id=2)
TRAIN_IDS = tuple(100 + 3 * i for i in range(8))
VAL_IDS = (900, 901)


def _tokens(seed: int, n_units: int = 8, n_tokens: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(3, VOCAB.vocab_size, size=(n_units, n_tokens), dtype=np.uint16)


def _data(train_tokens: np.ndarray, block_size: int = 16) -> dataset.ProcessedData:
    return dataset.ProcessedData(
        VOCAB,
        dataset.make_split("train", train_tokens, TRAIN_IDS, VOCAB, block_size),
        dataset.make_split("val", _tokens(seed=99, n_units=2), VAL_IDS, VOCAB, block_size),
        None,
    )


def _units_in_first_batches(data: dataset.ProcessedData, cfg: Config, n_batches: int) -> list[int]:
    order = dataset.batch_order(data.train.n_windows, cfg.train.seed, 0)[: n_batches * cfg.train.batch_size]
    return sorted({int(data.train.unit_ids[i]) for i in order})


def _replace_rows(tokens: np.ndarray, unit_ids: frozenset[int], seed: int) -> np.ndarray:
    rows = [TRAIN_IDS.index(unit_id) for unit_id in sorted(unit_ids)]
    shift = np.random.default_rng(seed).integers(1, 37, size=(len(rows), tokens.shape[1]))
    replaced = tokens.copy()
    replaced[rows] = (3 + (tokens[rows].astype(np.int64) - 3 + shift) % 37).astype(np.uint16)
    assert (replaced[rows] != tokens[rows]).all()
    return replaced


@pytest.mark.parametrize("tied", [True, False])
def test_removed_units_have_no_influence_on_parameters(tmp_path: Path, tied: bool) -> None:
    cfg = with_overrides(tiny_config(), model={"tie_embeddings": tied})
    base = _tokens(seed=0)
    data = _data(base)
    removed = frozenset(_units_in_first_batches(data, cfg, n_batches=2)[:2])
    replaced = _data(_replace_rows(base, removed, seed=42))

    first = train.train(cfg, data, removed, tmp_path / "a", device="cpu", max_steps=2)
    second = train.train(cfg, replaced, removed, tmp_path / "b", device="cpu", max_steps=2)
    assert first.steps == second.steps == 2
    assert first.params_sha256 == second.params_sha256
    assert first.model_sha256 == second.model_sha256

    control_a = train.train(cfg, data, frozenset(), tmp_path / "c", device="cpu", max_steps=2)
    control_b = train.train(cfg, replaced, frozenset(), tmp_path / "d", device="cpu", max_steps=2)
    assert control_a.params_sha256 != control_b.params_sha256


def test_model_never_sees_tokens_of_removed_units(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[torch.Tensor] = []

    class RecordingGPT(GPT):
        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            if self.training:
                seen.append(idx.detach().clone())
            return super().forward(idx)

    monkeypatch.setattr(train, "GPT", RecordingGPT)
    cfg = tiny_config()
    data = _data(_tokens(seed=9))
    removed = frozenset(_units_in_first_batches(data, cfg, n_batches=1)[:1])
    train.train(cfg, data, removed, tmp_path / "run", device="cpu", max_steps=2)
    kept = {
        tuple(window[:-1].tolist())
        for window, unit_id in zip(data.train.windows, data.train.unit_ids.tolist(), strict=True)
        if unit_id not in removed
    }
    rows = [row for batch in seen for row in batch]
    blank = [row for row in rows if bool((row == VOCAB.pad_id).all())]
    assert len(seen) == 2
    assert blank
    assert all(tuple(row.tolist()) in kept for row in rows if not bool((row == VOCAB.pad_id).all()))


def test_loss_without_removed_units_is_mean_cross_entropy() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 16, 40)
    targets = torch.randint(0, 40, (4, 16))
    loss = train.weighted_window_loss(logits, targets, torch.ones(4))
    expected = functional.cross_entropy(logits.reshape(-1, 40), targets.reshape(-1))
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)


def test_loss_keeps_full_batch_denominator() -> None:
    torch.manual_seed(1)
    logits = torch.randn(4, 16, 40)
    targets = torch.randint(0, 40, (4, 16))
    weights = torch.tensor([1.0, 0.0, 1.0, 0.0])
    token_ce = functional.cross_entropy(logits.reshape(-1, 40), targets.reshape(-1), reduction="none").view(
        4, 16
    )
    expected = (token_ce[0].sum() + token_ce[2].sum()) / (4 * 16)
    loss = train.weighted_window_loss(logits, targets, weights)
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)
    noisy = logits.clone()
    noisy[1] = torch.randn(16, 40) * 5
    assert torch.equal(train.weighted_window_loss(noisy, targets, weights), loss)


def test_first_logged_loss_equals_mean_ce_of_initial_model(tmp_path: Path) -> None:
    cfg = tiny_config()
    data = _data(_tokens(seed=3))
    result = train.train(cfg, data, frozenset(), tmp_path / "run", device="cpu", max_steps=1)
    determinism.configure(cfg.train.seed, cfg.train.deterministic)
    model = GPT(cfg.model, VOCAB.vocab_size)
    first = dataset.batch_order(data.train.n_windows, cfg.train.seed, 0)[: cfg.train.batch_size]
    batch = data.train.windows[first]
    with torch.no_grad():
        logits = model(batch[:, :-1])
    expected = functional.cross_entropy(logits.reshape(-1, VOCAB.vocab_size), batch[:, 1:].reshape(-1)).item()
    assert result.logged[0].step == 1
    assert result.logged[0].loss == pytest.approx(expected, rel=1e-6)


def test_batch_order_and_schedule_do_not_depend_on_removed(tmp_path: Path) -> None:
    cfg = tiny_config(epochs=2)
    data = _data(_tokens(seed=4))
    removed = frozenset(TRAIN_IDS[1:4])
    plain = train.train(cfg, data, frozenset(), tmp_path / "plain", device="cpu")
    masked = train.train(cfg, data, removed, tmp_path / "masked", device="cpu")
    assert plain.batches_sha256 == masked.batches_sha256
    assert plain.steps == masked.steps == 8
    assert [(log.step, log.lr) for log in plain.logged] == [(log.step, log.lr) for log in masked.logged]
    assert plain.params_sha256 != masked.params_sha256


def test_train_run_takes_seed_and_removed_from_the_spec(tmp_path: Path) -> None:
    cfg = tiny_config()
    data = _data(_tokens(seed=0))
    removed = [TRAIN_IDS[5], TRAIN_IDS[1]]
    got = train.train_run(cfg, data, seed=9, removed=removed, run_dir=tmp_path / "a", device="cpu")
    expected = train.train(
        with_overrides(cfg, train={"seed": 9}), data, frozenset(removed), tmp_path / "b", device="cpu"
    )
    assert got.params_sha256 == expected.params_sha256
    assert got.batches_sha256 == expected.batches_sha256


def test_same_seed_is_bitwise_reproducible_and_seeds_differ(tmp_path: Path) -> None:
    cfg = tiny_config()
    data = _data(_tokens(seed=5))
    removed = frozenset({TRAIN_IDS[0]})
    first = train.train(cfg, data, removed, tmp_path / "a", device="cpu")
    second = train.train(cfg, data, removed, tmp_path / "b", device="cpu")
    assert first.params_sha256 == second.params_sha256
    assert first.model_sha256 == second.model_sha256
    assert first.val_loss == second.val_loss
    other = train.train(with_overrides(cfg, train={"seed": 1}), data, removed, tmp_path / "c", device="cpu")
    assert other.params_sha256 != first.params_sha256
    assert other.batches_sha256 != first.batches_sha256


def test_train_writes_model_tensorboard_and_frozen_result(tmp_path: Path) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg = tiny_config(epochs=2)
    run_dir = tmp_path / "run"
    result = train.train(cfg, _data(_tokens(seed=6)), frozenset(), run_dir, device="cpu")
    assert result.model_path == run_dir / "model.pt"
    assert result.model_sha256 == sha256_of(result.model_path)
    assert state_sha256(torch.load(result.model_path, weights_only=True)) == result.params_sha256
    assert result.steps == 8
    assert len(result.epoch_train_losses) == len(result.epoch_val_losses) == 2
    assert result.val_loss == result.epoch_val_losses[-1]
    assert all(math.isfinite(x) for x in (*result.epoch_train_losses, *result.epoch_val_losses))
    assert result.final_train_loss == result.logged[-1].loss
    assert result.device == "cpu"
    accumulator = EventAccumulator(str(run_dir / "tb"))
    accumulator.Reload()
    tags = set(accumulator.Tags()["scalars"])
    assert {"train/loss", "train/lr", "val/loss"} <= tags
    assert len(accumulator.Scalars("val/loss")) == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.steps = 0  # type: ignore[misc]


def test_removed_id_outside_train_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="12345"):
        train.train(tiny_config(), _data(_tokens(seed=7)), frozenset({12345}), tmp_path / "x", device="cpu")


def test_non_finite_loss_stops_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = train.weighted_window_loss

    def broken(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return real(logits, targets, weights) * float("nan")

    monkeypatch.setattr(train, "weighted_window_loss", broken)
    with pytest.raises(FloatingPointError, match="krok"):
        train.train(tiny_config(), _data(_tokens(seed=8)), frozenset(), tmp_path / "x", device="cpu")


def test_plan_steps() -> None:
    plan = train.plan_steps(n_windows=18, batch_size=4, epochs=3)
    assert (plan.steps_per_epoch, plan.total_steps, plan.epochs) == (4, 12, 3)
    assert train.plan_steps(18, 4, 3, max_steps=5) == train.StepPlan(
        steps_per_epoch=4, total_steps=5, epochs=2
    )
    with pytest.raises(ValueError, match="batch_size"):
        train.plan_steps(3, 4, 1)
    with pytest.raises(ValueError, match="max_steps"):
        train.plan_steps(18, 4, 1, max_steps=0)


def test_lr_schedule_warmup_then_cosine_to_min_lr() -> None:
    tcfg = dataclasses.replace(tiny_config().train, lr=1e-3, min_lr=1e-4, warmup_steps=10)
    total = 111
    assert train.lr_at(0, total, tcfg) == pytest.approx(1e-4)
    assert train.lr_at(9, total, tcfg) == pytest.approx(1e-3)
    assert train.lr_at(10, total, tcfg) == pytest.approx(1e-3)
    assert train.lr_at(60, total, tcfg) == pytest.approx(0.5 * (1e-3 + 1e-4))
    assert train.lr_at(total - 1, total, tcfg) == pytest.approx(1e-4)
    after_warmup = [train.lr_at(step, total, tcfg) for step in range(10, total)]
    assert all(a >= b for a, b in zip(after_warmup, after_warmup[1:], strict=False))
    no_warmup = dataclasses.replace(tiny_config().train, lr=1e-3, min_lr=1e-4, warmup_steps=0)
    assert train.lr_at(0, 5, no_warmup) == pytest.approx(1e-3)


def test_autocast_is_only_used_on_cuda() -> None:
    with train.autocast_context(torch.device("cpu"), "bf16"):
        product = torch.ones(2, 2) @ torch.ones(2, 2)
    assert product.dtype == torch.float32


def test_resolve_device() -> None:
    assert train.resolve_device("cpu") == torch.device("cpu")
    assert train.resolve_device("auto").type in {"cpu", "cuda"}
    with pytest.raises(ValueError, match="tpu"):
        train.resolve_device("tpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            train.resolve_device("cuda")


def test_optimizer_decays_only_matrices() -> None:
    model = GPT(tiny_config().model, VOCAB.vocab_size)
    optimizer = train.build_optimizer(model, dataclasses.replace(tiny_config().train, weight_decay=0.1))
    decayed, plain = optimizer.param_groups
    assert decayed["weight_decay"] == 0.1 and plain["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decayed["params"])
    assert all(p.dim() < 2 for p in plain["params"])
    assert len(decayed["params"]) + len(plain["params"]) == len(list(model.parameters()))


def test_model_is_saved_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Przerwany zapis model.pt nie zostawia uciętego pliku pod docelową nazwą."""
    real_save = torch.save

    def half_save(obj: object, target: object) -> None:
        real_save({"x": torch.zeros(1)}, target)
        raise OSError("zasilanie odcięte w trakcie zapisu")

    monkeypatch.setattr(train.torch, "save", half_save)
    run_dir = tmp_path / "run"
    with pytest.raises(OSError, match="zasilanie"):
        train.train(tiny_config(), _data(_tokens(seed=10)), frozenset(), run_dir, device="cpu", max_steps=1)
    assert not (run_dir / "model.pt").exists()
    assert not [p.name for p in run_dir.iterdir() if p.name.startswith(".model.pt")]


def test_grad_norm_is_logged_per_step_and_clipping_is_counted(tmp_path: Path) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    data = _data(_tokens(seed=11))
    run_dir = tmp_path / "run"
    result = train.train(tiny_config(epochs=2, grad_clip=1.0), data, frozenset(), run_dir, device="cpu")
    accumulator = EventAccumulator(str(run_dir / "tb"))
    accumulator.Reload()
    norms = [event.value for event in accumulator.Scalars("train/grad_norm")]
    assert [event.step for event in accumulator.Scalars("train/grad_norm")] == list(range(1, 9))
    assert all(math.isfinite(norm) and norm > 0 for norm in norms)
    assert result.grad_clip == 1.0
    assert len(result.clipped_per_epoch) == len(result.max_grad_norm_per_epoch) == 2
    assert sum(result.clipped_per_epoch) == sum(norm > 1.0 for norm in norms)
    assert max(result.max_grad_norm_per_epoch) == pytest.approx(max(norms), rel=1e-6)

    tight = train.train(tiny_config(grad_clip=1e-9), data, frozenset(), tmp_path / "tight", device="cpu")
    assert sum(tight.clipped_per_epoch) == tight.steps


def test_grad_clip_zero_switches_clipping_off(tmp_path: Path) -> None:
    data = _data(_tokens(seed=12))
    off = train.train(tiny_config(grad_clip=0.0), data, frozenset(), tmp_path / "off", device="cpu")
    huge = train.train(tiny_config(grad_clip=1e9), data, frozenset(), tmp_path / "huge", device="cpu")
    clipped = train.train(tiny_config(grad_clip=1e-3), data, frozenset(), tmp_path / "c", device="cpu")
    assert off.clipped_per_epoch == (0,) and huge.clipped_per_epoch == (0,)
    assert off.params_sha256 == huge.params_sha256
    assert off.params_sha256 != clipped.params_sha256


def test_flash_and_compile_fall_back_on_cpu(caplog: pytest.LogCaptureFixture) -> None:
    cfg = with_overrides(tiny_config(), train={"sdpa_backend": "flash", "compile": True})
    with caplog.at_level("INFO", logger="partb.train"):
        effective = train.effective_train_config(cfg.train, torch.device("cpu"))
    assert effective.sdpa_backend == "math"
    assert effective.compile is False
    assert cfg.train.sdpa_backend == "flash"
    assert "flash" in caplog.text and "math" in caplog.text
    assert train.effective_train_config(cfg.train, torch.device("cuda")) is cfg.train


def test_train_with_flash_and_compile_config_runs_on_cpu(tmp_path: Path) -> None:
    cfg = with_overrides(tiny_config(epochs=1), train={"sdpa_backend": "flash", "compile": True})
    result = train.train(cfg, _data(_tokens(0)), frozenset(), tmp_path / "r", device="cpu")
    assert result.steps > 0
