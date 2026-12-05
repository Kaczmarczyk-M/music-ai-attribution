"""Testy modelu GPT."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.nn import functional

from partb import model
from partb.config import ModelConfig, load_config

SMALL = ModelConfig(d_model=32, n_layer=2, n_head=4, block_size=16, dropout=0.0, tie_embeddings=True)
VOCAB = 50


def _expected_count(d: int, n_layer: int, vocab: int, block: int, tied: bool) -> int:
    layer_norms = 2 * (2 * d)
    attention = (3 * d * d + 3 * d) + (d * d + d)
    mlp = (4 * d * d + 4 * d) + (4 * d * d + d)
    head = 0 if tied else vocab * d
    return vocab * d + block * d + n_layer * (layer_norms + attention + mlp) + 2 * d + head


@pytest.mark.parametrize("vocab_size", [300, 400, 520])
def test_default_config_has_about_five_million_parameters(vocab_size: int) -> None:
    count = model.count_parameters(model.GPT(load_config().model, vocab_size))
    assert 4_500_000 <= count <= 5_500_000


def test_count_parameters_matches_architecture_formula() -> None:
    assert model.count_parameters(model.GPT(SMALL, VOCAB)) == _expected_count(32, 2, VOCAB, 16, tied=True)
    untied = replace(SMALL, tie_embeddings=False)
    assert model.count_parameters(model.GPT(untied, VOCAB)) == _expected_count(32, 2, VOCAB, 16, tied=False)


def test_tied_embeddings_share_one_tensor() -> None:
    gpt = model.GPT(SMALL, VOCAB)
    assert gpt.lm_head.weight is gpt.tok_emb.weight
    untied = model.GPT(replace(SMALL, tie_embeddings=False), VOCAB)
    assert untied.lm_head.weight is not untied.tok_emb.weight


def test_invalid_vocab_size_raises() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        model.GPT(SMALL, 0)


def test_forward_shape() -> None:
    gpt = model.GPT(SMALL, VOCAB)
    logits = gpt(torch.randint(0, VOCAB, (3, 10)))
    assert logits.shape == (3, 10, VOCAB)
    assert logits.dtype == torch.float32


def test_too_long_input_raises() -> None:
    with pytest.raises(ValueError, match="block_size"):
        model.GPT(SMALL, VOCAB)(torch.zeros(1, 17, dtype=torch.long))


def test_future_tokens_do_not_change_past_logits() -> None:
    torch.manual_seed(0)
    gpt = model.GPT(SMALL, VOCAB).eval()
    a = torch.randint(0, VOCAB, (2, 16))
    b = a.clone()
    b[:, 9:] = (b[:, 9:] + 1) % VOCAB
    with torch.no_grad():
        logits_a, logits_b = gpt(a), gpt(b)
    torch.testing.assert_close(logits_a[:, :9], logits_b[:, :9])
    assert not torch.allclose(logits_a[:, 9:], logits_b[:, 9:])


def test_attention_uses_sdpa_with_is_causal(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    real = functional.scaled_dot_product_attention

    def spy(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(model.functional, "scaled_dot_product_attention", spy)
    model.GPT(SMALL, VOCAB)(torch.zeros(1, 4, dtype=torch.long))
    assert len(calls) == SMALL.n_layer
    assert all(call.get("is_causal") is True for call in calls)


def test_initialisation_follows_gpt2_scheme() -> None:
    torch.manual_seed(0)
    gpt = model.GPT(
        ModelConfig(d_model=128, n_layer=4, n_head=4, block_size=64, dropout=0.0, tie_embeddings=True), 300
    )
    assert abs(gpt.blocks[0].attn.qkv.weight.std().item() - 0.02) < 0.002
    residual_std = 0.02 / math.sqrt(2 * 4)
    assert abs(gpt.blocks[0].mlp.proj.weight.std().item() - residual_std) < 0.001
    assert abs(gpt.blocks[1].attn.proj.weight.std().item() - residual_std) < 0.001
    assert torch.count_nonzero(gpt.blocks[0].attn.qkv.bias) == 0
    assert torch.equal(gpt.ln_f.weight, torch.ones(128))


def test_same_seed_gives_same_initialisation() -> None:
    torch.manual_seed(7)
    first = model.state_sha256(model.GPT(SMALL, VOCAB).state_dict())
    torch.manual_seed(7)
    assert model.state_sha256(model.GPT(SMALL, VOCAB).state_dict()) == first
    torch.manual_seed(8)
    assert model.state_sha256(model.GPT(SMALL, VOCAB).state_dict()) != first


def test_state_sha256_sees_the_sign_of_zero() -> None:
    state = model.GPT(SMALL, VOCAB).state_dict()
    before = model.state_sha256(state)
    changed = {name: tensor.clone() for name, tensor in state.items()}
    changed["ln_f.bias"][0] = -0.0
    assert torch.equal(changed["ln_f.bias"], state["ln_f.bias"])
    assert model.state_sha256(changed) != before
    assert model.state_sha256(state) == before


def test_load_gpt_roundtrip_keeps_weights_and_rng(tmp_path: Path) -> None:
    torch.manual_seed(0)
    gpt = model.GPT(SMALL, VOCAB)
    path = tmp_path / "model.pt"
    torch.save(gpt.state_dict(), path)
    rng_before = torch.get_rng_state()
    loaded = model.load_gpt(path, SMALL, torch.device("cpu"))
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert loaded.vocab_size == VOCAB
    assert loaded.lm_head.weight is loaded.tok_emb.weight
    assert model.state_sha256(loaded.state_dict()) == model.state_sha256(gpt.state_dict())


def test_load_gpt_with_wrong_architecture_raises(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    torch.save(model.GPT(SMALL, VOCAB).state_dict(), path)
    with pytest.raises(ValueError, match="model.pt"):
        model.load_gpt(path, replace(SMALL, d_model=64), torch.device("cpu"))
    torch.save({"something": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="tok_emb"):
        model.load_gpt(path, SMALL, torch.device("cpu"))
