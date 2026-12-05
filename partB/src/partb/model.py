"""GPT dla tokenów REMI.

Architektura jak w nanoGPT: wyuczone pozycje, pre-LayerNorm, MLP 4x z GELU i wagi wyjścia
związane z embeddingiem tokenów. Uwaga przyczynowa idzie przez functional.scaled_dot_product_attention
z is_causal=True. Backend tej funkcji wybiera determinism.sdpa_context.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional

from partb.config import ModelConfig

INIT_STD = 0.02


class CausalSelfAttention(nn.Module):
    """Wielogłowicowa uwaga przyczynowa."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Samouważność z maską przyczynową dla wejścia o kształcie batch, długość, szerokość."""
        batch, length, width = x.shape
        q, k, v = self.qkv(x).split(width, dim=2)
        heads = (batch, length, self.n_head, width // self.n_head)
        q, k, v = (t.view(heads).transpose(1, 2) for t in (q, k, v))
        y = functional.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(batch, length, width)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """Warstwa 4x z GELU."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.act = nn.GELU()
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Przepuszcza wejście przez dwie warstwy liniowe z aktywacją."""
        return self.drop(self.proj(self.act(self.fc(x))))


class Block(nn.Module):
    """Blok transformera z pre-LayerNorm."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Blok transformera z dwoma połączeniami resztkowymi."""
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Model językowy na tokenach. Wejście [B, T] daje logity [B, T, vocab_size]."""

    def __init__(self, cfg: ModelConfig, vocab_size: int) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size musi być dodatnie, jest {vocab_size}")
        self.block_size = cfg.block_size
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self._init_weights(cfg.n_layer)

    def _init_weights(self, n_layer: int) -> None:
        """Inicjalizacja GPT-2: wagi z rozkładu normalnego o std 0,02, biasy zerowe.

        Projekcje rezydualne mają std 0,02 podzielone przez pierwiastek z 2L, L to liczba warstw.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(param, mean=0.0, std=INIT_STD / math.sqrt(2 * n_layer))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Zwraca logity dla indeksów tokenów o kształcie batch, długość."""
        length = idx.shape[1]
        if length > self.block_size:
            raise ValueError(f"długość wejścia {length} przekracza block_size={self.block_size}")
        positions = torch.arange(length, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


def count_parameters(model: nn.Module) -> int:
    """Liczba parametrów. Związane wagi liczą się raz."""
    return sum(param.numel() for param in model.parameters())


def state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """sha256 nazw, typów, kształtów i bajtów tensorów. Rozróżnia nawet znak zera."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().to("cpu").contiguous()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_gpt(path: Path, cfg: ModelConfig, device: torch.device) -> GPT:
    """Wczytuje model.pt. Rozmiar słownika bierze z wag. Nie zmienia globalnego stanu RNG."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "tok_emb.weight" not in state:
        raise ValueError(f"{path}: brak tok_emb.weight, to nie są wagi GPT z partb")
    with torch.random.fork_rng(devices=[]):
        model = GPT(cfg, int(state["tok_emb.weight"].shape[0]))
    try:
        model.load_state_dict(state)
    except RuntimeError as err:
        raise ValueError(f"{path}: wagi nie pasują do konfiguracji modelu: {err}") from err
    return model.to(device)
