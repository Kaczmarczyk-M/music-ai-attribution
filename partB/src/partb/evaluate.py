"""log p utworów pod wytrenowanym modelem.

log p utworu to suma log-prawdopodobieństw jego L tokenów przy kontekście od BOS. Liczone w fp32,
w trybie eval, bez gradientu, jednym przejściem na utwór. Sumowanie idzie w float64.
Domyślny backend SDPA to math, bo flash nie obsługuje fp32.
Utwór nie może zawierać BOS ani PAD. BOS dokleja ta funkcja, a utwór z własnym BOS dałby log p
przesuniętych tokenów zamiast wielkości z kontraktu.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from partb.config import ModelConfig
from partb.determinism import sdpa_context
from partb.fileio import save_npy_atomic
from partb.model import GPT, load_gpt

logger = logging.getLogger(__name__)


def load_pieces(path: Path) -> torch.Tensor:
    """Wczytuje .npy z utworami [N, L] bez BOS jako LongTensor."""
    array = np.load(path, allow_pickle=False)
    if array.ndim != 2 or array.shape[1] == 0 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(
            f"{path}: oczekiwano liczb całkowitych o kształcie [N, L], jest {array.dtype} {array.shape}"
        )
    if array.shape[0] == 0:
        raise ValueError(f"{path}: plik utworów jest pusty, N = 0")
    return torch.from_numpy(array.astype(np.int64))


def validate_pieces(
    pieces: torch.Tensor, *, vocab_size: int, bos_id: int, pad_id: int, max_length: int
) -> None:
    """Utwory [N, L] z tokenami słownika, bez BOS i PAD, L najwyżej max_length. Inaczej ValueError."""
    if pieces.ndim != 2 or pieces.shape[1] == 0:
        raise ValueError(f"utwory muszą mieć kształt [N, L] z L > 0, jest {tuple(pieces.shape)}")
    if pieces.is_floating_point() or pieces.is_complex():
        raise ValueError(f"utwory muszą być liczbami całkowitymi, jest {pieces.dtype}")
    if pieces.shape[1] > max_length:
        raise ValueError(f"długość utworu {pieces.shape[1]} przekracza block_size={max_length}")
    if pieces.numel() and (int(pieces.min()) < 0 or int(pieces.max()) >= vocab_size):
        raise ValueError(f"tokeny utworów spoza słownika o rozmiarze {vocab_size}")
    for name, token in (("BOS", bos_id), ("PAD", pad_id)):
        rows = torch.nonzero((pieces == token).any(dim=1)).flatten().tolist()
        if rows:
            raise ValueError(
                f"utwory {rows[:5]} zawierają token {name}={token}. Utwory zapisuj bez BOS i PAD, "
                "BOS dokleja obliczenie log p"
            )


def _validate(model: GPT, pieces: torch.Tensor, bos_id: int, pad_id: int, batch_size: int) -> None:
    if not 0 <= bos_id < model.vocab_size:
        raise ValueError(f"bos_id={bos_id} spoza słownika o rozmiarze {model.vocab_size}")
    validate_pieces(
        pieces, vocab_size=model.vocab_size, bos_id=bos_id, pad_id=pad_id, max_length=model.block_size
    )
    if batch_size < 1:
        raise ValueError(f"batch_size musi być dodatnie, jest {batch_size}")
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("log p liczy się na modelu fp32, a wagi mają inny typ")


def _chunk_logp(model: GPT, chunk: torch.Tensor, bos_id: int, sdpa_backend: str) -> np.ndarray:
    device = next(model.parameters()).device
    tokens = chunk.to(device=device, dtype=torch.long)
    bos = torch.full((tokens.shape[0], 1), bos_id, dtype=torch.long, device=device)
    inputs = torch.cat([bos, tokens[:, :-1]], dim=1)
    with torch.autocast(device_type=device.type, enabled=False), sdpa_context(sdpa_backend):
        logits = model(inputs).float()
    token_logp = torch.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return token_logp.double().sum(dim=1).cpu().numpy()


@torch.no_grad()
def logp_per_piece(
    model: GPT,
    pieces: torch.Tensor,
    bos_id: int,
    batch_size: int,
    *,
    pad_id: int,
    sdpa_backend: str = "math",
) -> np.ndarray:
    """log p każdego utworu jako float64 [N]. Tryb modelu wraca do stanu sprzed wywołania."""
    _validate(model, pieces, bos_id, pad_id, batch_size)
    was_training = model.training
    model.eval()
    try:
        chunks = [
            _chunk_logp(model, pieces[start : start + batch_size], bos_id, sdpa_backend)
            for start in range(0, pieces.shape[0], batch_size)
        ]
    finally:
        model.train(was_training)
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)


def logp_for_run(
    run_dir: Path,
    model_cfg: ModelConfig,
    pieces_path: Path,
    out_path: Path,
    *,
    bos_id: int,
    pad_id: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """log p utworów z pieces_path pod modelem run_dir/model.pt. Wynik trafia do out_path .npy."""
    if Path(out_path).suffix != ".npy":
        raise ValueError(f"{out_path}: plik wyniku musi mieć rozszerzenie .npy")
    model = load_gpt(Path(run_dir) / "model.pt", model_cfg, device)
    values = logp_per_piece(model, load_pieces(pieces_path), bos_id, batch_size, pad_id=pad_id)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    save_npy_atomic(out_path, values)
    logger.info("log p %d utworów zapisane w %s", values.shape[0], out_path)
    return values
