"""Globalne embeddingi symboliczne CLaMP 3 dla plików MIDI.

Kroki powtarzają oficjalną ścieżkę dla MIDI: preprocessing/midi/batch_midi2mtf.py z flagą
--m3_compatible, potem code/extract_clamp3.py z --get_global. Model składam jak extract_clamp3.py.
Różnice są trzy. Wagi i XLM-RoBERTa idą z plików lokalnych, bez sieci. Wagi M3 się nie ładują,
bo i tak nadpisuje je checkpoint CLaMP 3. Błąd pliku przerywa pracę zamiast trafić do logu.
Embedding pliku to średnia globalnych cech segmentów po 512 łatkach ważona długością segmentu.
Ostatni segment to ostatnie 512 łatek, tak jak w oficjalnym kodzie.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from clamp3_tool.source import THIRD_PARTY_DIR, Official

logger = logging.getLogger(__name__)

OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}


@dataclass(frozen=True)
class Embeddings:
    """Wynik embed_files: macierz [N, D] float32 w kolejności plików i liczby łatek MTF."""

    vectors: np.ndarray
    n_patches: tuple[int, ...]
    seconds_model: float
    seconds_files: float
    checkpoint_epoch: int | None


def set_offline() -> None:
    """Wyłącza sieć w huggingface_hub i transformers. Wołać przed importem transformers.

    Bez ustawionego HF_HOME pamięć podręczna Hugging Face trafia do third_party/hf_home,
    więc narzędzie nie zmienia wspólnego katalogu ~/.cache/huggingface.
    """
    for key, value in OFFLINE_ENV.items():
        os.environ[key] = value
    os.environ.setdefault("HF_HOME", str(THIRD_PARTY_DIR / "hf_home"))


def midi_to_mtf(official: Official, path: Path) -> str:
    """Tekst MTF z oficjalnej funkcji load_midi z m3_compatible=True."""
    text = official.midi2mtf.load_midi(str(path), True)
    if not text:
        raise ValueError(f"{path}: pusta konwersja MIDI na MTF")
    return text


def build_model(official: Official, weights: Path, text_model: Path, device: str) -> tuple[Any, int | None]:
    """Model CLaMP3Model z konfiguracją z extract_clamp3.py i wagami z pliku. Zwraca model i epokę."""
    import torch
    from transformers import BertConfig

    cfg = official.config
    audio_config = BertConfig(
        vocab_size=1,
        hidden_size=cfg.AUDIO_HIDDEN_SIZE,
        num_hidden_layers=cfg.AUDIO_NUM_LAYERS,
        num_attention_heads=cfg.AUDIO_HIDDEN_SIZE // 64,
        intermediate_size=cfg.AUDIO_HIDDEN_SIZE * 4,
        max_position_embeddings=cfg.MAX_AUDIO_LENGTH,
    )
    symbolic_config = BertConfig(
        vocab_size=1,
        hidden_size=cfg.M3_HIDDEN_SIZE,
        num_hidden_layers=cfg.PATCH_NUM_LAYERS,
        num_attention_heads=cfg.M3_HIDDEN_SIZE // 64,
        intermediate_size=cfg.M3_HIDDEN_SIZE * 4,
        max_position_embeddings=cfg.PATCH_LENGTH,
    )
    model = official.utils.CLaMP3Model(
        audio_config=audio_config,
        symbolic_config=symbolic_config,
        text_model_name=str(text_model),
        hidden_size=cfg.CLAMP3_HIDDEN_SIZE,
        load_m3=False,
    )
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model = model.to(device)
    model.eval()
    epoch = checkpoint.get("epoch")
    logger.info("wagi CLaMP 3 z epoki %s, min_eval_loss %s", epoch, checkpoint.get("min_eval_loss"))
    return model, None if epoch is None else int(epoch)


def global_feature(official: Official, model: Any, patchilizer: Any, mtf: str, device: str) -> np.ndarray:
    """Globalna cecha jednego tekstu MTF, jak extract_feature z get_global=True."""
    import torch

    cfg = official.config
    length = cfg.PATCH_LENGTH
    patches = torch.tensor(patchilizer.encode(mtf, add_special_patches=True))
    segments = [patches[start : start + length] for start in range(0, len(patches), length)]
    segments[-1] = patches[-length:]
    features = []
    for segment in segments:
        fill = length - segment.size(0)
        masks = torch.cat((torch.ones(segment.size(0)), torch.zeros(fill)))
        pad = torch.ones((fill, cfg.PATCH_SIZE)).long() * patchilizer.pad_token_id
        padded = torch.cat((segment, pad), 0)
        features.append(
            model.get_symbolic_features(
                symbolic_inputs=padded.unsqueeze(0).to(device),
                symbolic_masks=masks.unsqueeze(0).to(device),
                get_global=True,
            )
        )
    full, remain = divmod(len(patches), length)
    weights = torch.tensor([length] * full + ([remain] if remain else []), device=device).view(-1, 1)
    stacked = torch.concat(features, 0) * weights
    return (stacked.sum(dim=0) / weights.sum()).float().cpu().numpy()


def count_patches(patchilizer: Any, mtf: str) -> int:
    """Liczba łatek M3 razem z łatkami BOS i EOS."""
    return len(patchilizer.encode(mtf, add_special_patches=True))


def embed_files(
    official: Official, paths: Sequence[Path], weights: Path, text_model: Path, device: str
) -> Embeddings:
    """Embeddingi globalne dla plików MIDI w podanej kolejności."""
    import torch

    start = time.perf_counter()
    model, epoch = build_model(official, weights, text_model, device)
    patchilizer = official.utils.M3Patchilizer()
    loaded = time.perf_counter()
    vectors = []
    counts = []
    with torch.no_grad():
        for number, path in enumerate(paths):
            try:
                mtf = midi_to_mtf(official, path)
                vectors.append(global_feature(official, model, patchilizer, mtf, device))
            except Exception as err:
                raise RuntimeError(f"{path}: nie udało się policzyć embeddingu: {err}") from err
            counts.append(count_patches(patchilizer, mtf))
            if (number + 1) % 100 == 0:
                logger.info("embeddingi: %d z %d", number + 1, len(paths))
    done = time.perf_counter()
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, 0), np.float32)
    return Embeddings(matrix, tuple(counts), loaded - start, done - loaded, epoch)
