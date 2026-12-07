"""Generowanie utworów eksperymentu pod modelem gotowego przebiegu.

Utwór zaczyna się od BOS. Każdy token jest losowany z rozkładu softmax z logitów podzielonych
przez temperaturę. Liczby pochodzą z experiment.n_generated, experiment.gen_length
i experiment.temperature w configs/experiment.toml.

Maska tokenów. Logity PAD, BOS i EOS dostają minus nieskończoność, więc te tokeny nie wypadają nigdy.
EOS jest zamaskowany celowo. Utwór z EOS w środku kończyłby się wcześniej niż gen_length, a log p
liczy się na stałych oknach o długości gen_length. Każdy utwór ma więc dokładnie gen_length tokenów
i przechodzi sprawdzenie utworów z logp i queue: bez BOS, bez PAD, tokeny poniżej vocab_size.

Okno kontekstu. Model nie ma pamięci podręcznej kluczy i wartości. Każdy krok liczy cały prefiks
od BOS jednym przejściem. Przy kroku t prefiks ma t tokenów, więc ostatni token powstaje z okna
o długości gen_length, a ta nie przekracza block_size. Dłuższe utwory funkcja odrzuca.

Powtarzalność. Losowanie idzie przez własny torch.Generator na urządzeniu modelu, ziarno z opcji.
Globalny stan RNG zostaje nietknięty. Generowanie jest w fp32 bez autocast, z backendem SDPA math.
Wynik zależy od ziarna, rozmiaru batcha i urządzenia, więc wszystkie trzy trafiają do opisu .json.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from partb import paths
from partb.config import MAX_SEED, Config
from partb.dataset import Vocab, load_vocab
from partb.determinism import sdpa_context
from partb.fileio import file_sha256, read_json_object, save_npy_atomic, write_json_atomic
from partb.model import GPT, load_gpt

logger = logging.getLogger(__name__)

DEFAULT_SEED = 20261207
DEFAULT_BATCH_SIZE = 25
DEFAULT_OUT_NAME = "generated.npy"
MAX_UINT16_VOCAB = 1 << 16


@dataclass(frozen=True)
class GenerateSettings:
    """Liczby generowania: liczba utworów, długość, temperatura, ziarno i rozmiar batcha."""

    count: int
    length: int
    temperature: float
    seed: int
    batch_size: int


@dataclass(frozen=True)
class GenerateOptions:
    """Opcje wywołania: ziarno, batch, urządzenie i zgoda na nadpisanie istniejącego pliku."""

    seed: int
    batch_size: int
    device: torch.device
    force: bool = False


def default_out_path() -> Path:
    """Domyślny plik wyniku: data/interim/generated.npy w katalogu danych."""
    return paths.interim_dir() / DEFAULT_OUT_NAME


def complete_run_dir(run: str | Path) -> Path:
    """Katalog ukończonego przebiegu, którego model.pt ma sha256 z manifestu."""
    text = str(run)
    run_dir = Path(text) if ("/" in text or Path(text).is_absolute()) else paths.runs_dir() / text
    if not (run_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"{run_dir}: brak manifest.json, przebieg nie jest ukończony")
    expected = read_json_object(run_dir / "manifest.json").get("model_sha256")
    model_path = run_dir / "model.pt"
    if not model_path.is_file() or file_sha256(model_path) != expected:
        raise ValueError(f"{model_path}: model_sha256 pliku różni się od manifestu, przebieg jest uszkodzony")
    return run_dir


def _validate(model: GPT, vocab: Vocab, settings: GenerateSettings) -> None:
    if vocab.vocab_size != model.vocab_size:
        raise ValueError(f"vocab_size {vocab.vocab_size} z vocab.json, a model ma {model.vocab_size}")
    if vocab.vocab_size > MAX_UINT16_VOCAB:
        raise ValueError(f"vocab_size {vocab.vocab_size} nie mieści się w uint16")
    if len({vocab.pad_id, vocab.bos_id, vocab.eos_id}) == vocab.vocab_size:
        raise ValueError("słownik nie ma zwykłych tokenów poza PAD, BOS i EOS")
    if settings.count < 1 or settings.batch_size < 1:
        raise ValueError(f"count i batch_size muszą być dodatnie: {settings.count}, {settings.batch_size}")
    if settings.length < 1:
        raise ValueError(f"length musi być dodatnie, jest {settings.length}")
    if settings.length > model.block_size:
        raise ValueError(f"length {settings.length} przekracza block_size={model.block_size}")
    if not (math.isfinite(settings.temperature) and settings.temperature > 0):
        raise ValueError(f"temperature musi być skończona i dodatnia, jest {settings.temperature}")
    if not 0 <= settings.seed <= MAX_SEED:
        raise ValueError(f"seed musi spełniać 0 <= seed <= {MAX_SEED}, jest {settings.seed}")


def _forbidden_mask(vocab: Vocab, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(vocab.vocab_size, dtype=torch.bool, device=device)
    mask[[vocab.pad_id, vocab.bos_id, vocab.eos_id]] = True
    return mask


def _sample_chunk(
    model: GPT, size: int, vocab: Vocab, settings: GenerateSettings, rng: torch.Generator
) -> torch.Tensor:
    """Jeden batch utworów [size, length] bez BOS. Prefiks liczony od nowa w każdym kroku."""
    device = next(model.parameters()).device
    forbidden = _forbidden_mask(vocab, device)
    tokens = torch.full((size, 1), vocab.bos_id, dtype=torch.long, device=device)
    for _ in range(settings.length):
        logits = model(tokens)[:, -1, :].float()
        scaled = logits.masked_fill(forbidden, float("-inf")) / settings.temperature
        probs = torch.softmax(scaled, dim=-1)
        chosen = torch.multinomial(probs, 1, generator=rng)
        tokens = torch.cat([tokens, chosen], dim=1)
    return tokens[:, 1:]


@torch.no_grad()
def sample_pieces(model: GPT, vocab: Vocab, settings: GenerateSettings, device: torch.device) -> np.ndarray:
    """Utwory uint16 [count, length] od BOS, bez BOS, PAD i EOS. Tryb modelu wraca do stanu sprzed."""
    _validate(model, vocab, settings)
    rng = torch.Generator(device=device).manual_seed(settings.seed)
    was_training = model.training
    model.eval()
    try:
        with torch.autocast(device_type=device.type, enabled=False), sdpa_context("math"):
            starts = range(0, settings.count, settings.batch_size)
            sizes = [min(settings.batch_size, settings.count - start) for start in starts]
            chunks = [_sample_chunk(model, size, vocab, settings, rng).cpu() for size in sizes]
    finally:
        model.train(was_training)
    return torch.cat(chunks, dim=0).numpy().astype(np.uint16)


def _settings_from_config(cfg: Config, options: GenerateOptions) -> GenerateSettings:
    experiment = cfg.experiment
    return GenerateSettings(
        count=experiment.n_generated,
        length=experiment.gen_length,
        temperature=experiment.temperature,
        seed=options.seed,
        batch_size=options.batch_size,
    )


def _record(run_dir: Path, settings: GenerateSettings, out: Path, device: torch.device) -> dict[str, Any]:
    manifest = read_json_object(run_dir / "manifest.json")
    return {
        "run_id": manifest.get("run_id", run_dir.name),
        "model_sha256": manifest["model_sha256"],
        "seed": settings.seed,
        "temperature": settings.temperature,
        "count": settings.count,
        "length": settings.length,
        "batch_size": settings.batch_size,
        "pieces_sha256": file_sha256(out),
        "torch_version": torch.__version__,
        "device": str(device),
        "eos_masked": True,
    }


def generate_for_run(run: str | Path, cfg: Config, out: Path, *, options: GenerateOptions) -> dict[str, Any]:
    """Generuje utwory pod modelem ukończonego przebiegu, zapisuje out i opis .json obok.

    Istniejący out wymaga options.force. Najpierw powstaje .npy, potem opis, oba atomowo.
    Zwraca opis zapisany w .json.
    """
    target = Path(out)
    record_file = target.with_suffix(".json")
    if target.suffix != ".npy":
        raise ValueError(f"{target}: plik wyniku musi mieć rozszerzenie .npy")
    if (target.exists() or record_file.exists()) and not options.force:
        raise FileExistsError(f"{target}: plik już jest. Podaj --force, żeby go nadpisać")
    run_dir = complete_run_dir(run)
    vocab = load_vocab(paths.processed_dir() / "vocab.json")
    settings = _settings_from_config(cfg, options)
    model = load_gpt(run_dir / "model.pt", cfg.model, options.device)
    pieces = sample_pieces(model, vocab, settings, options.device)
    save_npy_atomic(target, pieces)
    record = _record(run_dir, settings, target, options.device)
    write_json_atomic(record_file, record)
    logger.info("wygenerowano %d utworów po %d tokenów: %s", settings.count, settings.length, target)
    return record
