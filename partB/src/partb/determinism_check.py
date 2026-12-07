"""Sprawdzenie determinizmu: ten sam krótki trening dwa razy, w dwóch osobnych procesach.

Każdy proces trenuje model na danych syntetycznych z ustalonego ziarna i liczy log p
16 ustalonych sekwencji. Wynik jest poprawny tylko przy identycznym sha256 parametrów
i zerowej różnicy log p. Domyślnie model jest mały i trening trwa sekundy na CPU.
Opcja real_model bierze architekturę i batch z experiment.toml.
Raport podaje backend SDPA i compile, z którymi trening naprawdę szedł. Na CPU to zawsze math bez compile.
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch

from partb.config import Config, config_to_dict, load_config, with_overrides
from partb.dataset import ProcessedData, synthetic_data
from partb.evaluate import logp_per_piece
from partb.fileio import read_json_object, save_npy_atomic, write_json_atomic
from partb.model import load_gpt
from partb.train import effective_train_config, resolve_device, train

TINY_MODEL = MappingProxyType(
    {"d_model": 64, "n_layer": 2, "n_head": 4, "block_size": 64, "dropout": 0.0, "tie_embeddings": True}
)
TINY_VOCAB = 64
REAL_VOCAB = 512
TINY_BATCH = 8
STEPS_PER_EPOCH = 4
N_VAL_UNITS = 2
N_SEQUENCES = 16
DATA_SEED = 20261204
SEQUENCE_SEED = 7
DEFAULT_STEPS = 30


@dataclass(frozen=True)
class CheckSettings:
    device: str = "auto"
    steps: int = DEFAULT_STEPS
    real_model: bool = False
    sdpa_backend: str | None = None
    compile: bool | None = None
    config_path: Path | None = None


@dataclass(frozen=True)
class WorkerResult:
    params_sha256: str
    model_sha256: str
    logp: tuple[float, ...]
    device: str
    steps: int
    sdpa_backend: str
    compile: bool


@dataclass(frozen=True)
class CheckReport:
    first: WorkerResult
    second: WorkerResult

    @property
    def max_abs_logp_diff(self) -> float:
        """Największa bezwzględna różnica log p między dwoma przebiegami, inf przy różnej liczbie wartości."""
        if len(self.first.logp) != len(self.second.logp):
            return math.inf
        return float(np.max(np.abs(np.asarray(self.first.logp) - np.asarray(self.second.logp)), initial=0.0))

    @property
    def identical(self) -> bool:
        """Prawda, gdy parametry mają ten sam hash, a log p nie różni się ani o bit."""
        return self.first.params_sha256 == self.second.params_sha256 and self.max_abs_logp_diff == 0.0


def check_config(settings: CheckSettings) -> Config:
    """Konfiguracja sprawdzenia: mały model albo model z pliku, krótki harmonogram."""
    if settings.steps < 1:
        raise ValueError(f"steps musi być dodatnie, jest {settings.steps}")
    base = load_config(settings.config_path)
    model = config_to_dict(base)["model"] if settings.real_model else dict(TINY_MODEL)
    train_overrides: dict[str, object] = {
        "batch_size": base.train.batch_size if settings.real_model else TINY_BATCH,
        "epochs": math.ceil(settings.steps / STEPS_PER_EPOCH),
        "warmup_steps": min(base.train.warmup_steps, max(1, settings.steps // 5)),
        "log_every": max(1, settings.steps // 5),
    }
    if settings.sdpa_backend is not None:
        train_overrides["sdpa_backend"] = settings.sdpa_backend
    if settings.compile is not None:
        train_overrides["compile"] = settings.compile
    experiment = {"gen_length": min(base.experiment.gen_length, int(model["block_size"]))}
    return with_overrides(base, model=model, train=train_overrides, experiment=experiment)


def check_data(cfg: Config, vocab_size: int) -> ProcessedData:
    """Dane syntetyczne: dwa okna na utwór i STEPS_PER_EPOCH batchy na epokę."""
    block = cfg.model.block_size
    return synthetic_data(
        n_train_units=STEPS_PER_EPOCH * cfg.train.batch_size // 2,
        n_val_units=N_VAL_UNITS,
        n_tokens=2 * block,
        vocab_size=vocab_size,
        block_size=block,
        seed=DATA_SEED,
    )


def check_sequences(cfg: Config, vocab_size: int) -> torch.Tensor:
    """16 ustalonych sekwencji długości block_size do porównania log p."""
    generator = torch.Generator().manual_seed(SEQUENCE_SEED)
    return torch.randint(3, vocab_size, (N_SEQUENCES, cfg.model.block_size), generator=generator)


def run_worker(settings: CheckSettings, out_dir: Path) -> WorkerResult:
    """Jeden trening sprawdzający. Zapisuje result.json i logp.npy w out_dir."""
    cfg = check_config(settings)
    vocab_size = REAL_VOCAB if settings.real_model else TINY_VOCAB
    data = check_data(cfg, vocab_size)
    removed = frozenset({data.train.row_unit_ids[0]})
    result = train(cfg, data, removed, out_dir, device=settings.device, max_steps=settings.steps)
    device = resolve_device(settings.device)
    used = effective_train_config(cfg.train, device)
    model = load_gpt(result.model_path, cfg.model, device)
    logp = logp_per_piece(
        model,
        check_sequences(cfg, vocab_size),
        data.vocab.bos_id,
        cfg.eval.logp_batch_size,
        pad_id=data.vocab.pad_id,
    )
    save_npy_atomic(out_dir / "logp.npy", logp)
    summary = {
        "params_sha256": result.params_sha256,
        "model_sha256": result.model_sha256,
        "device": result.device,
        "steps": result.steps,
        "sdpa_backend": used.sdpa_backend,
        "compile": used.compile,
    }
    write_json_atomic(out_dir / "result.json", summary)
    return read_worker_result(out_dir)


def read_worker_result(out_dir: Path) -> WorkerResult:
    """Czyta wynik procesu pomocniczego z result.json i logp.npy."""
    summary = read_json_object(out_dir / "result.json")
    logp = np.load(out_dir / "logp.npy", allow_pickle=False)
    return WorkerResult(
        params_sha256=str(summary["params_sha256"]),
        model_sha256=str(summary["model_sha256"]),
        logp=tuple(float(value) for value in logp),
        device=str(summary["device"]),
        steps=int(summary["steps"]),
        sdpa_backend=str(summary["sdpa_backend"]),
        compile=bool(summary["compile"]),
    )


def worker_command(settings: CheckSettings, out_dir: Path) -> list[str]:
    """Polecenie uruchamiające proces pomocniczy z tymi samymi ustawieniami."""
    command = [sys.executable, "-m", "partb", "check-determinism", "--worker-out", str(out_dir)]
    command += ["--device", settings.device, "--steps", str(settings.steps)]
    if settings.real_model:
        command.append("--real-model")
    if settings.sdpa_backend is not None:
        command += ["--sdpa-backend", settings.sdpa_backend]
    if settings.compile is not None:
        command.append("--compile" if settings.compile else "--no-compile")
    if settings.config_path is not None:
        command += ["--config", str(Path(settings.config_path).resolve())]
    return command


def spawn_worker(settings: CheckSettings, out_dir: Path) -> WorkerResult:
    """Uruchamia proces pomocniczy i zwraca jego wynik. Niezerowy kod wyjścia to RuntimeError."""
    completed = subprocess.run(worker_command(settings, out_dir), check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"proces sprawdzający zakończył się kodem {completed.returncode}")
    return read_worker_result(out_dir)


def run_check(settings: CheckSettings) -> CheckReport:
    """Dwa treningi w osobnych procesach i porównanie wyników."""
    with tempfile.TemporaryDirectory(prefix="partb-determinism-") as tmp:
        first = spawn_worker(settings, Path(tmp) / "first")
        second = spawn_worker(settings, Path(tmp) / "second")
    return CheckReport(first, second)


def format_report(report: CheckReport, settings: CheckSettings) -> str:
    """Tekst raportu ze sprawdzenia determinizmu do wypisania w CLI."""
    verdict = "IDENTYCZNE" if report.identical else "RÓŻNE"
    model = "z experiment.toml" if settings.real_model else "mały"
    return "\n".join(
        [
            f"check-determinism: {verdict}",
            f"urządzenie {report.first.device}, kroki {report.first.steps}, model {model}",
            f"backend SDPA {report.first.sdpa_backend}, compile {report.first.compile}",
            f"sha256 parametrów: {report.first.params_sha256[:16]} i {report.second.params_sha256[:16]}",
            f"max różnica log p na {len(report.first.logp)} sekwencjach: {report.max_abs_logp_diff:.3e}",
        ]
    )
