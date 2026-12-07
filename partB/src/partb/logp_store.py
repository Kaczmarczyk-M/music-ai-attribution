"""Wyniki log p przebiegu razem z opisem, z jakich utworów i jakiego modelu pochodzą.

Domyślny plik wyniku to <przebieg>/logp_<12 znaków sha256 utworów>.npy. Inne utwory dostają więc
inny plik i stary wynik nie udaje nowego. Obok leży opis .json z sha256 utworów, modelu i wyniku,
rozmiarem batcha i urządzeniem. Opis powstaje po pliku .npy, oba zapisane atomowo.
Wynik bez opisu albo z niezgodnym hashem jest nieważny. Analiza czyta log p tylko przez load_logp.
load_logp przyjmuje tylko wynik z batchem eval.logp_batch_size i urządzeniem z manifestu przebiegu.
Wtedy log p bazy i retreningów pochodzą z tych samych kerneli.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from partb import paths
from partb.config import Config, ModelConfig
from partb.dataset import load_vocab
from partb.evaluate import logp_for_run
from partb.fileio import file_sha256, read_json_object, write_json_atomic
from partb.train import resolve_device

logger = logging.getLogger(__name__)

PREFIX = "logp_"
HASH_CHARS = 12
RECORD_KEYS = ("logp_sha256", "pieces_path", "pieces_sha256", "model_sha256", "batch_size", "device")


@dataclass(frozen=True)
class LogpRecord:
    """Opis jednego wyniku log p. path to plik .npy z wynikiem."""

    path: Path
    logp_sha256: str
    pieces_path: str
    pieces_sha256: str
    model_sha256: str
    batch_size: int
    device: str

    def to_dict(self) -> dict[str, Any]:
        """Opis wyniku log p jako słownik bez ścieżki pliku."""
        return {key: value for key, value in asdict(self).items() if key != "path"}


def default_logp_path(run_dir: Path, pieces_sha256: str) -> Path:
    """Domyślna ścieżka wyniku log p w katalogu przebiegu, z początkiem sha256 utworów w nazwie."""
    return Path(run_dir) / f"{PREFIX}{pieces_sha256[:HASH_CHARS]}.npy"


def record_path(logp_path: Path) -> Path:
    """Ścieżka pliku .json z opisem wyniku log p, obok pliku .npy."""
    return Path(logp_path).with_suffix(".json")


def read_record(logp_path: Path) -> LogpRecord | None:
    """Opis wyniku albo None, gdy opisu nie ma. Opis z brakującym polem to ValueError."""
    path = record_path(logp_path)
    if not path.is_file():
        return None
    raw = read_json_object(path)
    missing = [key for key in RECORD_KEYS if key not in raw]
    if missing:
        raise ValueError(f"{path}: brak pól {missing}")
    return LogpRecord(Path(logp_path), *(raw[key] for key in RECORD_KEYS))


def record_problem(record: LogpRecord, *, pieces_sha256: str, model_sha256: str) -> str | None:
    """Opis niezgodności wyniku z utworami, modelem albo plikiem .npy. None, gdy wynik jest ważny."""
    if record.pieces_sha256 != pieces_sha256:
        return f"pieces_sha256 {record.pieces_sha256} zamiast {pieces_sha256}"
    if record.model_sha256 != model_sha256:
        return f"model_sha256 {record.model_sha256} zamiast {model_sha256}"
    if not record.path.is_file():
        return f"brak pliku {record.path}"
    actual = file_sha256(record.path)
    if record.logp_sha256 != actual:
        return f"logp_sha256 {record.logp_sha256}, a plik ma {actual}"
    return None


def compute_logp(
    run_dir: Path,
    model_cfg: ModelConfig,
    pieces: Path,
    out: Path,
    *,
    bos_id: int,
    pad_id: int,
    batch_size: int,
    device: torch.device,
) -> LogpRecord:
    """Liczy log p utworów pod run_dir/model.pt, zapisuje out i opis obok. Zwraca opis."""
    pieces_sha256 = file_sha256(pieces)
    model_sha256 = file_sha256(Path(run_dir) / "model.pt")
    logp_for_run(
        run_dir,
        model_cfg,
        pieces,
        out,
        bos_id=bos_id,
        pad_id=pad_id,
        batch_size=batch_size,
        device=device,
    )
    record = LogpRecord(
        path=Path(out),
        logp_sha256=file_sha256(out),
        pieces_path=str(Path(pieces).resolve()),
        pieces_sha256=pieces_sha256,
        model_sha256=model_sha256,
        batch_size=batch_size,
        device=str(device),
    )
    write_json_atomic(record_path(out), record.to_dict())
    return record


def ensure_logp(
    run_dir: Path,
    model_cfg: ModelConfig,
    pieces: Path,
    *,
    bos_id: int,
    pad_id: int,
    batch_size: int,
    device: torch.device,
) -> tuple[LogpRecord, bool]:
    """Ważny wynik log p dla tych utworów, modelu, batcha i urządzenia. True, gdy policzony teraz."""
    pieces_sha256 = file_sha256(pieces)
    out = default_logp_path(run_dir, pieces_sha256)
    record = read_record(out)
    if record is not None and (record.batch_size, record.device) == (batch_size, str(device)):
        model_sha256 = file_sha256(Path(run_dir) / "model.pt")
        problem = record_problem(record, pieces_sha256=pieces_sha256, model_sha256=model_sha256)
        if problem is None:
            return record, False
        logger.warning("%s: wynik log p nieważny, liczę od nowa: %s", out, problem)
    computed = compute_logp(
        run_dir,
        model_cfg,
        pieces,
        out,
        bos_id=bos_id,
        pad_id=pad_id,
        batch_size=batch_size,
        device=device,
    )
    return computed, True


def ensure_run_logp(run_dir: Path, *, cfg: Config, pieces: Path, device: str) -> LogpRecord:
    """ensure_logp z BOS i PAD z processed/vocab.json i batchem z cfg.eval. Tak liczy kolejka."""
    vocab = load_vocab(paths.processed_dir() / "vocab.json")
    record, computed = ensure_logp(
        run_dir,
        cfg.model,
        pieces,
        bos_id=vocab.bos_id,
        pad_id=vocab.pad_id,
        batch_size=cfg.eval.logp_batch_size,
        device=resolve_device(device),
    )
    if computed:
        logger.info("log p dla %s policzone teraz: %s", Path(run_dir).name, record.path.name)
    return record


def _queue_settings_problem(record: LogpRecord, manifest: dict[str, Any]) -> str | None:
    """Opis różnicy batcha albo urządzenia wyniku względem manifestu przebiegu. None, gdy zgodne."""
    config = manifest.get("config")
    eval_section = config.get("eval") if isinstance(config, dict) else None
    batch_size = eval_section.get("logp_batch_size") if isinstance(eval_section, dict) else None
    if record.batch_size != batch_size:
        return f"batch_size {record.batch_size}, a eval.logp_batch_size przebiegu {batch_size}"
    if record.device != manifest.get("device"):
        return f"device {record.device}, a przebieg trenował na {manifest.get('device')}"
    return None


def load_logp(run_dir: Path, pieces: Path) -> np.ndarray:
    """log p utworów z pliku pieces pod modelem przebiegu, po sprawdzeniu wszystkich hashy.

    Model musi mieć sha256 z manifest.json przebiegu. Inny plik utworów, inny model, zmieniony
    wynik albo inny batch czy urządzenie niż w przebiegu kończy się ValueError. Analiza nie odejmie
    więc log p różnych utworów ani wyników z różnych kerneli.
    """
    pieces_sha256 = file_sha256(pieces)
    out = default_logp_path(run_dir, pieces_sha256)
    record = read_record(out)
    if record is None:
        raise ValueError(f"{run_dir}: brak wyniku log p dla utworów {pieces} o sha256 {pieces_sha256}")
    manifest = read_json_object(Path(run_dir) / "manifest.json")
    manifest_model = manifest.get("model_sha256")
    model_path = Path(run_dir) / "model.pt"
    if not isinstance(manifest_model, str) or file_sha256(model_path) != manifest_model:
        raise ValueError(f"{model_path}: model_sha256 pliku różni się od manifestu przebiegu")
    problem = record_problem(record, pieces_sha256=pieces_sha256, model_sha256=manifest_model)
    problem = problem or _queue_settings_problem(record, manifest)
    if problem is not None:
        raise ValueError(f"{out}: {problem}")
    return np.load(out, allow_pickle=False)
