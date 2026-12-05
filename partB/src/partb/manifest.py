"""Manifest przebiegu: skąd pochodzi wynik i jak go odtworzyć.

Manifest ma hashe specyfikacji, konfiguracji, danych, kodu treningu, modelu i wyniku log p, commit
gita z flagą zmian i hashem diffu, wersje torch i CUDA, nazwę urządzenia, ustawienia determinizmu,
statystykę przycinania gradientu i czasy w UTC. Pole config to konfiguracja z pliku.
Ziarno przebiegu jest w polu seed i w specyfikacji.

Pola z PROVENANCE_KEYS muszą się zgadzać z bieżącym stanem, żeby kolejka uznała gotowy przebieg.
Inaczej gotowy przebieg pochodzi z innego kodu, środowiska, konfiguracji albo danych.
"""

from __future__ import annotations

import hashlib
import logging
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from partb import determinism, paths
from partb.code_hash import code_sha256
from partb.config import Config, config_hash, config_to_dict
from partb.fileio import file_sha256, read_json_object
from partb.train import TrainResult, resolve_device

logger = logging.getLogger(__name__)

GIT_TIMEOUT_S = 30
PROVENANCE_KEYS = (
    "config_hash",
    "data_manifest_sha256",
    "code_sha256",
    "torch_version",
    "cuda_version",
    "device_name",
)


class RunConflictError(RuntimeError):
    """Katalog przebiegu należy do innej specyfikacji, konfiguracji, danych, kodu albo środowiska."""


@dataclass(frozen=True)
class LogpOutput:
    path: Path
    sha256: str
    pieces_path: Path
    pieces_sha256: str


@dataclass(frozen=True)
class RunTiming:
    started_utc: str
    finished_utc: str
    duration_s: float


def utc_now() -> str:
    """Bieżący czas UTC jako tekst ISO 8601 z dokładnością do sekundy."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=GIT_TIMEOUT_S
    )
    return completed.stdout.strip()


def git_state(root: Path) -> tuple[str | None, bool | None]:
    """Commit HEAD i flaga niezacommitowanych zmian w root. Bez gita albo poza repo: None, None."""
    try:
        commit = _git(root, "rev-parse", "HEAD")
        dirty = bool(_git(root, "status", "--porcelain", "--", "."))
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as err:
        logger.warning("brak informacji z gita dla %s: %s", root, err)
        return None, None
    return commit, dirty


def git_diff_sha256(root: Path) -> str | None:
    """sha256 wyniku git diff HEAD dla root. Bez gita albo poza repo: None."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "diff", "HEAD", "--binary", "--", "."],
            capture_output=True,
            check=True,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as err:
        logger.warning("brak diffu z gita dla %s: %s", root, err)
        return None
    return hashlib.sha256(completed.stdout).hexdigest()


def device_name(device: str) -> str:
    """Nazwa urządzenia do manifestu: karta CUDA albo opis procesora."""
    if device.startswith("cuda"):
        return torch.cuda.get_device_name(torch.device(device))
    return " ".join(part for part in ("cpu", platform.machine(), platform.processor()) if part)


def current_provenance(cfg: Config, device: str) -> dict[str, str | None]:
    """Bieżące wartości PROVENANCE_KEYS dla konfiguracji cfg i urządzenia device."""
    data_manifest = paths.processed_dir() / "manifest.json"
    return {
        "config_hash": config_hash(cfg),
        "data_manifest_sha256": file_sha256(data_manifest) if data_manifest.is_file() else None,
        "code_sha256": code_sha256(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": device_name(str(resolve_device(device))),
    }


def check_provenance(run_dir: Path, expected: Mapping[str, str | None]) -> None:
    """RunConflictError, gdy manifest gotowego przebiegu różni się od expected w którymś polu."""
    manifest = read_json_object(Path(run_dir) / "manifest.json")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RunConflictError(
                f"{run_dir}: {key} w manifeście to {manifest.get(key)}, a bieżące {value}. "
                "Gotowy przebieg pochodzi z innej konfiguracji, danych, kodu albo środowiska. "
                "Przywróć je albo przenieś ten przebieg ręcznie."
            )


def _grad_clip_summary(result: TrainResult) -> dict[str, Any]:
    return {
        "threshold": result.grad_clip,
        "clipped_steps": sum(result.clipped_per_epoch),
        "clipped_per_epoch": list(result.clipped_per_epoch),
        "max_grad_norm_per_epoch": list(result.max_grad_norm_per_epoch),
    }


def build_manifest(
    *,
    spec: Mapping[str, Any],
    spec_hash: str,
    cfg: Config,
    data_manifest_sha256: str | None,
    code: str,
    result: TrainResult,
    timing: RunTiming,
    logp: LogpOutput | None,
) -> dict[str, Any]:
    """Słownik manifestu. code to hash kodu treningu z chwili startu przebiegu."""
    commit, dirty = git_state(paths.PARTB_ROOT)
    return {
        "run_id": spec["run_id"],
        "spec": dict(spec),
        "spec_hash": spec_hash,
        "seed": spec["seed"],
        "config_hash": config_hash(cfg),
        "config": config_to_dict(cfg),
        "data_manifest_sha256": data_manifest_sha256,
        "git_commit": commit,
        "git_dirty": dirty,
        "git_diff_sha256": git_diff_sha256(paths.PARTB_ROOT) if dirty else None,
        "code_sha256": code,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": result.device,
        "device_name": device_name(result.device),
        "determinism": determinism.settings(),
        "started_utc": timing.started_utc,
        "finished_utc": timing.finished_utc,
        "duration_s": timing.duration_s,
        "train_duration_s": result.duration_s,
        "steps": result.steps,
        "final_train_loss": result.final_train_loss,
        "val_loss": result.val_loss,
        "epoch_train_losses": list(result.epoch_train_losses),
        "epoch_val_losses": list(result.epoch_val_losses),
        "batches_sha256": result.batches_sha256,
        "grad_clip": _grad_clip_summary(result),
        "params_sha256": result.params_sha256,
        "model_sha256": result.model_sha256,
        "logp_file": None if logp is None else logp.path.name,
        "logp_sha256": None if logp is None else logp.sha256,
        "pieces_path": None if logp is None else str(logp.pieces_path),
        "pieces_sha256": None if logp is None else logp.pieces_sha256,
    }
