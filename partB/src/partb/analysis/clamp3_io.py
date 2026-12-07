"""Wejście i wyjście metody clamp3: pliki CLaMP 3 z data/raw, MIDI z tokenów i wywołanie narzędzia.

Narzędzie to osobny projekt uv w tools/clamp3 z zależnościami CLaMP 3, wołany jako podproces z listą
argumentów, bez powłoki. Każde wywołanie ma limit czasu. Po jego przekroczeniu podproces ginie,
a błąd niesie ostatnie linie stderr, więc zawieszone narzędzie nie trzyma blokady GPU bez końca.
"""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.fileio import read_json_object, write_text_atomic

logger = logging.getLogger(__name__)

TOOL_DIR = paths.PARTB_ROOT / "tools" / "clamp3"
DROPPED_ENV = ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
TAIL_LINES = 20
DEFAULT_TIMEOUT_S = 3600.0


@dataclass(frozen=True)
class RawFiles:
    """Pliki CLaMP 3 w data/raw/clamp3: archiwum kodu, wagi C2 i katalog xlm-roberta-base."""

    archive: Path
    weights: Path
    text_model: Path


def default_tool_cmd() -> str:
    """Polecenie narzędzia: uv run w projekcie tools/clamp3 ze zgodnym uv.lock."""
    return shlex.join(["uv", "run", "--project", str(TOOL_DIR), "--locked", "python", "-m", "clamp3_tool"])


def tool_env() -> dict[str, str]:
    """Środowisko podprocesu bez zmiennych venv partB, żeby uv wybrał środowisko narzędzia."""
    return {key: value for key, value in os.environ.items() if key not in DROPPED_ENV}


def _single(pattern: str, directory: Path) -> Path:
    found = sorted(directory.glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(
            f"{directory}: oczekiwano dokładnie jednego pliku {pattern}, jest {len(found)}"
        )
    return found[0]


def find_raw_files(raw: Path) -> RawFiles:
    """Archiwum kodu, wagi C2 i xlm-roberta-base z katalogu raw CLaMP 3."""
    raw = Path(raw)
    text_model = raw / "xlm-roberta-base"
    if not text_model.is_dir():
        raise FileNotFoundError(f"brak katalogu {text_model}")
    archive = _single("clamp3-*.tar.gz", raw)
    weights = _single("weights_clamp3_c2_*.pth", raw / "weights")
    return RawFiles(archive=archive, weights=weights, text_model=text_model)


def tokens_to_midi(tokenizer: Any, tokens: np.ndarray, path: Path, *, tpq: int) -> None:
    """Dekoduje tokeny REMI do pliku MIDI z tpq tickami na ćwierćnutę."""
    score = tokenizer.decode([np.asarray(tokens).astype(np.int64).tolist()])
    if score.ticks_per_quarter != tpq:
        score = score.resample(tpq)
    path.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(str(path))


def write_midis(
    tokenizer: Any, rows: np.ndarray, directory: Path, names: Sequence[str], tpq: int
) -> list[Path]:
    """Jeden plik MIDI na wiersz rows, nazwy z names."""
    out = [Path(directory) / f"{name}.mid" for name in names]
    for row, path in zip(rows, out, strict=True):
        tokens_to_midi(tokenizer, row, path, tpq=tpq)
    return out


def _tail(text: str | bytes | None) -> str:
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return "\n".join((text or "").splitlines()[-TAIL_LINES:])


def run_tool(command: Sequence[str], args: Sequence[str], *, timeout: float = DEFAULT_TIMEOUT_S) -> str:
    """Uruchamia narzędzie i zwraca stdout. Kod różny od 0 albo przekroczony czas daje RuntimeError."""
    full = [*command, *args]
    logger.info("narzędzie CLaMP 3: %s", shlex.join(full))
    try:
        done = subprocess.run(
            full, env=tool_env(), capture_output=True, text=True, check=False, timeout=timeout
        )
    except subprocess.TimeoutExpired as err:
        raise RuntimeError(f"narzędzie CLaMP 3 nie skończyło w {timeout} s:\n{_tail(err.stderr)}") from err
    tail = _tail(done.stderr)
    if done.returncode != 0:
        raise RuntimeError(f"narzędzie CLaMP 3 zakończyło się kodem {done.returncode}:\n{tail}")
    logger.debug("stderr narzędzia:\n%s", tail)
    return done.stdout


def embed_midis(
    command: Sequence[str],
    raw: RawFiles,
    midis: Sequence[Path],
    work_dir: Path,
    device: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Embeddingi plików MIDI w kolejności listy i opis z pliku .json narzędzia."""
    listing = Path(work_dir) / "midi_list.txt"
    write_text_atomic(listing, "".join(f"{path.resolve()}\n" for path in midis))
    output = Path(work_dir) / "embeddings.npy"
    output.unlink(missing_ok=True)
    run_tool(command, ["setup", "--archive", str(raw.archive)], timeout=timeout)
    args = ["--list", str(listing), "--output", str(output), "--weights", str(raw.weights)]
    run_tool(
        command, ["embed", *args, "--text-model", str(raw.text_model), "--device", device], timeout=timeout
    )
    vectors = np.load(output, allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape[0] != len(midis) or not np.all(np.isfinite(vectors)):
        raise ValueError(f"{output}: oczekiwano skończonej macierzy [{len(midis)}, D], jest {vectors.shape}")
    return vectors.astype(np.float32), read_json_object(output.with_suffix(".json"))


def cosine_scores(pieces: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Macierz cosinusów [utwory, train] liczona w float64, zapisana jako float32."""
    a = np.asarray(pieces, dtype=np.float64)
    b = np.asarray(train, dtype=np.float64)
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    if np.any(norm_a == 0) or np.any(norm_b == 0):
        raise ValueError("embedding o zerowej normie, cosinus jest nieokreślony")
    return ((a / norm_a[:, None]) @ (b / norm_b[:, None]).T).astype(np.float32)
