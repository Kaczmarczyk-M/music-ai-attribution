"""Wybór utworów ocenianych w B1 i zapis results/b1/pieces.json.

Z experiment.n_generated wygenerowanych utworów biorę experiment.n_eval_pieces pierwszych pozycji
permutacji `numpy.random.default_rng(seed).permutation`. Ziarno to experiment.bootstrap_seed z
configs/experiment.toml, czyli 20261204. Kolejność w indices jest kolejnością oceny.
Plik zawiera sha256 generated.npy, więc wybór da się sprawdzić na innej maszynie.
Istniejący plik o innej treści zatrzymuje zapis. Ten sam plik drugi raz niczego nie zmienia.

Metody B1, kolejki i analiza czytają wybór przez load_verified_selection. Brak pliku to błąd, a indices
muszą być prefiksem permutacji z zapisanym ziarnem. Ziarno wyboru jest tym samym experiment.bootstrap_seed,
którego używa bootstrap. Pola pieces_seed w konfiguracji nie dodaję, bo zmiana experiment.toml
unieważnia gotowe przebiegi. Bootstrap bierze więc osobny strumień z bootstrap_rng: pierwsze dziecko
`numpy.random.SeedSequence(seed).spawn`, niezależne od strumienia `default_rng(seed)` z wyboru utworów.

Polecenie: uv run python -m partb.analysis.pieces [--generated data/interim/generated.npy]
[--out results/b1/pieces.json] [--config configs/experiment.toml]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.config import load_config
from partb.fileio import file_sha256, read_json_object, write_text_atomic

logger = logging.getLogger(__name__)

DEFAULT_SOURCE = "data/interim/generated.npy"
DEFAULT_OUT = paths.PARTB_ROOT / "results" / "b1" / "pieces.json"
RECORD_KEYS = ("seed", "source", "source_sha256", "indices")


@dataclass(frozen=True)
class PiecesSelection:
    """Wczytany pieces.json. file_sha256 to sha256 samego pliku JSON."""

    seed: int
    source: str
    source_sha256: str
    indices: tuple[int, ...]
    file_sha256: str


def select_indices(n_total: int, n_select: int, seed: int) -> tuple[int, ...]:
    """Pierwsze n_select pozycji permutacji `default_rng(seed)` liczb 0..n_total-1."""
    if not 0 < n_select <= n_total:
        raise ValueError(f"n_select={n_select} musi być w przedziale 1..{n_total}")
    permutation = np.random.default_rng(seed).permutation(n_total)
    return tuple(int(index) for index in permutation[:n_select])


def _check_sidecar(generated: Path, sha256: str) -> None:
    """generated.json obok pliku, jeśli istnieje, musi mieć ten sam pieces_sha256."""
    sidecar = Path(generated).with_suffix(".json")
    if not sidecar.is_file():
        logger.warning("brak %s, pomijam porównanie pieces_sha256", sidecar)
        return
    recorded = read_json_object(sidecar).get("pieces_sha256")
    if recorded != sha256:
        raise ValueError(f"{sidecar}: pieces_sha256 {recorded}, a {generated} ma sha256 {sha256}")


def build_record(
    generated: Path,
    *,
    n_generated: int,
    length: int,
    n_select: int,
    seed: int,
    source: str = DEFAULT_SOURCE,
) -> dict[str, Any]:
    """Treść pieces.json dla pliku utworów o kształcie [n_generated, length]."""
    array = np.load(generated, allow_pickle=False, mmap_mode="r")
    if array.shape != (n_generated, length) or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(
            f"{generated}: oczekiwano liczb całkowitych o kształcie [{n_generated}, {length}], "
            f"jest {array.dtype} {list(array.shape)}"
        )
    sha256 = file_sha256(generated)
    _check_sidecar(generated, sha256)
    indices = select_indices(n_generated, n_select, seed)
    return {"seed": seed, "source": source, "source_sha256": sha256, "indices": list(indices)}


def _render(record: Mapping[str, Any]) -> str:
    return json.dumps(dict(record), indent=2, ensure_ascii=False) + "\n"


def write_record(record: Mapping[str, Any], out: Path) -> bool:
    """Zapisuje JSON. True, gdy zapisano. False, gdy plik ma już tę treść. Inna treść to FileExistsError."""
    target = Path(out)
    if target.exists():
        current = json.loads(target.read_text(encoding="utf-8"))
        if current == dict(record):
            return False
        raise FileExistsError(f"{target} istnieje i ma inną treść. Usuń go ręcznie, jeśli to zamierzone")
    target.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(target, _render(record))
    return True


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_selection(path: Path) -> PiecesSelection:
    """Wczytuje i sprawdza pieces.json: pola, typy i brak powtórzonych indeksów."""
    raw = read_json_object(path)
    if set(raw) != set(RECORD_KEYS):
        raise ValueError(f"{path}: oczekiwane pola {list(RECORD_KEYS)}, są {sorted(raw)}")
    indices = raw["indices"]
    if not isinstance(indices, list) or not all(_is_int(index) and index >= 0 for index in indices):
        raise ValueError(f"{path}: indices musi być listą nieujemnych liczb całkowitych")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{path}: indices zawiera powtórzone utwory")
    if not _is_int(raw["seed"]) or not isinstance(raw["source_sha256"], str):
        raise ValueError(f"{path}: seed musi być liczbą całkowitą, source_sha256 napisem")
    return PiecesSelection(
        seed=raw["seed"],
        source=str(raw["source"]),
        source_sha256=raw["source_sha256"],
        indices=tuple(indices),
        file_sha256=file_sha256(path),
    )


def verify_selection(selection: PiecesSelection, generated: Path) -> PiecesSelection:
    """Wybór musi pochodzić z pliku generated i być prefiksem permutacji z zapisanym ziarnem."""
    actual = file_sha256(generated)
    if actual != selection.source_sha256:
        expected = selection.source_sha256
        raise ValueError(f"{generated}: sha256 {actual}, a pieces.json ma source_sha256 {expected}")
    n_total = int(np.load(generated, mmap_mode="r", allow_pickle=False).shape[0])
    if not 0 < len(selection.indices) <= n_total:
        raise ValueError(f"pieces.json ma {len(selection.indices)} utworów, plik {generated} ma {n_total}")
    expected = select_indices(n_total, len(selection.indices), selection.seed)
    if selection.indices != expected:
        raise ValueError(
            f"indices z pieces.json nie są pierwszymi {len(expected)} pozycjami permutacji "
            f"z ziarnem {selection.seed}: oczekiwano {list(expected[:5])}..."
        )
    return selection


def load_verified_selection(path: Path, generated: Path) -> PiecesSelection:
    """Wczytuje pieces.json i sprawdza go wobec generated. Brak pliku to FileNotFoundError."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"brak {path}. Wybór utworów zapisuje make pieces przed B1")
    return verify_selection(load_selection(path), generated)


def bootstrap_rng(seed: int) -> np.random.Generator:
    """Generator bootstrapu: pierwsze dziecko `SeedSequence(seed)`, inny strumień niż wybór utworów."""
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])


def build_parser() -> argparse.ArgumentParser:
    """Parser polecenia python -m partb.analysis.pieces."""
    parser = argparse.ArgumentParser(prog="python -m partb.analysis.pieces", description=__doc__)
    parser.add_argument("--generated", type=Path, default=paths.interim_dir() / "generated.npy")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="ścieżka utworów zapisana w pliku")
    return parser


def _run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config).experiment
    record = build_record(
        args.generated,
        n_generated=cfg.n_generated,
        length=cfg.gen_length,
        n_select=cfg.n_eval_pieces,
        seed=cfg.bootstrap_seed,
        source=args.source,
    )
    written = write_record(record, args.out)
    state = "zapisany" if written else "bez zmian"
    print(f"{args.out}: {state}, {len(record['indices'])} utworów, ziarno {record['seed']}")
    print(f"indices: {record['indices']}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia CLI. Zwraca kod wyjścia procesu."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        return _run(args)
    except (ValueError, OSError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
