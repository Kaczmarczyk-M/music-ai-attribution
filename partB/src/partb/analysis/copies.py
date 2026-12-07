"""B3: najdłuższy wspólny ciąg interwałów utworu z utworami treningowymi.

Dla każdego utworu wygenerowanego liczę długość najdłuższego wspólnego spójnego podciągu jego ciągu
interwałów z ciągiem dowolnego utworu train i wskazuję ten utwór. Długość liczę w interwałach,
L interwałów to L+1 kolejnych nut melodii. Remis wygrywa niższy wiersz train.npy.

Algorytm: jeden automat sufiksowy nad połączonymi ciągami train, każdy zakończony własnym
separatorem. Separatora nie ma w żadnym zapytaniu, więc dopasowanie nie przechodzi przez granicę
utworów. Przejście zapytania przez automat daje w każdej pozycji najdłuższy sufiks, który występuje
w train. Pierwsze wystąpienie stanu wskazuje najniższy wiersz z tym podciągiem.

Próg flagi kopii to percentyl tej samej statystyki dla utworów heldout wobec train. Heldout tnę
do tej samej liczby tokenów co utwory wygenerowane, bo dłuższy utwór ma dłuższe przypadkowe
dopasowania. Flagę dostaje utwór, którego max_len jest większe od progu.

Obok copies.csv powstaje pair_max_len.npy, int16 [utwory, train]: ta sama statystyka dla każdej pary
utwór i utwór train, liczona w partb.analysis.copy_pairs. Z niej audyt memoryzacji liczy udział
skopiowanych źródeł w top-20 metod i w zbiorach losowych. train.npy, heldout.npy, units.csv
i tokenizer.json muszą mieć sha256 z manifest.json danych.
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.analysis.automaton import Match, build_automaton, longest_match
from partb.analysis.b1_common import verified_files
from partb.analysis.copy_pairs import pair_lengths
from partb.analysis.intervals import as_int_lists, interval_sequences, load_split_intervals, load_tokenizer
from partb.analysis.intervals import split_unit_ids as read_unit_ids
from partb.fileio import file_sha256, save_npy_atomic, write_json_atomic, write_text_atomic

logger = logging.getLogger(__name__)

DEFAULT_PERCENTILE = 95.0
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DATA_FILES = ("train.npy", "heldout.npy", "units.csv", "tokenizer.json")
PAIRS_FILE = "pair_max_len.npy"
MELODY_RULE = "najwyższa wysokość w każdej chwili startu, wszystkie ścieżki, chwile rosnąco"


def display_path(path: Path) -> str:
    """Ścieżka w katalogu danych jako data/..., inna bez zmian. Wynik nie zależy od maszyny.

    Dowiązań symbolicznych nie rozwijam, bo plik w data/ może wskazywać na inny klon repo.
    """
    resolved = Path(os.path.abspath(path))
    if resolved.is_relative_to(paths.data_dir()):
        return str(Path("data") / resolved.relative_to(paths.data_dir()))
    return str(path)


def null_threshold(stats: np.ndarray, percentile: float) -> float:
    """Percentyl statystyki heldout, interpolacja liniowa jak w numpy."""
    values = np.asarray(stats, dtype=np.float64)
    if values.size == 0:
        raise ValueError("brak statystyk heldout do progu")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentyl musi być w 0..100, jest {percentile}")
    return float(np.percentile(values, percentile))


def _csv_text(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def _match_rows(matches: Sequence[Match], unit_ids: Sequence[str]) -> list[tuple[int, str]]:
    return [(m.length, unit_ids[m.row] if m.row >= 0 else "") for m in matches]


@dataclass(frozen=True)
class B3Settings:
    """Ustawienia przebiegu B3 z wiersza poleceń."""

    pieces: Path
    out_dir: Path
    heldout_tokens: int | None
    percentile: float
    workers: int = 1


def _load_pieces(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{path}: brak pliku z utworami wygenerowanymi")
    pieces = np.load(path)
    if pieces.ndim != 2:
        raise ValueError(f"{path}: oczekiwano tablicy [N, L], jest kształt {pieces.shape}")
    return pieces


def _summary(settings: B3Settings, piece_stats: np.ndarray, null: np.ndarray, extra: dict[str, Any]) -> dict:
    threshold = null_threshold(null, settings.percentile)
    return {
        "threshold": threshold,
        "flag_rule": "max_len > threshold",
        "counts": {
            "pieces": int(piece_stats.size),
            "flagged": int((piece_stats > threshold).sum()),
            "heldout": int(null.size),
        },
        "pieces_max_len": {
            "min": int(piece_stats.min()),
            "median": float(np.median(piece_stats)),
            "max": int(piece_stats.max()),
        },
        "heldout_max_len": {"min": int(null.min()), "median": float(np.median(null)), "max": int(null.max())},
        "settings": {
            "percentile": settings.percentile,
            "melody_rule": MELODY_RULE,
            "length_unit": "interwały",
            "algorithm": "automat sufiksowy nad train",
            **extra,
        },
    }


def _pairs_summary(pairs: np.ndarray, threshold: float) -> dict[str, Any]:
    copied = pairs > threshold
    return {
        "file": PAIRS_FILE,
        "shape": list(pairs.shape),
        "dtype": str(pairs.dtype),
        "copied_pairs": int(copied.sum()),
        "pieces_with_copied_source": int(copied.any(axis=1).sum()),
        "pieces_with_several_sources": int((copied.sum(axis=1) > 1).sum()),
    }


def _write_csvs(out_dir: Path, piece_rows: list[tuple[Any, ...]], held_rows: list[tuple[Any, ...]]) -> None:
    write_text_atomic(
        out_dir / "copies.csv", _csv_text(("piece", "max_len", "unit_id", "flagged"), piece_rows)
    )
    write_text_atomic(out_dir / "heldout.csv", _csv_text(("unit_id", "max_len", "train_unit_id"), held_rows))


def run_b3(settings: B3Settings) -> dict[str, Any]:
    """Liczy B3 i zapisuje copies.csv, heldout.csv, pair_max_len.npy oraz summary.json."""
    started = time.perf_counter()
    processed = paths.processed_dir()
    data_sha256 = verified_files(processed, DATA_FILES)
    tokenizer = load_tokenizer(processed / "tokenizer.json")
    pieces = _load_pieces(settings.pieces)
    heldout_tokens = settings.heldout_tokens or int(pieces.shape[1])
    train_ids = read_unit_ids(processed, "train")
    train_seqs = as_int_lists(load_split_intervals(processed, "train", tokenizer))
    automaton = build_automaton(train_seqs)
    logger.info("automat train: %d stanów", len(automaton.lengths))
    queries = as_int_lists(interval_sequences(tokenizer, pieces))
    piece_matches = [longest_match(automaton, q) for q in queries]
    null_seqs = as_int_lists(load_split_intervals(processed, "heldout", tokenizer, heldout_tokens))
    null_matches = [longest_match(automaton, q) for q in null_seqs]
    piece_stats = np.array([m.length for m in piece_matches])
    null = np.array([m.length for m in null_matches])
    pairs = pair_lengths(train_seqs, queries, workers=settings.workers)
    if not np.array_equal(pairs.max(axis=1, initial=0), piece_stats):
        raise ValueError("maksimum macierzy par różni się od max_len z automatu train")
    extra = {
        "heldout_tokens": heldout_tokens,
        "pieces": display_path(settings.pieces),
        "pieces_sha256": file_sha256(settings.pieces),
        "piece_tokens": int(pieces.shape[1]),
        "train_units": len(train_ids),
        "data_sha256": data_sha256,
        "run_seconds": round(time.perf_counter() - started, 2),
    }
    summary = {**_summary(settings, piece_stats, null, extra)}
    summary = {**summary, "pairs": _pairs_summary(pairs, summary["threshold"])}
    flags = ["true" if s > summary["threshold"] else "false" for s in piece_stats]
    copy_rows = [
        (i, *pair, flag)
        for i, (pair, flag) in enumerate(zip(_match_rows(piece_matches, train_ids), flags, strict=True))
    ]
    held_ids = read_unit_ids(processed, "heldout")
    held_rows = [
        (uid, *pair) for uid, pair in zip(held_ids, _match_rows(null_matches, train_ids), strict=True)
    ]
    _write_csvs(settings.out_dir, copy_rows, held_rows)
    save_npy_atomic(settings.out_dir / PAIRS_FILE, pairs)
    write_json_atomic(settings.out_dir / "summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Parser argumentów komendy B3."""
    parser = argparse.ArgumentParser(description="B3: najdłuższy wspólny ciąg interwałów z utworami train")
    parser.add_argument(
        "--pieces", type=Path, default=None, help="utwory .npy, domyślnie data/interim/generated.npy"
    )
    parser.add_argument("--out-dir", type=Path, default=paths.PARTB_ROOT / "results" / "b3")
    parser.add_argument(
        "--heldout-tokens",
        type=int,
        default=None,
        help="długość prefiksu heldout w tokenach, domyślnie długość utworów",
    )
    parser.add_argument("--percentile", type=float, default=DEFAULT_PERCENTILE)
    parser.add_argument("--workers", type=int, default=1, help="procesy do macierzy par")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punkt wejścia B3. Zwraca 0 po sukcesie i 1 po błędzie."""
    args = build_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format=LOG_FORMAT)
    pieces = args.pieces or paths.interim_dir() / "generated.npy"
    settings = B3Settings(pieces, args.out_dir, args.heldout_tokens, args.percentile, args.workers)
    try:
        summary = run_b3(settings)
    except (ValueError, OSError) as err:
        logger.debug("pełny ślad błędu", exc_info=True)
        print(f"Błąd: {err}", file=sys.stderr)
        return 1
    counts = summary["counts"]
    print(
        f"B3: próg {summary['threshold']:.2f}, flaga kopii {counts['flagged']} z {counts['pieces']} utworów"
    )
    print(f"zapisano {settings.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
