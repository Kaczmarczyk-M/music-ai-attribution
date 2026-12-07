"""Metoda B1 clamp3: cosinus embeddingów CLaMP 3 między utworem a utworem treningowym.

Tokeny idą do MIDI przez tokenizer MidiTok z processed/tokenizer.json. Utwór treningowy to cały
wiersz train.npy, czyli pierwsze E tokenów. Utwór wygenerowany to cały wiersz generated.npy.
MIDI dostaje 480 ticków na ćwierćnutę zamiast 8 z tokenizera, bo tekst MTF zawiera surowe liczby
ticków, a CLaMP 3 uczył się na typowych plikach MIDI. Przeliczenie jest dokładne, czynnik 60.
Embeddingi liczy osobny projekt uv w tools/clamp3, opis wywołania w partb.analysis.clamp3_io.
Wynik: scores.npy float32 [utwory, train], top20.json we wspólnym formacie B1 i run.json z opisem.
train.npy, units.csv i tokenizer.json muszą mieć sha256 z manifest.json danych.

Kontrola sensu: początki kilku utworów treningowych o długości utworu wygenerowanego idą przez
ten sam proces. W run.json jest, jak często ich najbliższym utworem jest utwór, z którego pochodzą.

Diagnostyka hubów: run.json zapisuje, ile różnych utworów train zajmuje miejsca w listach top-20.
Drugi wariant dzieli każdy utwór train na okna o długości utworu wygenerowanego i bierze największy
cosinus po oknach. Ten wariant nie zmienia scores.npy ani top20.json. Pokazuje tylko, czy huby biorą
się z różnicy długości. Jego macierz leży w katalogu roboczym jako scores_windows.npy.

Polecenie: uv run python -m partb.analysis.clamp3_embed [--pieces results/b1/pieces.json]
[--generated data/interim/generated.npy] [--out-dir results/b1/clamp3] [--device auto]
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.analysis.b1_common import (
    hub_summary,
    self_rank_summary,
    top_record,
    train_unit_ids,
    verified_files,
)
from partb.analysis.clamp3_io import (
    DEFAULT_TIMEOUT_S,
    cosine_scores,
    default_tool_cmd,
    embed_midis,
    find_raw_files,
    write_midis,
)
from partb.analysis.intervals import load_tokenizer
from partb.analysis.pieces import load_verified_selection
from partb.fileio import file_sha256, save_npy_atomic, write_json_atomic

logger = logging.getLogger(__name__)

METHOD = "clamp3"
DEFAULT_TOP_K = 20
DEFAULT_TPQ = 480
DEFAULT_SANITY_CROPS = 30
DEFAULT_PIECES = paths.PARTB_ROOT / "results" / "b1" / "pieces.json"
DEFAULT_OUT = paths.PARTB_ROOT / "results" / "b1" / METHOD
DATA_FILES = ("train.npy", "units.csv", "tokenizer.json")


@dataclass(frozen=True)
class Options:
    """Ustawienia jednego przebiegu metody."""

    pieces: Path
    generated: Path
    out_dir: Path
    work_dir: Path
    tool_cmd: tuple[str, ...]
    raw_dir: Path
    device: str
    tpq: int
    top_k: int
    sanity_crops: int
    windows: bool = True
    timeout: float = DEFAULT_TIMEOUT_S


def window_scores(pieces: np.ndarray, windows: np.ndarray, n_units: int) -> np.ndarray:
    """Największy cosinus utworu z oknami każdego utworu train. Okna ułożone utwór po utworze."""
    sims = cosine_scores(pieces, windows)
    if sims.shape[1] % n_units:
        raise ValueError(f"{sims.shape[1]} okien nie dzieli się na {n_units} utworów")
    return sims.reshape(sims.shape[0], n_units, -1).max(axis=2)


def sanity_summary(train: np.ndarray, crops: np.ndarray, crop_rows: Sequence[int]) -> dict[str, Any]:
    """Początki utworów treningowych kontra cały zbiór train: cosinus z własnym utworem i z innymi."""
    sims = cosine_scores(crops, train).astype(np.float64)
    rows = np.asarray(crop_rows, dtype=np.int64)
    own = sims[np.arange(len(rows)), rows]
    others = np.ones_like(sims, dtype=bool)
    others[np.arange(len(rows)), rows] = False
    pairwise = cosine_scores(train, train).astype(np.float64)
    off_diagonal = pairwise[~np.eye(len(train), dtype=bool)]
    return {
        **self_rank_summary(sims, rows),
        "mean_self_cosine": float(own.mean()),
        "mean_other_cosine": float(sims[others].mean()),
        "mean_best_other_cosine": float(np.where(others, sims, -np.inf).max(axis=1).mean()),
        "train_pairwise_mean": float(off_diagonal.mean()),
        "train_pairwise_std": float(off_diagonal.std()),
        "train_pairwise_min": float(off_diagonal.min()),
        "train_pairwise_max": float(off_diagonal.max()),
    }


def _window_rows(train: np.ndarray, length: int) -> tuple[np.ndarray, list[str]]:
    """Okna train po length tokenów, utwór po utworze, i ich nazwy plików MIDI."""
    per_unit = train.shape[1] // length
    rows = train[:, : per_unit * length].reshape(train.shape[0] * per_unit, length)
    names = [f"r{r:04d}_w{w}" for r in range(train.shape[0]) for w in range(per_unit)]
    return rows, names


def _write_all_midis(options: Options, tokenizer: Any, inputs: dict[str, Any]) -> dict[str, list[Path]]:
    train, generated, rows = inputs["train"], inputs["generated"], inputs["crop_rows"]
    indices, crop = list(inputs["selection"].indices), generated.shape[1]
    groups = {
        "train": (train, [f"r{r:04d}" for r in range(len(train))]),
        "pieces": (generated[indices], [f"g{i:03d}" for i in indices]),
        "crops": (train[rows, :crop], [f"r{r:04d}_first{crop}" for r in rows]),
    }
    if options.windows:
        groups["windows"] = _window_rows(train, crop)
    midi_dir = options.work_dir / "midi"
    return {
        name: write_midis(tokenizer, array, midi_dir / name, names, options.tpq)
        for name, (array, names) in groups.items()
    }


def _load_inputs(options: Options) -> dict[str, Any]:
    processed = paths.processed_dir()
    data_sha256 = verified_files(processed, DATA_FILES)
    train = np.load(processed / "train.npy", allow_pickle=False)
    generated = np.load(options.generated, allow_pickle=False)
    unit_ids = train_unit_ids(processed)
    count = min(options.sanity_crops, train.shape[0])
    crop_rows = [int(r) for r in np.linspace(0, train.shape[0] - 1, count).astype(np.int64)] if count else []
    return {
        "train": train,
        "generated": generated,
        "unit_ids": unit_ids,
        "selection": load_verified_selection(options.pieces, options.generated),
        "crop_rows": crop_rows,
        "data_sha256": data_sha256,
    }


def _meta(
    options: Options, inputs: dict[str, Any], tool: dict[str, Any], extra: dict[str, Any]
) -> dict[str, Any]:
    return {
        "method": METHOD,
        "embedding_dim": int(extra["dim"]),
        "n_train": int(inputs["train"].shape[0]),
        "pieces": list(inputs["selection"].indices),
        "pieces_sha256": inputs["selection"].file_sha256,
        "train_sha256": inputs["data_sha256"]["train.npy"],
        "units_sha256": inputs["data_sha256"]["units.csv"],
        "tokenizer_sha256": inputs["data_sha256"]["tokenizer.json"],
        "generated_sha256": file_sha256(options.generated),
        "ticks_per_quarter": options.tpq,
        "train_tokens": int(inputs["train"].shape[1]),
        "piece_tokens": int(inputs["generated"].shape[1]),
        "seconds_total": round(extra["seconds"], 3),
        "tool": tool,
        "sanity": extra["sanity"],
        "hubs": extra["hubs"],
        "windows": extra["windows"],
    }


def _overlap(first: dict[str, Any], second: dict[str, Any]) -> list[int]:
    return [
        len(set(a["unit_ids"]) & set(b["unit_ids"]))
        for a, b in zip(first["pieces"], second["pieces"], strict=True)
    ]


def window_diagnostic(
    piece_emb: np.ndarray, window_emb: np.ndarray, inputs: dict[str, Any], record: dict[str, Any], k: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Wariant z oknami train: macierz największego cosinusa po oknach i porównanie z wynikiem głównym."""
    n_units = int(inputs["train"].shape[0])
    scores = window_scores(piece_emb, window_emb, n_units)
    selection = inputs["selection"]
    variant = top_record(METHOD, scores, selection.indices, inputs["unit_ids"], selection.file_sha256, k=k)
    overlap = _overlap(record, variant)
    return scores, {
        "window_tokens": int(inputs["generated"].shape[1]),
        "windows_per_unit": int(window_emb.shape[0] // n_units),
        "rule": "największy cosinus utworu z oknami utworu train",
        "hubs": hub_summary(variant),
        "top_k_overlap_with_full_mean": float(np.mean(overlap)),
        "top_k_overlap_with_full": overlap,
    }


def run(options: Options) -> dict[str, Any]:
    """Cały przebieg metody: MIDI, embeddingi, cosinusy i zapis wyników. Zwraca run.json."""
    start = time.perf_counter()
    raw = find_raw_files(options.raw_dir)
    inputs = _load_inputs(options)
    tokenizer = load_tokenizer(paths.processed_dir() / "tokenizer.json")
    midis = _write_all_midis(options, tokenizer, inputs)
    ordered = [path for group in midis.values() for path in group]
    vectors, tool = embed_midis(
        options.tool_cmd, raw, ordered, options.work_dir, options.device, timeout=options.timeout
    )
    bounds = np.cumsum([0, *(len(group) for group in midis.values())])
    parts = {name: vectors[bounds[i] : bounds[i + 1]] for i, name in enumerate(midis)}
    scores = cosine_scores(parts["pieces"], parts["train"])
    selection = inputs["selection"]
    record = top_record(
        METHOD, scores, selection.indices, inputs["unit_ids"], selection.file_sha256, k=options.top_k
    )
    sanity = (
        sanity_summary(parts["train"], parts["crops"], inputs["crop_rows"]) if inputs["crop_rows"] else {}
    )
    windows: dict[str, Any] = {}
    if options.windows:
        window_matrix, windows = window_diagnostic(
            parts["pieces"], parts["windows"], inputs, record, options.top_k
        )
        save_npy_atomic(options.work_dir / "scores_windows.npy", window_matrix)
    extra = {
        "dim": vectors.shape[1],
        "seconds": time.perf_counter() - start,
        "sanity": sanity,
        "hubs": hub_summary(record),
        "windows": windows,
    }
    meta = _meta(options, inputs, tool, extra)
    save_npy_atomic(options.out_dir / "scores.npy", scores)
    write_json_atomic(options.out_dir / "top20.json", record)
    write_json_atomic(options.out_dir / "run.json", meta)
    return meta


def build_parser() -> argparse.ArgumentParser:
    """Parser polecenia python -m partb.analysis.clamp3_embed."""
    parser = argparse.ArgumentParser(
        prog="python -m partb.analysis.clamp3_embed", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--pieces", type=Path, default=DEFAULT_PIECES, help="pieces.json z kolejnością oceny")
    parser.add_argument("--generated", type=Path, default=None, help="domyślnie data/interim/generated.npy")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--work-dir", type=Path, default=None, help="MIDI i embeddingi, domyślnie data/interim/clamp3"
    )
    parser.add_argument("--raw-dir", type=Path, default=None, help="domyślnie data/raw/clamp3")
    parser.add_argument("--tool-cmd", default=default_tool_cmd(), help="polecenie narzędzia CLaMP 3")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tpq", type=int, default=DEFAULT_TPQ, help="ticki na ćwierćnutę w MIDI")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--sanity-crops", type=int, default=DEFAULT_SANITY_CROPS)
    parser.add_argument("--no-windows", action="store_true", help="bez diagnostyki okien train")
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="limit czasu jednego wywołania narzędzia w s"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _options(args: argparse.Namespace) -> Options:
    return Options(
        pieces=args.pieces,
        generated=args.generated or paths.interim_dir() / "generated.npy",
        out_dir=args.out_dir,
        work_dir=args.work_dir or paths.interim_dir() / METHOD,
        tool_cmd=tuple(shlex.split(args.tool_cmd)),
        raw_dir=args.raw_dir or paths.raw_dir() / "clamp3",
        device=args.device,
        tpq=args.tpq,
        top_k=args.top_k,
        sanity_crops=args.sanity_crops,
        windows=not args.no_windows,
        timeout=args.timeout,
    )


def _print_summary(meta: dict[str, Any], out_dir: Path) -> None:
    sanity, hubs = meta["sanity"], meta["hubs"]
    print(f"{out_dir}: {len(meta['pieces'])} x {meta['n_train']}, wymiar {meta['embedding_dim']}")
    print(f"czas {meta['seconds_total']:.1f} s, w tym embeddingi {meta['tool'].get('seconds_embed')} s")
    if sanity:
        print(f"własny utwór pierwszy w {sanity['self_top1']} z {len(sanity['crop_rows'])} początków")
    print(f"top-k: {hubs['distinct_units']} różnych utworów na {hubs['n_slots']} miejsc")
    if meta["windows"]:
        windows = meta["windows"]
        print(
            f"okna train: {windows['hubs']['distinct_units']} różnych utworów, "
            f"wspólne z wynikiem głównym średnio {windows['top_k_overlap_with_full_mean']:.1f}"
        )


def main(argv: list[str] | None = None) -> int:
    """Punkt wejścia CLI. Zwraca kod wyjścia procesu."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    options = _options(args)
    try:
        meta = run(options)
    except (OSError, ValueError, RuntimeError) as err:
        if args.verbose:
            raise
        print(f"Błąd: {err}", file=sys.stderr)
        return 1
    _print_summary(meta, options.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
