"""Krok 19: reguła na utwór, wspólny bootstrap, ranking metod, kontrola swoistości i flaga kopii.

Dla utworu p z pieces.json i metody m spadek to log p pod base minus log p pod top20-m-p. Ten sam
spadek liczę dla każdego ukończonego R z random.json. Metoda wygrywa na utworze, gdy jej spadek
przekracza średnią z losowych o więcej niż k ich odchyleń z ddof=1. k liczy
partb.analysis.stats.prediction_factor z liczby losowych n. Przy n równym experiment.n_random
musi wyjść experiment.pi_threshold z dokładnością 0,005, inaczej konfiguracja i kod się rozjechały.

Wynik ma dwa warianty. raw to reguła z planu. specific to ta sama reguła na spadku swoistym: spadek
na utworze minus średni spadek na pozostałych utworach wygenerowanych w tym samym przebiegu. Wygrana
tylko w raw znaczy, że retrening top-20 obniżył log p wszystkich utworów, a nie tego jednego.
off_target_z mówi wprost, o ile odchyleń losowych spadek poza utworem przekracza losowe.

Bootstrap losuje naraz utwory i przebiegi losowe, ziarno z pieces.bootstrap_rng. Wynik z mniej niż
min_pieces utworów albo mniej niż experiment.n_random losowych jest wstępny i zapisuje się tylko
z --allow-provisional. Wyniki osobno dla utworów z flagą kopii B3 i bez niej.

Polecenie: uv run python -m partb verdict [--allow-provisional]
Wynik: results/b2/verdict.json.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.analysis import stats
from partb.analysis.pieces import DEFAULT_OUT as DEFAULT_PIECES
from partb.analysis.pieces import bootstrap_rng, load_verified_selection
from partb.analysis.queues import RUNS_CONFIG_DIR, TOP20_METHODS, TOP20_QUEUE
from partb.analysis.verdict_data import RetrainSet, load_retrain_set
from partb.config import load_config
from partb.fileio import file_sha256, write_json_atomic
from partb.harness import load_queue

logger = logging.getLogger(__name__)

DEFAULT_OUT = paths.PARTB_ROOT / "results" / "b2" / "verdict.json"
DEFAULT_COPIES = paths.PARTB_ROOT / "results" / "b3" / "copies.csv"
MIN_PIECES = 20
REFUTE_SHARE = 0.9
THRESHOLD_MATCH = 0.005


def read_flagged(copies_csv: Path) -> frozenset[int]:
    """Utwory z flagą kopii z results/b3/copies.csv."""
    with Path(copies_csv).open(newline="", encoding="utf-8") as handle:
        return frozenset(int(row["piece"]) for row in csv.DictReader(handle) if row["flagged"] == "true")


def threshold_factor(n_random: int, *, registered: float, n_registered: int) -> float:
    """Czynnik reguły dla n losowych. Przy n z planu musi się zgadzać z pi_threshold z konfiguracji."""
    factor = stats.prediction_factor(n_random)
    if n_random == n_registered and abs(factor - registered) > THRESHOLD_MATCH:
        raise ValueError(f"pi_threshold {registered} różni się od wzoru {factor:.4f} przy n={n_random}")
    return factor


def variant_values(data: RetrainSet) -> dict[str, tuple[dict[str, np.ndarray], np.ndarray]]:
    """Wartości metod [P] i losowych [R, P] w wariantach raw, specific i off_target."""
    cols = list(data.pieces)
    rnd = data.random_drops
    rnd_off = (rnd.sum(axis=1, keepdims=True) - rnd) / (rnd.shape[1] - 1)
    variants: dict[str, tuple[dict[str, np.ndarray], np.ndarray]] = {
        "raw": ({}, rnd[:, cols]),
        "specific": ({}, stats.specific_matrix(rnd)[:, cols]),
        "off_target": ({}, rnd_off[:, cols]),
    }
    for method in data.methods:
        rows = data.method_drops[method]
        variants["raw"][0][method] = np.array([rows[i, p] for i, p in enumerate(cols)])
        variants["specific"][0][method] = np.array(
            [stats.specific_drop(rows[i], p) for i, p in enumerate(cols)]
        )
        variants["off_target"][0][method] = np.array(
            [stats.off_target_mean(rows[i], p) for i, p in enumerate(cols)]
        )
    return variants


def _counts(rules: Mapping[str, stats.PieceRule], mask: np.ndarray) -> dict[str, Any]:
    wins = {name: int(rule.wins[mask].sum()) for name, rule in rules.items()}
    any_win = np.any([rule.wins[mask] for rule in rules.values()], axis=0) if rules else np.zeros(0, bool)
    return {"n_pieces": int(mask.sum()), "wins": wins, "pieces_without_winner": int((~any_win).sum())}


def summarize_variant(
    methods: Mapping[str, np.ndarray],
    random: np.ndarray,
    *,
    factor: float,
    n_resamples: int,
    seed: int,
    flagged: np.ndarray,
) -> dict[str, Any]:
    """Reguła, liczby wygranych, bootstrap i podział na utwory z flagą kopii dla jednego wariantu."""
    rules = {name: stats.piece_rule(values, random, factor=factor) for name, values in methods.items()}
    every = np.ones(random.shape[1], dtype=bool)
    overall = _counts(rules, every)
    boot = stats.joint_bootstrap(
        methods, random, factor=factor, n_resamples=n_resamples, rng=bootstrap_rng(seed)
    )
    share = overall["pieces_without_winner"] / max(overall["n_pieces"], 1)
    return {
        **overall,
        "share_without_winner": share,
        "refuting_result_holds": bool(share >= REFUTE_SHARE),
        "bootstrap": boot,
        "by_copy_flag": {"flagged": _counts(rules, flagged), "unflagged": _counts(rules, ~flagged)},
    }


def _piece_rows(
    data: RetrainSet, variants: Mapping[str, Any], factor: float, flagged: np.ndarray
) -> list[dict]:
    rules = {
        name: {m: stats.piece_rule(v, rnd, factor=factor) for m, v in methods.items()}
        for name, (methods, rnd) in variants.items()
    }
    rows = []
    for i, piece in enumerate(data.pieces):
        entry: dict[str, Any] = {"piece": piece, "flagged": bool(flagged[i])}
        for name, by_method in rules.items():
            first = next(iter(by_method.values()))
            entry[name] = {
                "random_mean": float(first.random_mean[i]),
                "random_sd": float(first.random_sd[i]),
                **{
                    m: {"excess": float(r.excess[i]), "z": float(r.z[i]), "win": bool(r.wins[i])}
                    for m, r in by_method.items()
                },
            }
        rows.append(entry)
    return rows


def analyse(data: RetrainSet, *, factor: float, n_resamples: int, seed: int, flagged: frozenset[int]) -> dict:
    """Cały wynik kroku 19 dla wczytanych retreningów."""
    if not data.pieces or data.random_drops.shape[0] < 3:
        raise ValueError(f"za mało danych: {len(data.pieces)} utworów, {data.random_drops.shape[0]} losowych")
    mask = np.array([piece in flagged for piece in data.pieces])
    variants = variant_values(data)
    summary = {
        name: summarize_variant(methods, rnd, factor=factor, n_resamples=n_resamples, seed=seed, flagged=mask)
        for name, (methods, rnd) in variants.items()
        if name != "off_target"
    }
    off_methods, off_random = variants["off_target"]
    shifted = {m: stats.piece_rule(v, off_random, factor=factor) for m, v in off_methods.items()}
    summary["off_target"] = {
        m: {"median_z": float(np.median(r.z)), "pieces_above_factor": int(r.wins.sum())}
        for m, r in shifted.items()
    }
    return {"summary": summary, "pieces": _piece_rows(data, variants, factor, mask)}


def build_parser() -> argparse.ArgumentParser:
    """Parser polecenia python -m partb.analysis.verdict."""
    parser = argparse.ArgumentParser(prog="python -m partb.analysis.verdict", description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--generated", type=Path, default=paths.interim_dir() / "generated.npy")
    parser.add_argument("--pieces", type=Path, default=DEFAULT_PIECES)
    parser.add_argument("--random-queue", type=Path, default=RUNS_CONFIG_DIR / "random.json")
    parser.add_argument("--top20-queue", type=Path, default=RUNS_CONFIG_DIR / TOP20_QUEUE)
    parser.add_argument("--methods", nargs="+", choices=TOP20_METHODS, default=list(TOP20_METHODS))
    parser.add_argument("--copies", type=Path, default=DEFAULT_COPIES, help="copies.csv z B3")
    parser.add_argument("--base", default="base")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-pieces", type=int, default=MIN_PIECES)
    parser.add_argument(
        "--allow-provisional",
        action="store_true",
        help="zapisz wynik z niepełnych danych z flagą provisional",
    )
    return parser


def _settings(args: argparse.Namespace, data: RetrainSet, cfg: Any, factor: float) -> dict[str, Any]:
    n_random = int(data.random_drops.shape[0])
    provisional = len(data.pieces) < args.min_pieces or n_random < cfg.experiment.n_random
    return {
        "provisional": bool(provisional),
        "pieces": list(data.pieces),
        "pending_pieces": list(data.pending),
        "methods": list(data.methods),
        "random_runs": list(data.random_ids),
        "n_random": n_random,
        "factor": factor,
        "factor_rule": "t_{n-1, 1-0.05/3} * sqrt(1 + 1/n), sd z ddof=1",
        "registered_pi_threshold": cfg.experiment.pi_threshold,
        "min_pieces": args.min_pieces,
        "bootstrap_resamples": cfg.experiment.bootstrap_resamples,
        "bootstrap_seed": cfg.experiment.bootstrap_seed,
        "bootstrap_stream": "pierwsze dziecko SeedSequence(bootstrap_seed)",
        "pieces_json_sha256": file_sha256(args.pieces),
        "generated_sha256": file_sha256(args.generated),
        "copies_sha256": file_sha256(args.copies),
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config)
    selection = load_verified_selection(args.pieces, args.generated)
    data = load_retrain_set(
        runs_dir=paths.runs_dir(),
        generated=args.generated,
        indices=selection.indices,
        methods=args.methods,
        random_queue=load_queue(args.random_queue),
        top20_queue=load_queue(args.top20_queue) if Path(args.top20_queue).is_file() else (),
        base_id=args.base,
    )
    n_random = int(data.random_drops.shape[0])
    if n_random < 3 or not data.pieces:
        raise ValueError(f"za mało ukończonych retreningów: {len(data.pieces)} utworów, {n_random} losowych")
    factor = threshold_factor(
        n_random, registered=cfg.experiment.pi_threshold, n_registered=cfg.experiment.n_random
    )
    settings = _settings(args, data, cfg, factor)
    if settings["provisional"] and not args.allow_provisional:
        raise ValueError(
            f"{len(data.pieces)} utworów i {n_random} losowych to wynik wstępny. Dodaj --allow-provisional"
        )
    result = analyse(
        data,
        factor=factor,
        n_resamples=cfg.experiment.bootstrap_resamples,
        seed=cfg.experiment.bootstrap_seed,
        flagged=read_flagged(args.copies),
    )
    return {"settings": settings, **result, "runs": dict(data.runs)}


def _print_summary(result: Mapping[str, Any], out: Path) -> None:
    settings = result["settings"]
    state = "WSTĘPNY" if settings["provisional"] else "pełny"
    counts = f"{len(settings['pieces'])} utworów, {settings['n_random']} losowych"
    print(f"wynik {state}: {counts}, k={settings['factor']:.3f}")
    for name in ("raw", "specific"):
        part = result["summary"][name]
        wins = ", ".join(f"{m} {count}" for m, count in part["wins"].items())
        print(f"{name}: wygrane {wins}; bez zwycięzcy {part['pieces_without_winner']} z {part['n_pieces']}")
        print(f"{name}: ranking {' > '.join(part['bootstrap']['ranking'])}")
    print(f"zapisano {out}")


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia CLI. 0 po zapisaniu wyniku, 1 przy błędzie albo niepełnych danych bez zgody."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        result = _run(args)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(args.out, result)
    except (ValueError, OSError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        return 1
    _print_summary(result, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
