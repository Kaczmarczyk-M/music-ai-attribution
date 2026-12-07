"""Audyt memoryzacji i hubów list top-20, przed retreningami top-20.

Skopiowane źródło utworu to utwór train, z którym utwór ma wspólny ciąg interwałów dłuższy niż próg B3.
Długości par biorę z results/b3/pair_max_len.npy, próg z results/b3/summary.json. Dla każdej metody
liczę udział skopiowanych źródeł w jej top-20 na ocenianych utworach. Ten sam udział liczę dla
zbiorów losowych R1..R20 z configs/runs/random.json wobec tych samych utworów. Jeśli metoda bije
losowe tylko na utworach ze skopiowanym źródłem, znajduje kopie, a nie wpływ.

Huby: ile różnych utworów train zajmuje miejsca w listach każdej metody i które wracają najczęściej.
Retreningi metody z silnymi hubami usuwają w dużej części ten sam zbiór, więc wyniki na utworach
nie są od siebie niezależne. Obok jest średnia część wspólna list dwóch metod na utwór.

Polecenie: uv run python -m partb audit
Wynik: results/b1/audit.json.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.analysis.b1_common import hub_summary, train_unit_ids
from partb.analysis.pieces import DEFAULT_OUT as DEFAULT_PIECES
from partb.analysis.pieces import PiecesSelection, load_verified_selection
from partb.analysis.queues import RESULTS_B1, RUNS_CONFIG_DIR, TOP20_METHODS
from partb.fileio import file_sha256, read_json_object, write_json_atomic
from partb.harness import load_queue

logger = logging.getLogger(__name__)

DEFAULT_B3 = paths.PARTB_ROOT / "results" / "b3"
DEFAULT_OUT = RESULTS_B1 / "audit.json"


def copied_share(
    pairs: np.ndarray, *, piece: int, unit_ids: Sequence[str], rows: Mapping[str, int], threshold: float
) -> float:
    """Udział utworów z listy, które są skopiowanymi źródłami utworu piece."""
    lengths = np.array([pairs[piece, rows[str(unit)]] for unit in unit_ids])
    return float((lengths > threshold).mean())


def mean_overlap(first: Mapping[str, Any], second: Mapping[str, Any]) -> float:
    """Średnia liczba wspólnych unit_id w listach dwóch metod dla tego samego utworu."""
    sizes = [
        len(set(a["unit_ids"]) & set(b["unit_ids"]))
        for a, b in zip(first["pieces"], second["pieces"], strict=True)
    ]
    return float(np.mean(sizes))


def _load_pairs(b3_dir: Path, generated: Path, n_train: int) -> tuple[np.ndarray, float]:
    summary = read_json_object(Path(b3_dir) / "summary.json")
    recorded = summary.get("settings", {}).get("pieces_sha256")
    if recorded != file_sha256(generated):
        raise ValueError(f"{b3_dir}: B3 liczono dla utworów o sha256 {recorded}, a nie {generated}")
    pairs = np.load(Path(b3_dir) / "pair_max_len.npy", allow_pickle=False)
    n_pieces = int(np.load(generated, mmap_mode="r").shape[0])
    if pairs.shape != (n_pieces, n_train):
        raise ValueError(f"pair_max_len.npy ma kształt {pairs.shape}, oczekiwano {(n_pieces, n_train)}")
    return pairs, float(summary["threshold"])


def _method_tops(results_dir: Path, methods: Sequence[str], selection: PiecesSelection) -> dict[str, Any]:
    tops = {}
    for method in methods:
        top = read_json_object(Path(results_dir) / method / "top20.json")
        order = [item["piece"] for item in top["pieces"]]
        if top.get("pieces_sha256") != selection.file_sha256 or order != list(selection.indices):
            raise ValueError(f"{method}: top20.json nie pasuje do pieces.json")
        tops[method] = top
    return tops


def copy_audit(
    pairs: np.ndarray,
    threshold: float,
    tops: Mapping[str, Any],
    randoms: Sequence[Any],
    rows: Mapping[str, int],
) -> dict[str, Any]:
    """Udział skopiowanych źródeł w top-20 metod i w zbiorach losowych na ocenianych utworach."""
    pieces = [int(item["piece"]) for item in next(iter(tops.values()))["pieces"]]
    methods = {}
    for method, top in tops.items():
        shares = [
            copied_share(
                pairs, piece=int(item["piece"]), unit_ids=item["unit_ids"], rows=rows, threshold=threshold
            )
            for item in top["pieces"]
        ]
        methods[method] = {
            "mean_copied_share": float(np.mean(shares)),
            "pieces_with_copied_in_top": int(np.sum(np.array(shares) > 0)),
        }
    random_shares = np.array(
        [
            [
                copied_share(pairs, piece=p, unit_ids=spec.removed, rows=rows, threshold=threshold)
                for p in pieces
            ]
            for spec in randoms
        ]
    )
    sources = (pairs[pieces] > threshold).sum(axis=1)
    return {
        "threshold": threshold,
        "pieces_with_copied_source": int((sources > 0).sum()),
        "copied_sources_per_piece": [int(count) for count in sources],
        "methods": methods,
        "random": {
            "runs": [spec.run_id for spec in randoms],
            "mean_copied_share": float(random_shares.mean()) if random_shares.size else 0.0,
            "max_copied_share": float(random_shares.max()) if random_shares.size else 0.0,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """Parser polecenia python -m partb.analysis.audit."""
    parser = argparse.ArgumentParser(prog="python -m partb.analysis.audit", description=__doc__)
    parser.add_argument("--generated", type=Path, default=paths.interim_dir() / "generated.npy")
    parser.add_argument("--pieces", type=Path, default=DEFAULT_PIECES)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_B1)
    parser.add_argument("--methods", nargs="+", choices=TOP20_METHODS, default=list(TOP20_METHODS))
    parser.add_argument("--b3-dir", type=Path, default=DEFAULT_B3)
    parser.add_argument("--random-queue", type=Path, default=RUNS_CONFIG_DIR / "random.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser


def _run(args: argparse.Namespace) -> dict[str, Any]:
    selection = load_verified_selection(args.pieces, args.generated)
    unit_ids = train_unit_ids(paths.processed_dir())
    rows = {unit: row for row, unit in enumerate(unit_ids)}
    pairs, threshold = _load_pairs(args.b3_dir, args.generated, len(unit_ids))
    tops = _method_tops(args.results_dir, args.methods, selection)
    randoms = load_queue(args.random_queue)
    return {
        "pieces_sha256": selection.file_sha256,
        "copies": copy_audit(pairs, threshold, tops, randoms, rows),
        "hubs": {method: hub_summary(top) for method, top in tops.items()},
        "overlap": {f"{a}-{b}": mean_overlap(tops[a], tops[b]) for a, b in combinations(args.methods, 2)},
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia CLI. Zwraca 0 po zapisaniu audytu, 1 przy błędzie."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        result = _run(args)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(args.out, result)
    except (ValueError, OSError, KeyError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        return 1
    copies = result["copies"]
    for method, part in copies["methods"].items():
        hubs = result["hubs"][method]
        share = part["mean_copied_share"]
        print(f"{method}: skopiowane w top-20 {share:.3f}, {hubs['distinct_units']} różnych utworów")
    print(f"losowe: skopiowane {copies['random']['mean_copied_share']:.3f}. Zapisano {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
