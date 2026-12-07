"""Pliki kolejek retreningów: losowe usunięcia, model z innym ziarnem i top-20 metod B1.

configs/runs/random.json ma przebiegi R1..R20. Każdy usuwa 20 unit_id losowanych bez zwracania
z 1000 utworów treningowych. Losowanie idzie z jednego generatora `default_rng(RANDOM_DRAW_SEED)`,
po kolei R1, R2 i dalej, więc R1..R6 z bramki nie zależą od liczby przebiegów w pliku.
Przebiegi między sobą mogą dzielić utwory. Każdy retrening ma ziarno train.seed, tak jak baza.
configs/runs/seed1.json ma przebieg s1 z ziarnem experiment.seed_alt i bez usuniętych utworów.
configs/runs/gate.json to osiem treningów bramki: base-repeat, czyli dokładne powtórzenie bazy, s1
i R1..R6 z tymi samymi specyfikacjami co w random.json i seed1.json. Gotowe przebiegi kolejka pomija.
configs/runs/top20.json powstaje z results/b1/<metoda>/top20.json trzech metod. Przebieg
top20-<metoda>-p<utwór> usuwa 20 utworów wskazanych przez metodę dla jednego utworu. Przebiegi idą
utwór po utworze w kolejności oceny z results/b1/pieces.json, w każdej trójce gradcos, clamp3 i ngram.
Każde trzy przebiegi kończą więc jeden utwór. Przerwana kolejka zostawia pierwsze utwory ze wszystkimi
metodami, a raport może iść na pierwszych ukończonych utworach, minimum 20.
pieces_sha256 w top20.json musi być sha256 pliku pieces.json, a pieces.json musi przejść
load_verified_selection wobec generated.npy.
Istniejący plik kolejki o innej treści zatrzymuje zapis.

Polecenia:
uv run python -m partb.analysis.queues baseline
uv run python -m partb.analysis.queues top20
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.analysis.pieces import DEFAULT_OUT as DEFAULT_PIECES
from partb.analysis.pieces import PiecesSelection, load_verified_selection
from partb.config import load_config
from partb.dataset import manifest_file_sha256, read_units, split_unit_ids
from partb.fileio import file_sha256, read_json_object, write_text_atomic
from partb.harness import RunSpec, load_queue

logger = logging.getLogger(__name__)

RANDOM_DRAW_SEED = 20261205
RUNS_CONFIG_DIR = paths.CONFIGS_DIR / "runs"
RESULTS_B1 = paths.PARTB_ROOT / "results" / "b1"
METHOD_PATTERN = re.compile(r"[a-z0-9][a-z0-9_]{0,40}")
SEED_ALT_RUN_ID = "s1"
REPEAT_RUN_ID = "base-repeat"
GATE_RANDOM_RUNS = 6
TOP20_METHODS = ("gradcos", "clamp3", "ngram")
TOP20_QUEUE = "top20.json"


def train_unit_ids(processed_dir: Path) -> tuple[int, ...]:
    """unit_id kolejnych wierszy train.npy. units.csv musi mieć sha256 z manifestu danych."""
    root = Path(processed_dir)
    units_path = root / "units.csv"
    expected = manifest_file_sha256(read_json_object(root / "manifest.json"), "units.csv")
    if file_sha256(units_path) != expected:
        raise ValueError(f"{units_path}: sha256 różni się od manifestu danych")
    n_rows = int(np.load(root / "train.npy", mmap_mode="r", allow_pickle=False).shape[0])
    return split_unit_ids(read_units(units_path), "train", n_rows, units_path)


def random_specs(
    units: Sequence[int], *, n_runs: int, k: int, draw_seed: int, train_seed: int
) -> tuple[RunSpec, ...]:
    """Przebiegi R1..R<n_runs>, każdy z k unit_id losowanymi bez zwracania z units."""
    if not 0 < k <= len(units):
        raise ValueError(f"k={k} musi być w przedziale 1..{len(units)}")
    rng = np.random.default_rng(draw_seed)
    pool = np.asarray(units, dtype=np.int64)
    specs = []
    for number in range(1, n_runs + 1):
        removed = tuple(sorted(int(unit) for unit in rng.choice(pool, size=k, replace=False)))
        tags = ("random", f"draw-seed:{draw_seed}")
        specs.append(RunSpec(run_id=f"R{number}", seed=train_seed, removed=removed, tags=tags))
    return tuple(specs)


def seed_alt_spec(seed_alt: int) -> RunSpec:
    """Przebieg s1: inne ziarno, nic nie usunięte. Mierzy szum między dwoma treningami."""
    return RunSpec(run_id=SEED_ALT_RUN_ID, seed=seed_alt, removed=(), tags=("seed-alt",))


def gate_specs(
    randoms: Sequence[RunSpec], alt: RunSpec, *, train_seed: int, n_random: int = GATE_RANDOM_RUNS
) -> tuple[RunSpec, ...]:
    """Kolejka bramki: dokładne powtórzenie bazy, s1 i pierwsze n_random przebiegów losowych."""
    if len(randoms) < n_random:
        raise ValueError(f"bramka potrzebuje {n_random} przebiegów losowych, jest {len(randoms)}")
    repeat = RunSpec(run_id=REPEAT_RUN_ID, seed=train_seed, removed=(), tags=("gate", "repeat"))
    return (repeat, alt, *randoms[:n_random])


def _render(specs: Sequence[RunSpec]) -> str:
    lines = [json.dumps(spec.to_dict(), ensure_ascii=False) for spec in specs]
    return "[\n  " + ",\n  ".join(lines) + "\n]\n"


def write_queue(specs: Sequence[RunSpec], path: Path) -> bool:
    """Zapisuje kolejkę. True, gdy zapisano, False przy tej samej treści. Inna treść to FileExistsError."""
    target = Path(path)
    if target.exists():
        if load_queue(target) == tuple(specs):
            return False
        raise FileExistsError(f"{target} istnieje i ma inną treść. Usuń go ręcznie, jeśli to zamierzone")
    target.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(target, _render(specs))
    load_queue(target)
    return True


def _check_header(top: Mapping[str, Any], selection: PiecesSelection) -> str:
    method = top.get("method")
    if not isinstance(method, str) or METHOD_PATTERN.fullmatch(method) is None:
        raise ValueError(f"method {method!r}: dozwolone małe litery, cyfry i podkreślnik")
    if top.get("pieces_sha256") != selection.file_sha256:
        raise ValueError(
            f"pieces_sha256 {top.get('pieces_sha256')} nie jest sha256 pieces.json {selection.file_sha256}"
        )
    pieces = top.get("pieces")
    order = [item.get("piece") for item in pieces] if isinstance(pieces, list) else None
    if order != list(selection.indices):
        raise ValueError(f"utwory {order} różnią się od kolejności z pieces.json {list(selection.indices)}")
    return method


def _piece_units(item: Mapping[str, Any], k: int, train: frozenset[int]) -> tuple[int, ...]:
    raw = item.get("unit_ids")
    piece = item.get("piece")
    if not isinstance(raw, list) or len(raw) != k:
        raise ValueError(f"utwór {piece}: oczekiwano listy {k} unit_id")
    if not all(isinstance(unit, str | int) and not isinstance(unit, bool) for unit in raw):
        raise ValueError(f"utwór {piece}: unit_id musi być napisem albo liczbą całkowitą")
    try:
        units = [int(unit) for unit in raw]
    except ValueError as err:
        raise ValueError(f"utwór {piece}: unit_id musi być liczbą całkowitą: {err}") from err
    if len(set(units)) != k:
        raise ValueError(f"utwór {piece}: powtórzone unit_id")
    outside = sorted(set(units) - train)
    if outside:
        raise ValueError(f"utwór {piece}: unit_id spoza zbioru treningowego {outside[:5]}")
    return tuple(sorted(units))


def top20_specs(
    top: Mapping[str, Any], selection: PiecesSelection, *, train_units: Sequence[int], k: int, train_seed: int
) -> tuple[RunSpec, ...]:
    """Przebiegi top20-<metoda>-p<utwór> w kolejności oceny z pieces.json."""
    method = _check_header(top, selection)
    train = frozenset(train_units)
    specs = []
    for item in top["pieces"]:
        removed = _piece_units(item, k, train)
        piece = int(item["piece"])
        tags = ("top20", method, f"piece:{piece}")
        specs.append(RunSpec(run_id=f"top20-{method}-p{piece}", seed=train_seed, removed=removed, tags=tags))
    return tuple(specs)


def interleave(per_method: Sequence[Sequence[RunSpec]]) -> tuple[RunSpec, ...]:
    """Przebiegi utwór po utworze: dla każdego utworu po jednym przebiegu każdej metody, w ich kolejności."""
    lengths = {len(specs) for specs in per_method}
    if len(lengths) != 1:
        raise ValueError(f"metody mają różne liczby przebiegów: {sorted(lengths)}")
    return tuple(spec for group in zip(*per_method, strict=True) for spec in group)


def _report(path: Path, written: bool, count: int) -> None:
    state = "zapisany" if written else "bez zmian"
    print(f"{path}: {state}, liczba przebiegów {count}")


def _cmd_baseline(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    n_runs = args.n_runs or cfg.experiment.n_random
    k = args.k or cfg.experiment.units_removed
    units = train_unit_ids(paths.processed_dir())
    random = random_specs(units, n_runs=n_runs, k=k, draw_seed=args.draw_seed, train_seed=cfg.train.seed)
    alt = seed_alt_spec(cfg.experiment.seed_alt)
    gate = gate_specs(random, alt, train_seed=cfg.train.seed, n_random=min(GATE_RANDOM_RUNS, n_runs))
    for name, specs in (("random.json", random), ("seed1.json", (alt,)), ("gate.json", gate)):
        path = Path(args.out_dir) / name
        _report(path, write_queue(specs, path), len(specs))
    return 0


def _method_specs(
    method: str, results_dir: Path, selection: PiecesSelection, units: Sequence[int], *, k: int, seed: int
) -> tuple[RunSpec, ...]:
    top_path = Path(results_dir) / method / "top20.json"
    top = read_json_object(top_path)
    if top.get("method") != method:
        raise ValueError(f"{top_path}: method {top.get('method')!r} zamiast {method!r}")
    try:
        return top20_specs(top, selection, train_units=units, k=k, train_seed=seed)
    except ValueError as err:
        raise ValueError(f"{top_path}: {err}") from err


def _cmd_top20(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    k = args.k or cfg.experiment.units_removed
    selection = load_verified_selection(args.pieces, args.generated)
    units = train_unit_ids(paths.processed_dir())
    per_method = [
        _method_specs(method, args.results_dir, selection, units, k=k, seed=cfg.train.seed)
        for method in args.methods
    ]
    specs = interleave(per_method)
    path = Path(args.out_dir) / TOP20_QUEUE
    _report(path, write_queue(specs, path), len(specs))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Parser polecenia python -m partb.analysis.queues."""
    parser = argparse.ArgumentParser(prog="python -m partb.analysis.queues", description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("baseline", help="random.json z R1..R20, seed1.json z s1 i gate.json")
    baseline.add_argument("--out-dir", type=Path, default=RUNS_CONFIG_DIR)
    baseline.add_argument("--n-runs", type=int, default=None, help="domyślnie experiment.n_random")
    baseline.add_argument("--k", type=int, default=None, help="domyślnie experiment.units_removed")
    baseline.add_argument("--draw-seed", type=int, default=RANDOM_DRAW_SEED)
    baseline.set_defaults(handler=_cmd_baseline)
    top20 = commands.add_parser("top20", help="top20.json z results/b1/<metoda>/top20.json, utwór po utworze")
    top20.add_argument(
        "--methods",
        nargs="+",
        choices=TOP20_METHODS,
        default=list(TOP20_METHODS),
        help="metody w kolejności w każdej trójce, domyślnie gradcos clamp3 ngram",
    )
    top20.add_argument("--results-dir", type=Path, default=RESULTS_B1)
    top20.add_argument("--pieces", type=Path, default=DEFAULT_PIECES)
    top20.add_argument("--generated", type=Path, default=paths.interim_dir() / "generated.npy")
    top20.add_argument("--out-dir", type=Path, default=RUNS_CONFIG_DIR)
    top20.add_argument("--k", type=int, default=None, help="domyślnie experiment.units_removed")
    top20.set_defaults(handler=_cmd_top20)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia CLI. Zwraca kod wyjścia procesu."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        return int(args.handler(args))
    except (ValueError, OSError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
