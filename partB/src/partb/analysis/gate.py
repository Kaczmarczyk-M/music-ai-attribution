"""Bramka przed B1, krok 15 raportu: czy usunięcie 20 utworów widać ponad szumem treningu.

Dla każdego utworu treningowego liczę średni log p tokenu na jego oknach z treningu, opis
i pamięć wyniku w data/interim/unit_logp są w partb.analysis.unit_logp.
Szum utworu to s1 minus base, czyli różnica dwóch treningów z innym ziarnem. noise_sd to jego
odchylenie standardowe po 1000 utworach, z ddof=1. Spadek utworu w przebiegu R to base minus R.
Przebieg R przechodzi, gdy mediana spadku usuniętych przekracza medianę spadku zostawionych
o co najmniej threshold_sd razy noise_sd. Bramka efektu patrzy na wszystkie przebiegi R razem:
mediana spadku po wszystkich parach przebieg i usunięty utwór kontra ta sama mediana dla
zostawionych. Wynik każdego przebiegu R jest w pliku obok.
Druga część to dokładne powtórzenie: log p wygenerowanych utworów pod base i base-repeat różni
się najwyżej o 1e-4 nata. Cała bramka przechodzi, gdy przechodzą obie części.
Przed liczeniem sprawdzam specyfikację z manifestu każdego przebiegu. base i base-repeat mają ziarno
train.seed i nic nie usuwają, s1 ma ziarno experiment.seed_alt i nic nie usuwa, każdy R ma ziarno
train.seed i dokładnie experiment.units_removed usuniętych utworów. Wszystkie, razem z base-repeat,
mają tę samą konfigurację, dane, kod treningu i urządzenie.

Polecenie, na wspólnej karcie pod flock ~/code/siwy/scratch/gpu.lock:
uv run python -m partb.analysis.gate --pieces data/interim/generated.npy --device cuda
Kod wyjścia 0, gdy bramka przechodzi, 1 przy niezdanej bramce albo błędzie.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.analysis.gate_runs import RunInfo, check_same_provenance, check_specs, read_run
from partb.analysis.unit_logp import cached_unit_logp
from partb.config import load_config
from partb.dataset import load_processed
from partb.fileio import file_sha256, sha256_json, write_json_atomic
from partb.logp_store import load_logp
from partb.train import resolve_device

logger = logging.getLogger(__name__)

GATE_RANDOM_RUNS = tuple(f"R{number}" for number in range(1, 7))
DEFAULT_OUT = paths.PARTB_ROOT / "results" / "gate" / "effect.json"
THRESHOLD_SD = 2.0
REPEAT_TOLERANCE = 1e-4


@dataclass(frozen=True)
class RandomRun:
    """Średni log p tokenu utworów treningowych pod przebiegiem R i jego usunięte unit_id."""

    run_id: str
    unit_logp: np.ndarray
    removed: tuple[int, ...]


def _gap(removed_drop: np.ndarray, kept_drop: np.ndarray, sd: float, threshold_sd: float) -> dict[str, Any]:
    removed_median, kept_median = float(np.median(removed_drop)), float(np.median(kept_drop))
    gap = removed_median - kept_median
    return {
        "n_removed": int(removed_drop.size),
        "n_kept": int(kept_drop.size),
        "removed_median_drop": removed_median,
        "kept_median_drop": kept_median,
        "removed_mean_drop": float(np.mean(removed_drop)),
        "kept_mean_drop": float(np.mean(kept_drop)),
        "gap": gap,
        "gap_in_noise_sd": gap / sd,
        "passed": bool(gap >= threshold_sd * sd),
    }


def _removed_mask(units: np.ndarray, run: RandomRun) -> np.ndarray:
    outside = sorted(set(run.removed) - set(units.tolist()))
    if outside:
        raise ValueError(f"{run.run_id}: usunięte unit_id spoza zbioru treningowego {outside[:5]}")
    return np.isin(units, np.asarray(run.removed, dtype=units.dtype))


def effect_summary(
    units: np.ndarray, base: np.ndarray, alt: np.ndarray, runs: Sequence[RandomRun], *, threshold_sd: float
) -> dict[str, Any]:
    """Liczby bramki efektu. Wartości to średni log p tokenu w natach, w kolejności units."""
    noise = alt - base
    sd = float(np.std(noise, ddof=1))
    if not sd > 0:
        raise ValueError(f"odchylenie szumu s1 minus base wynosi {sd}, bramka nie ma skali")
    per_run, removed_drops, kept_drops = [], [], []
    for run in runs:
        mask = _removed_mask(units, run)
        drop = base - run.unit_logp
        removed_drops.append(drop[mask])
        kept_drops.append(drop[~mask])
        per_run.append({"run_id": run.run_id, **_gap(drop[mask], drop[~mask], sd, threshold_sd)})
    pooled = _gap(np.concatenate(removed_drops), np.concatenate(kept_drops), sd, threshold_sd)
    return {
        "threshold_noise_sd": threshold_sd,
        "noise": {
            "definition": "s1 minus base, średni log p tokenu na utwór treningowy",
            "sd": sd,
            "mean": float(np.mean(noise)),
            "median_abs": float(np.median(np.abs(noise))),
            "n_units": int(noise.size),
        },
        "base_mean_token_logp": float(np.mean(base)),
        "alt_mean_token_logp": float(np.mean(alt)),
        "random_runs": per_run,
        "pooled": pooled,
        "all_runs_passed": all(item["passed"] for item in per_run),
        "passed": pooled["passed"],
    }


def repeat_check(base_dir: Path, repeat_dir: Path, pieces: Path, *, tolerance: float) -> dict[str, Any]:
    """Największa różnica log p utworów między bazą a jej dokładnym powtórzeniem."""
    base, repeat = load_logp(base_dir, pieces), load_logp(repeat_dir, pieces)
    if base.shape != repeat.shape:
        raise ValueError(f"log p bazy {base.shape} i powtórzenia {repeat.shape} mają różne kształty")
    max_diff = float(np.max(np.abs(base - repeat)))
    return {
        "base": Path(base_dir).name,
        "repeat": Path(repeat_dir).name,
        "pieces_sha256": file_sha256(pieces),
        "n_pieces": int(base.size),
        "max_abs_diff": max_diff,
        "tolerance": tolerance,
        "passed": bool(max_diff <= tolerance),
    }


def build_parser() -> argparse.ArgumentParser:
    """Parser polecenia python -m partb.analysis.gate."""
    parser = argparse.ArgumentParser(prog="python -m partb.analysis.gate", description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--pieces", type=Path, default=paths.interim_dir() / "generated.npy")
    parser.add_argument("--base", default="base")
    parser.add_argument("--alt", default="s1")
    parser.add_argument("--repeat", default="base-repeat")
    parser.add_argument("--random", nargs="+", default=list(GATE_RANDOM_RUNS))
    parser.add_argument("--cache-dir", type=Path, default=paths.interim_dir() / "unit_logp")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold-sd", type=float, default=THRESHOLD_SD)
    parser.add_argument("--tolerance", type=float, default=REPEAT_TOLERANCE)
    parser.add_argument("--k", type=int, default=None, help="usunięte w każdym R, domyślnie units_removed")
    return parser


def _runs_report(runs: Sequence[RunInfo]) -> dict[str, Any]:
    return {
        run.run_id: {"model_sha256": run.model_sha256, "seed": run.seed, "removed": list(run.removed)}
        for run in runs
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config)
    device = resolve_device(args.device)
    runs_dir = paths.runs_dir()
    run_ids = [args.base, args.alt, *args.random]
    infos = tuple(read_run(runs_dir / run_id) for run_id in run_ids)
    repeat_info = read_run(runs_dir / args.repeat)
    check_same_provenance((*infos, repeat_info))
    check_specs(
        infos[0],
        repeat_info,
        infos[1],
        infos[2:],
        train_seed=cfg.train.seed,
        seed_alt=cfg.experiment.seed_alt,
        k=args.k or cfg.experiment.units_removed,
    )
    data = load_processed(cfg.model.block_size)

    def logp_of(run_id: str) -> np.ndarray:
        return cached_unit_logp(
            runs_dir / run_id,
            args.cache_dir,
            model_cfg=cfg.model,
            data=data,
            batch_size=cfg.eval.logp_batch_size,
            device=device,
        )

    units = np.asarray(data.train.row_unit_ids, dtype=np.int64)
    randoms = tuple(RandomRun(info.run_id, logp_of(info.run_id), info.removed) for info in infos[2:])
    effect = effect_summary(
        units, logp_of(args.base), logp_of(args.alt), randoms, threshold_sd=args.threshold_sd
    )
    repeat = repeat_check(runs_dir / args.base, runs_dir / args.repeat, args.pieces, tolerance=args.tolerance)
    return {
        "runs": _runs_report((*infos, repeat_info)),
        "provenance": dict(infos[0].provenance),
        "train_unit_ids_sha256": sha256_json(list(data.train.row_unit_ids)),
        "logp_device": str(device),
        "effect": effect,
        "repeat": repeat,
        "passed": bool(effect["passed"] and repeat["passed"]),
    }


def _print_summary(result: Mapping[str, Any], out: Path) -> None:
    effect, repeat = result["effect"], result["repeat"]
    print(f"szum s1 minus base: sd {effect['noise']['sd']:.6f} nata na token")
    for run in effect["random_runs"]:
        print(
            f"{run['run_id']}: mediana spadku usuniętych {run['removed_median_drop']:.6f}, "
            f"zostawionych {run['kept_median_drop']:.6f}, różnica {run['gap_in_noise_sd']:.2f} sd"
        )
    pooled = effect["pooled"]
    print(f"razem: różnica {pooled['gap_in_noise_sd']:.2f} sd, próg {effect['threshold_noise_sd']} sd")
    print(f"powtórzenie: max różnica log p {repeat['max_abs_diff']:.3g}, próg {repeat['tolerance']}")
    print(f"bramka: {'PRZESZŁA' if result['passed'] else 'NIE PRZESZŁA'}. Wynik w {out}")


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia CLI. 0, gdy bramka przechodzi, 1 przy niezdanej bramce albo błędzie."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        result = _run(args)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(args.out, result)
    except (ValueError, OSError, RuntimeError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        return 1
    _print_summary(result, args.out)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
