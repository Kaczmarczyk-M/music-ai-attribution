"""Wiersz poleceń B0: prepare, run i report."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from b0.settings import METHODS, PROJECTIONS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="b0", description="B0: LDS GradDot i GradCos na benchmarku dattri")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="układ katalogu benchmarku z lokalnych plików, bez sieci")
    prep.add_argument("--raw", type=Path, required=True, help="katalog data/raw/dattri_benchmark")
    prep.add_argument("--bench", type=Path, required=True, help="katalog roboczy benchmarku")
    run = sub.add_parser("run", help="jeden przebieg: metoda i projekcja")
    run.add_argument("--bench", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True, help="katalog na <run>.json i macierz wpływu")
    run.add_argument("--method", choices=sorted(METHODS), required=True)
    run.add_argument("--projection", choices=sorted(PROJECTIONS), required=True)
    run.add_argument("--device", default="cuda")
    run.add_argument("--train-batch-size", type=int, default=64)
    run.add_argument("--test-batch-size", type=int, default=64)
    run.add_argument("--seed", type=int, default=0, help="ziarno random, numpy i torch przed load_benchmark")
    run.add_argument(
        "--single-pass",
        action="store_true",
        help="obie metody z jednego przejścia, każdy gradient liczony i rzutowany raz",
    )
    run.add_argument("--fixed-windows", action="store_true", help="diagnostyka: okna od początku utworu")
    rep = sub.add_parser("report", help="zbiera przebiegi w jeden JSON")
    rep.add_argument("--runs", type=Path, required=True)
    rep.add_argument("--bench", type=Path, required=True)
    rep.add_argument("--out", type=Path, required=True)
    rep.add_argument("--note", action="append", default=[], help="uwaga do raportu, można powtarzać")
    return parser


def _run(args: argparse.Namespace) -> int:
    from b0.benchmark import RunConfig, run

    cfg = RunConfig(
        bench=args.bench,
        out_dir=args.out_dir,
        method=args.method,
        projection=args.projection,
        device=args.device,
        train_batch_size=args.train_batch_size,
        test_batch_size=args.test_batch_size,
        seed=args.seed,
        fixed_windows=args.fixed_windows,
        single_pass=args.single_pass,
    )
    for result in run(cfg):
        print(f"{result['run']}: LDS {result['lds_mean']:.4f}, ARIA {result['aria_table1']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Punkt wejścia: python -m b0 <prepare|run|report>."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        from b0.layout import prepare

        info = prepare(args.raw, args.bench)
        print(f"prepare: gotowe, checkpoint {info['checkpoint']}")
        return 0
    if args.command == "run":
        return _run(args)
    from b0.report import write_report

    report = write_report(args.runs, args.bench, args.out, args.note)
    for row in report["summary"]:
        lds_text = f"LDS {row['lds_mean']:.4f}"
        print(f"{row['run']}: {lds_text}, ARIA {row['aria_table1']}, różnica {row['diff_vs_aria']}")
    return 0
