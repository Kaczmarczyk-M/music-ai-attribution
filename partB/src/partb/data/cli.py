"""CLI danych: download, prepare i stats.

Wywołanie: uv run python -m partb <komenda>. Core przekazuje te komendy do main bez importu torch.
Błędy kończą się komunikatem "Błąd: ..." na stderr i kodem 1. Pełny ślad daje opcja -v.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from partb import paths
from partb.data import registry
from partb.data.download import download_all
from partb.data.pipeline import STATS_NAME, default_workers, run_prepare, run_stats
from partb.data.settings import load_settings
from partb.data.stats import format_table

logger = logging.getLogger("partb.data")

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
MEBIBYTE = 1 << 20


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"oczekiwano liczby całkowitej, jest {text}") from err
    if value < 1:
        raise argparse.ArgumentTypeError(f"oczekiwano liczby dodatniej, jest {text}")
    return value


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=None, help="plik TOML, domyślnie configs/data.toml")
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=default_workers(),
        help="liczba procesów, domyślnie min(8, CPU)",
    )


def _add_verbose(parser: argparse.ArgumentParser, default: object) -> None:
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=default, help="więcej logów i pełny ślad błędów"
    )


def build_parser() -> argparse.ArgumentParser:
    """Parser komend danych. Opcja -v działa przed komendą i po niej."""
    parser = argparse.ArgumentParser(prog="python -m partb", description="Dane części B.")
    _add_verbose(parser, False)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="pobiera pliki z rejestru i sprawdza sha256")
    download.add_argument("--only", nargs="+", metavar="NAME", help="tylko wskazane pozycje rejestru")
    download.add_argument("--list", action="store_true", help="wypisuje rejestr i kończy")
    download.set_defaults(handler=_cmd_download)
    prepare = commands.add_parser("prepare", help="tworzy processed/ z archiwum Lakh w raw/")
    _add_run_options(prepare)
    prepare.add_argument("--force", action="store_true", help="nadpisuje istniejące processed/")
    prepare.set_defaults(handler=_cmd_prepare)
    stats = commands.add_parser("stats", help="długości w tokenach i liczba grup na każde E")
    _add_run_options(stats)
    stats.set_defaults(handler=_cmd_stats)
    for command in (download, prepare, stats):
        # SUPPRESS: bez -v po komendzie zostaje wartość ustawiona przed komendą.
        _add_verbose(command, argparse.SUPPRESS)
    return parser


def format_registry(assets: Sequence[registry.Asset]) -> str:
    """Rejestr jako tabela tekstowa. Rozmiary w MiB, kolumny bez ucinania tekstu."""
    widths = [max(len(getattr(asset, key)) for asset in assets) for key in ("name", "license", "needed_for")]
    return "\n".join(
        f"{asset.name:<{widths[0]}}  {asset.size_bytes / MEBIBYTE:>8.1f} MiB  "
        f"{asset.license:<{widths[1]}}  {asset.needed_for:<{widths[2]}}  {asset.dest}"
        for asset in assets
    )


def _cmd_download(args: argparse.Namespace) -> int:
    if args.list:
        print(format_registry(registry.ASSETS))
        return 0
    for path in download_all(tuple(args.only) if args.only else None):
        print(path)
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    manifest = run_prepare(load_settings(args.config), workers=args.workers, force=args.force)
    units = manifest["units"]
    print(
        f"zapisano {paths.processed_dir()}: train {units['train']}, val {units['val']}, "
        f"heldout {units['heldout']}, E={units['tokens_per_unit']}, słownik {manifest['vocab']['vocab_size']}"
    )
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    print(format_table(run_stats(load_settings(args.config), workers=args.workers)))
    print(f"zapisano {paths.processed_dir() / STATS_NAME}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia komend danych. Zwraca kod wyjścia: 0 sukces, 1 błąd."""
    args = build_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format=LOG_FORMAT)
    try:
        return int(args.handler(args))
    except (ValueError, OSError, RuntimeError) as err:
        logger.debug("pełny ślad błędu", exc_info=True)
        print(f"Błąd: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
