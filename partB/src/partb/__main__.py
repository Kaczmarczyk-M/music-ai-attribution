"""CLI części B: python -m partb <komenda>.

download, prepare i stats idą do partb.data.cli.main. Moduł danych ładowany jest dopiero wtedy,
więc te komendy nie importują torch. train, queue, check-determinism, logp i check-config obsługuje core.
Przed pierwszym użyciem CUDA CLI ustawia CUBLAS_WORKSPACE_CONFIG=:4096:8, jeśli zmiennej nie ma.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from partb.config import SDPA_BACKENDS

DATA_COMMANDS = ("download", "prepare", "stats")
DATA_CLI = "partb.data.cli"
DEVICES = ("auto", "cpu", "cuda")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DEFAULT_CHECK_STEPS = 30

logger = logging.getLogger("partb")


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"oczekiwano liczby dodatniej, jest {text}")
    return value


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", type=Path, default=None, help="plik TOML, domyślnie configs/experiment.toml"
    )
    parser.add_argument(
        "--device", choices=DEVICES, default="auto", help="auto wybiera CUDA, gdy jest dostępna"
    )


def _add_train_parsers(commands: argparse._SubParsersAction) -> None:
    train = commands.add_parser("train", help="jeden przebieg ze specyfikacji JSON")
    train.add_argument("--spec", type=Path, required=True, help="JSON z polami run_id, seed, removed, tags")
    train.add_argument(
        "--pieces", type=Path, default=None, help="utwory .npy [N, L]: log p trafi do logp_<hash>.npy"
    )
    _add_common(train)
    train.set_defaults(handler=_cmd_train)
    queue = commands.add_parser("queue", help="lista przebiegów, wznawiana po awarii")
    queue.add_argument("queue_file", type=Path, help="JSON z listą specyfikacji")
    queue.add_argument("--pieces", type=Path, default=None, help="utwory .npy do log p po każdym przebiegu")
    _add_common(queue)
    queue.set_defaults(handler=_cmd_queue)


def _add_check_parser(commands: argparse._SubParsersAction) -> None:
    check = commands.add_parser("check-determinism", help="dwa krótkie treningi w osobnych procesach")
    check.add_argument("--steps", type=_positive_int, default=DEFAULT_CHECK_STEPS)
    check.add_argument("--real-model", action="store_true", help="architektura z experiment.toml")
    check.add_argument("--sdpa-backend", choices=SDPA_BACKENDS, default=None)
    check.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    check.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    _add_common(check)
    check.set_defaults(handler=_cmd_check)


def _add_logp_parser(commands: argparse._SubParsersAction) -> None:
    logp = commands.add_parser("logp", help="log p utworów pod modelem gotowego przebiegu")
    logp.add_argument("--run", required=True, help="run_id albo ścieżka katalogu przebiegu")
    logp.add_argument("--pieces", type=Path, required=True, help="utwory .npy [N, L] bez BOS")
    logp.add_argument(
        "--out", type=Path, default=None, help="domyślnie <przebieg>/logp_<12 znaków sha256 utworów>.npy"
    )
    logp.add_argument("--batch-size", type=_positive_int, default=None)
    _add_common(logp)
    logp.set_defaults(handler=_cmd_logp)


def _add_check_config_parser(commands: argparse._SubParsersAction) -> None:
    check = commands.add_parser("check-config", help="sprawdza experiment.toml i pliki kolejek")
    check.add_argument("queue_files", type=Path, nargs="*", help="domyślnie wszystkie configs/runs/*.json")
    check.add_argument(
        "--config", type=Path, default=None, help="plik TOML, domyślnie configs/experiment.toml"
    )
    check.set_defaults(handler=_cmd_check_config)


def build_parser() -> argparse.ArgumentParser:
    """Parser argumentów CLI ze wszystkimi komendami części B."""
    parser = argparse.ArgumentParser(prog="python -m partb", description="X5 część B: dane, trening i log p.")
    parser.add_argument("-v", "--verbose", action="store_true", help="logi DEBUG i pełne ślady błędów")
    commands = parser.add_subparsers(dest="command", required=True, metavar="KOMENDA")
    for name in DATA_COMMANDS:
        commands.add_parser(name, help="przekazywane do partb.data.cli", add_help=False)
    _add_train_parsers(commands)
    _add_check_parser(commands)
    _add_logp_parser(commands)
    _add_check_config_parser(commands)
    return parser


def _cmd_train(args: argparse.Namespace) -> int:
    from partb.config import load_config
    from partb.harness import execute_run, load_spec_file

    spec = load_spec_file(args.spec)
    manifest = execute_run(spec, load_config(args.config), device=args.device, pieces=args.pieces)
    print(
        f"{manifest['run_id']}: val_loss {manifest['val_loss']:.4f}, model.pt {manifest['model_sha256'][:16]}"
    )
    return 0


def _cmd_queue(args: argparse.Namespace) -> int:
    from partb.harness import run_queue

    report = run_queue(args.queue_file, config_path=args.config, device=args.device, pieces=args.pieces)
    print(report.message)
    return 0 if report.ok else 1


def _cmd_check(args: argparse.Namespace) -> int:
    from partb.determinism_check import CheckSettings, format_report, run_check, run_worker

    settings = CheckSettings(
        device=args.device,
        steps=args.steps,
        real_model=args.real_model,
        sdpa_backend=args.sdpa_backend,
        compile=args.compile,
        config_path=args.config,
    )
    if args.worker_out is not None:
        run_worker(settings, args.worker_out)
        return 0
    report = run_check(settings)
    print(format_report(report, settings))
    return 0 if report.identical else 1


def _complete_run_dir(run: str) -> Path:
    """Katalog ukończonego przebiegu, którego model.pt ma sha256 z manifestu."""
    from partb import paths
    from partb.fileio import file_sha256, read_json_object

    run_dir = Path(run) if ("/" in run or Path(run).is_absolute()) else paths.runs_dir() / run
    if not (run_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"{run_dir}: brak manifest.json, przebieg nie jest ukończony")
    expected = read_json_object(run_dir / "manifest.json").get("model_sha256")
    model_path = run_dir / "model.pt"
    if not model_path.is_file() or file_sha256(model_path) != expected:
        raise ValueError(f"{model_path}: model_sha256 pliku różni się od manifestu, przebieg jest uszkodzony")
    return run_dir


def _cmd_logp(args: argparse.Namespace) -> int:
    import numpy as np

    from partb import paths
    from partb.config import load_config
    from partb.dataset import load_vocab
    from partb.fileio import file_sha256
    from partb.logp_store import compute_logp, default_logp_path
    from partb.train import resolve_device

    cfg = load_config(args.config)
    run_dir = _complete_run_dir(args.run)
    out = args.out if args.out is not None else default_logp_path(run_dir, file_sha256(args.pieces))
    bos_id = load_vocab(paths.processed_dir() / "vocab.json").bos_id
    record = compute_logp(
        run_dir,
        cfg.model,
        args.pieces,
        out,
        bos_id=bos_id,
        batch_size=args.batch_size or cfg.eval.logp_batch_size,
        device=resolve_device(args.device),
    )
    values = np.load(record.path, allow_pickle=False)
    print(f"log p {values.shape[0]} utworów, średnia {values.mean():.4f}, zapis: {out} i opis .json obok")
    return 0


def _cmd_check_config(args: argparse.Namespace) -> int:
    from partb import paths
    from partb.config import DEFAULT_CONFIG_PATH, load_config
    from partb.harness import load_queue

    load_config(args.config)
    queues = args.queue_files or sorted((paths.CONFIGS_DIR / "runs").glob("*.json"))
    counts = [f"{Path(queue).name}: poprawny, liczba przebiegów {len(load_queue(queue))}" for queue in queues]
    print(f"{(args.config or DEFAULT_CONFIG_PATH).name}: poprawny")
    print("\n".join(counts))
    return 0


VERBOSE_FLAGS = ("-v", "--verbose")


def _data_command(arguments: Sequence[str]) -> str | None:
    """Komenda danych po pominięciu początkowych -v i --verbose. None, gdy to inna komenda."""
    for item in arguments:
        if item in VERBOSE_FLAGS:
            continue
        return item if item in DATA_COMMANDS else None
    return None


def _run_data_command(command: str, arguments: list[str]) -> int:
    """Przekazuje pełną listę argumentów do modułu danych. Brak modułu daje czytelny błąd zamiast śladu."""
    try:
        module = importlib.import_module(DATA_CLI)
    except ModuleNotFoundError as err:
        if err.name != DATA_CLI:
            raise
        print(f"Błąd: brak modułu {DATA_CLI}, który obsługuje komendę {command}", file=sys.stderr)
        return 1
    return int(module.main(arguments))


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia CLI. Zwraca kod wyjścia procesu."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    command = _data_command(arguments)
    if command is not None:
        return _run_data_command(command, arguments)
    from partb.determinism import ensure_cublas_workspace_env

    ensure_cublas_workspace_env()
    args = build_parser().parse_args(arguments)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format=LOG_FORMAT)
    try:
        return int(args.handler(args))
    except (ValueError, OSError, RuntimeError) as err:
        logger.debug("pełny ślad błędu", exc_info=True)
        print(f"Błąd: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
