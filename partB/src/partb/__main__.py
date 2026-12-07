"""CLI części B: python -m partb <komenda>.

download, prepare i stats idą do partb.data.cli.main. Moduł danych ładowany jest dopiero wtedy,
więc te komendy nie importują torch. train, queue, check-determinism, logp, generate
i check-config obsługuje core.
Komendy analizy z ANALYSIS_COMMANDS idą do main(argv) modułu z partb.analysis, importowanego dopiero
w chwili wywołania. Moduł dostaje argumenty bez nazwy komendy. -v przed komendą włącza logi DEBUG,
a modułom z własną opcją -v przekazuję ją na końcu argumentów.
Przed pierwszym użyciem CUDA CLI ustawia CUBLAS_WORKSPACE_CONFIG=:4096:8 i TRITON_DEFAULT_FP_FUSION=1,
jeśli zmiennych nie ma. Opcja -v działa przed komendą i po niej.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, ModuleType

from partb.config import SDPA_BACKENDS

DATA_COMMANDS = ("download", "prepare", "stats")
DATA_CLI = "partb.data.cli"
DEVICES = ("auto", "cpu", "cuda")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DEFAULT_CHECK_STEPS = 30
VERBOSE_FLAGS = ("-v", "--verbose")

logger = logging.getLogger("partb")


@dataclass(frozen=True)
class AnalysisCommand:
    """Komenda analizy: moduł z main(argv), opis do --help i potrzeby środowiska."""

    module: str
    help: str
    torch_env: bool = False
    verbose_flag: bool = False


PKG = "partb.analysis."
ANALYSIS_COMMANDS = MappingProxyType(
    {
        "pieces": AnalysisCommand(PKG + "pieces", "B1: wybór ocenianych utworów do results/b1/pieces.json"),
        "queues": AnalysisCommand(PKG + "queues", "kolejki retreningów: baseline albo top20"),
        "gate": AnalysisCommand(PKG + "gate", "bramka efektu i powtórzenie bazy, kod 1 przy porażce", True),
        "b3": AnalysisCommand(PKG + "copies", "B3: najdłuższy wspólny ciąg interwałów z train", False, True),
        "ngram": AnalysisCommand(
            PKG + "ngrams", "B1: metoda ngram, n-gramy interwałów z TF-IDF", False, True
        ),
        "gradcos": AnalysisCommand(
            PKG + "gradients", "B1: GradCos i GradDot na dokładnych gradientach", True, True
        ),
        "clamp3": AnalysisCommand(PKG + "clamp3_embed", "B1: cosinus embeddingów CLaMP 3", False, True),
        "audit": AnalysisCommand(PKG + "audit", "B1: udział skopiowanych źródeł w top-20 i huby list"),
        "collapse": AnalysisCommand(PKG + "collapse", "B1: diagnostyka zapaści ARIA, kappa, r1, r2:5 i p"),
        "verdict": AnalysisCommand(PKG + "verdict", "krok 19: reguła na utwór, bootstrap i swoistość"),
    }
)
FORWARDED_COMMANDS = (*DATA_COMMANDS, *ANALYSIS_COMMANDS)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"oczekiwano liczby dodatniej, jest {text}")
    return value


def _add_verbose(parser: argparse.ArgumentParser, default: object) -> None:
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=default, help="logi DEBUG i pełne ślady błędów"
    )


def _add_common(parser: argparse.ArgumentParser) -> None:
    # SUPPRESS: bez -v po komendzie zostaje wartość ustawiona przed komendą.
    _add_verbose(parser, argparse.SUPPRESS)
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
    check.add_argument(
        "--steps",
        type=_positive_int,
        default=DEFAULT_CHECK_STEPS,
        help=f"liczba kroków każdego treningu, domyślnie {DEFAULT_CHECK_STEPS}",
    )
    check.add_argument("--real-model", action="store_true", help="architektura i batch z experiment.toml")
    check.add_argument(
        "--sdpa-backend",
        choices=SDPA_BACKENDS,
        default=None,
        help="backend attention, domyślnie train.sdpa_backend z experiment.toml. Na CPU zawsze math",
    )
    check.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="torch.compile, domyślnie train.compile z experiment.toml. Na CPU zawsze bez compile",
    )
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
    logp.add_argument(
        "--batch-size",
        type=_positive_int,
        default=None,
        help="domyślnie eval.logp_batch_size. Inna wartość wymaga --out",
    )
    _add_common(logp)
    logp.set_defaults(handler=_cmd_logp)


def _add_generate_parser(commands: argparse._SubParsersAction) -> None:
    from partb.generate import DEFAULT_BATCH_SIZE, DEFAULT_SEED

    gen = commands.add_parser(
        "generate", help="utwory eksperymentu od BOS pod modelem gotowego przebiegu, zapis .npy i .json"
    )
    gen.add_argument("--run", default="base", help="run_id albo ścieżka katalogu przebiegu, domyślnie base")
    gen.add_argument("--out", type=Path, default=None, help="plik .npy, domyślnie data/interim/generated.npy")
    gen.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"ziarno losowania, domyślnie {DEFAULT_SEED}"
    )
    gen.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
        help=f"utwory generowane naraz, domyślnie {DEFAULT_BATCH_SIZE}. Wpływa na wynik",
    )
    gen.add_argument("--force", action="store_true", help="nadpisuje istniejący plik wyniku")
    _add_common(gen)
    gen.set_defaults(handler=_cmd_generate)


def _add_check_config_parser(commands: argparse._SubParsersAction) -> None:
    check = commands.add_parser("check-config", help="sprawdza experiment.toml i pliki kolejek")
    check.add_argument("queue_files", type=Path, nargs="*", help="domyślnie wszystkie configs/runs/*.json")
    check.add_argument(
        "--config", type=Path, default=None, help="plik TOML, domyślnie configs/experiment.toml"
    )
    _add_verbose(check, argparse.SUPPRESS)
    check.set_defaults(handler=_cmd_check_config)


def build_parser() -> argparse.ArgumentParser:
    """Parser argumentów CLI ze wszystkimi komendami części B."""
    parser = argparse.ArgumentParser(
        prog="python -m partb", description="X5 część B: dane, trening, log p i analiza."
    )
    _add_verbose(parser, False)
    commands = parser.add_subparsers(dest="command", required=True, metavar="KOMENDA")
    for name in DATA_COMMANDS:
        commands.add_parser(name, help="przekazywane do partb.data.cli", add_help=False)
    for name, command in ANALYSIS_COMMANDS.items():
        commands.add_parser(name, help=command.help, add_help=False)
    _add_train_parsers(commands)
    _add_check_parser(commands)
    _add_logp_parser(commands)
    _add_generate_parser(commands)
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
    from partb.generate import complete_run_dir

    return complete_run_dir(run)


@dataclass(frozen=True)
class LogpSettings:
    batch_size: int
    device: str


def _logp_output(run_dir: Path, pieces: Path, used: LogpSettings, queue_batch_size: int) -> Path:
    """Domyślny plik wyniku. Należy do kolejki, więc inny batch albo urządzenie niż w kolejce to błąd."""
    from partb.fileio import file_sha256, read_json_object
    from partb.logp_store import default_logp_path

    run_device = read_json_object(run_dir / "manifest.json").get("device")
    if used.batch_size != queue_batch_size or used.device != run_device:
        raise ValueError(
            f"batch {used.batch_size} i urządzenie {used.device} różnią się od ustawień kolejki: batch "
            f"{queue_batch_size}, urządzenie przebiegu {run_device}. Domyślny plik log p należy "
            "do kolejki. Podaj --out z inną ścieżką."
        )
    return default_logp_path(run_dir, file_sha256(pieces))


def _cmd_logp(args: argparse.Namespace) -> int:
    import numpy as np

    from partb import paths
    from partb.config import load_config
    from partb.dataset import load_vocab
    from partb.logp_store import compute_logp
    from partb.train import resolve_device

    cfg = load_config(args.config)
    run_dir = _complete_run_dir(args.run)
    device = resolve_device(args.device)
    used = LogpSettings(args.batch_size or cfg.eval.logp_batch_size, str(device))
    out = args.out or _logp_output(run_dir, args.pieces, used, cfg.eval.logp_batch_size)
    vocab = load_vocab(paths.processed_dir() / "vocab.json")
    record = compute_logp(
        run_dir,
        cfg.model,
        args.pieces,
        out,
        bos_id=vocab.bos_id,
        pad_id=vocab.pad_id,
        batch_size=used.batch_size,
        device=device,
    )
    values = np.load(record.path, allow_pickle=False)
    print(f"log p {values.shape[0]} utworów, średnia {values.mean():.4f}, zapis: {out} i opis .json obok")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from partb.config import load_config
    from partb.generate import GenerateOptions, default_out_path, generate_for_run
    from partb.train import resolve_device

    out = args.out or default_out_path()
    options = GenerateOptions(
        seed=args.seed, batch_size=args.batch_size, device=resolve_device(args.device), force=args.force
    )
    record = generate_for_run(args.run, load_config(args.config), out, options=options)
    print(
        f"wygenerowano {record['count']} utworów po {record['length']} tokenów, "
        f"ziarno {record['seed']}, zapis: {out} i opis .json obok"
    )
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


def _forwarded_command(arguments: Sequence[str]) -> tuple[int, str] | None:
    """Pozycja i nazwa komendy przekazywanej do modułu, po pominięciu początkowych -v. None dla core."""
    for position, item in enumerate(arguments):
        if item in VERBOSE_FLAGS:
            continue
        return (position, item) if item in FORWARDED_COMMANDS else None
    return None


def _import_command_module(module_name: str, command: str) -> ModuleType | None:
    """Moduł komendy. Brak modułu daje czytelny błąd zamiast śladu i None."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as err:
        if err.name != module_name:
            raise
        print(f"Błąd: brak modułu {module_name}, który obsługuje komendę {command}", file=sys.stderr)
        return None


def _run_data_command(command: str, arguments: list[str]) -> int:
    """Przekazuje pełną listę argumentów do modułu danych."""
    module = _import_command_module(DATA_CLI, command)
    return 1 if module is None else int(module.main(arguments))


def _run_analysis_command(name: str, verbose: bool, rest: list[str]) -> int:
    """Woła main(argv) modułu analizy z argumentami po nazwie komendy. Błędy dają kod 1."""
    command = ANALYSIS_COMMANDS[name]
    if verbose:
        logging.basicConfig(level=logging.DEBUG, format=LOG_FORMAT)
    if command.torch_env:
        from partb.determinism import ensure_cublas_workspace_env, ensure_triton_fp_fusion_env

        ensure_cublas_workspace_env()
        ensure_triton_fp_fusion_env()
    module = _import_command_module(command.module, name)
    if module is None:
        return 1
    argv = [*rest, "-v"] if verbose and command.verbose_flag else rest
    try:
        return int(module.main(argv))
    except (ValueError, OSError, RuntimeError) as err:
        logger.debug("pełny ślad błędu", exc_info=True)
        print(f"Błąd: {err}", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia CLI. Zwraca kod wyjścia procesu."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    forwarded = _forwarded_command(arguments)
    if forwarded is not None:
        position, command = forwarded
        if command in DATA_COMMANDS:
            return _run_data_command(command, arguments)
        return _run_analysis_command(command, position > 0, arguments[position + 1 :])
    from partb.determinism import ensure_cublas_workspace_env, ensure_triton_fp_fusion_env

    ensure_cublas_workspace_env()
    ensure_triton_fp_fusion_env()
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
