"""CLI części B: python -m partb <komenda>.

download, prepare i stats idą w całości do partb.data.cli, który sam obsługuje -v, logi i błędy.
Moduł danych ładowany jest dopiero wtedy, więc te komendy nie importują torch.
Komendy analizy z ANALYSIS_COMMANDS idą do main(argv) modułu z partb.analysis, importowanego dopiero
w chwili wywołania. Moduł dostaje argumenty bez nazwy komendy i bez -v.
train, queue, check-determinism, logp, generate i check-config obsługuje ten moduł.
Dla komend analizy i core logi, -v i komunikat "Błąd: ..." są tylko tutaj. -v przed komendą
albo po niej włącza logi DEBUG i pełny ślad błędu.
Przed importem torch CLI ustawia CUBLAS_WORKSPACE_CONFIG=:4096:8 i TRITON_DEFAULT_FP_FUSION=1,
jeśli zmiennych nie ma. Nie robi tego dla clamp3: narzędzie CLaMP 3 dziedziczy środowisko podprocesu
z własnym torch, a jego wyniki powstały bez tych zmiennych.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

from partb.config import SDPA_BACKENDS

DATA_COMMANDS = ("download", "prepare", "stats")
DATA_CLI = "partb.data.cli"
DEVICES = ("auto", "cpu", "cuda")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DEFAULT_CHECK_STEPS = 30
VERBOSE_FLAGS = ("-v", "--verbose")
# Te same wartości co CUBLAS_DEFAULT i TRITON_FP_FUSION_DEFAULT w partb.determinism. Stamtąd
# ich nie importuję, bo determinism ładuje torch.
DETERMINISM_ENV = MappingProxyType({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TRITON_DEFAULT_FP_FUSION": "1"})
NO_DETERMINISM_ENV = ("clamp3",)

logger = logging.getLogger("partb")

# Komenda analizy: moduł z main(argv) i opis do --help.
ANALYSIS_COMMANDS = MappingProxyType(
    {
        "pieces": ("partb.analysis.pieces", "B1: wybór ocenianych utworów do results/b1/pieces.json"),
        "queues": ("partb.analysis.queues", "kolejki retreningów: baseline albo top20"),
        "gate": ("partb.analysis.gate", "bramka efektu i powtórzenie bazy, kod 1 przy porażce"),
        "b3": ("partb.analysis.copies", "B3: najdłuższy wspólny ciąg interwałów z train"),
        "ngram": ("partb.analysis.ngrams", "B1: metoda ngram, n-gramy interwałów z TF-IDF"),
        "gradcos": ("partb.analysis.gradients", "B1: GradCos i GradDot na dokładnych gradientach"),
        "clamp3": ("partb.analysis.clamp3_embed", "B1: cosinus embeddingów CLaMP 3"),
        "audit": ("partb.analysis.audit", "B1: udział skopiowanych źródeł w top-20 i huby list"),
        "collapse": ("partb.analysis.collapse", "B1: diagnostyka zapaści ARIA, kappa, r1, r2:5 i p"),
        "verdict": ("partb.analysis.verdict", "krok 19: reguła na utwór, bootstrap i swoistość"),
    }
)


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
    check.set_defaults(handler=_cmd_check_config)


def build_parser() -> argparse.ArgumentParser:
    """Parser argumentów CLI ze wszystkimi komendami części B."""
    parser = argparse.ArgumentParser(
        prog="python -m partb", description="X5 część B: dane, trening, log p i analiza."
    )
    # main zdejmuje -v z argumentów przed parsowaniem. Opcja jest tu tylko dla --help.
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="logi DEBUG i pełne ślady błędów, przed komendą albo po niej",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="KOMENDA")
    for name in DATA_COMMANDS:
        commands.add_parser(name, help="przekazywane do partb.data.cli", add_help=False)
    for name, (_, help_text) in ANALYSIS_COMMANDS.items():
        commands.add_parser(name, help=help_text, add_help=False)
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


def _cmd_logp(args: argparse.Namespace) -> int:
    import numpy as np

    from partb import paths
    from partb.config import load_config
    from partb.dataset import load_vocab
    from partb.fileio import file_sha256
    from partb.logp_store import compute_logp, default_logp_path
    from partb.runs import run_dir_from_arg, verified_manifest
    from partb.train import resolve_device

    cfg = load_config(args.config)
    run_dir = run_dir_from_arg(args.run)
    run_device = verified_manifest(run_dir).get("device")
    device = resolve_device(args.device)
    batch_size = args.batch_size or cfg.eval.logp_batch_size
    out = args.out
    if out is None:
        # Domyślny plik należy do kolejki, więc musi mieć jej batch i urządzenie przebiegu.
        queue_batch_size = cfg.eval.logp_batch_size
        if batch_size != queue_batch_size or str(device) != run_device:
            raise ValueError(
                f"batch {batch_size} i urządzenie {device} różnią się od ustawień kolejki: batch "
                f"{queue_batch_size}, urządzenie przebiegu {run_device}. Domyślny plik log p należy "
                "do kolejki. Podaj --out z inną ścieżką."
            )
        out = default_logp_path(run_dir, file_sha256(args.pieces))
    vocab = load_vocab(paths.processed_dir() / "vocab.json")
    record = compute_logp(
        run_dir,
        cfg.model,
        args.pieces,
        out,
        bos_id=vocab.bos_id,
        pad_id=vocab.pad_id,
        batch_size=batch_size,
        device=device,
    )
    values = np.load(record.path, allow_pickle=False)
    print(f"log p {values.shape[0]} utworów, średnia {values.mean():.4f}, zapis: {out} i opis .json obok")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from partb.config import load_config
    from partb.generate import default_out_path, generate_for_run
    from partb.train import resolve_device

    out = args.out or default_out_path()
    record = generate_for_run(
        args.run,
        load_config(args.config),
        out,
        seed=args.seed,
        batch_size=args.batch_size,
        device=resolve_device(args.device),
        force=args.force,
    )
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


def _run(arguments: list[str]) -> int:
    """Komenda analizy idzie do main(argv) swojego modułu, reszta do parsera core."""
    if arguments and arguments[0] in ANALYSIS_COMMANDS:
        module_name, _ = ANALYSIS_COMMANDS[arguments[0]]
        return int(importlib.import_module(module_name).main(arguments[1:]))
    args = build_parser().parse_args(arguments)
    return int(args.handler(args))


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia CLI. Zwraca kod wyjścia procesu."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    verbose = any(item in VERBOSE_FLAGS for item in arguments)
    rest = [item for item in arguments if item not in VERBOSE_FLAGS]
    command = rest[0] if rest else None
    if command in DATA_COMMANDS:
        return int(importlib.import_module(DATA_CLI).main(arguments))
    if command not in NO_DETERMINISM_ENV:
        for name, value in DETERMINISM_ENV.items():
            os.environ.setdefault(name, value)
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format=LOG_FORMAT)
    try:
        return _run(rest)
    except (ValueError, OSError, RuntimeError, KeyError) as err:
        logger.debug("pełny ślad błędu", exc_info=True)
        print(f"Błąd: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
