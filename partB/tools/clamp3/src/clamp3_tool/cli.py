"""CLI narzędzia CLaMP 3.

Komendy:
- setup --archive A: rozpakowuje kod CLaMP 3 do third_party, drugie wywołanie nic nie robi.
- mtf --list L --output-dir D: zapisuje teksty MTF, do podglądu konwersji.
- embed --list L --output E.npy --weights W --text-model T: embeddingi globalne plików MIDI
  z listy L, jeden plik na linię. Wynik to float32 [N, D] w kolejności listy i E.json z opisem.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from clamp3_tool import embed as embed_mod
from clamp3_tool import source

logger = logging.getLogger("clamp3_tool")

VERSIONED = ("torch", "transformers", "numpy", "mido", "unidecode")


def read_list(path: Path) -> list[Path]:
    """Ścieżki MIDI z pliku listy. Puste linie odpadają, brak pliku MIDI to błąd."""
    paths = [Path(line.strip()) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    paths = [p for p in paths if str(p) not in ("", ".")]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"brak {len(missing)} plików MIDI, pierwszy: {missing[0]}")
    if not paths:
        raise ValueError(f"{path}: lista plików MIDI jest pusta")
    return paths


def _resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("wybrano --device cuda, ale CUDA jest niedostępna")
    return name


def _versions() -> dict[str, str]:
    return {name: metadata.version(name) for name in VERSIONED} | {"python": platform.python_version()}


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _cmd_setup(args: argparse.Namespace) -> int:
    target = source.extract_archive(args.archive, args.third_party)
    print(target)
    return 0


def _cmd_mtf(args: argparse.Namespace) -> int:
    midi2mtf = source.load_midi2mtf(source.find_source(args.third_party))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in read_list(args.list):
        text = midi2mtf.load_midi(str(path), True)
        (out_dir / f"{path.stem}.mtf").write_text(text, encoding="utf-8")
    print(out_dir)
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    paths = read_list(args.list)
    embed_mod.set_offline()
    official = source.load_official(source.find_source(args.third_party))
    device = _resolve_device(args.device)
    result = embed_mod.embed_files(official, paths, args.weights, args.text_model, device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, result.vectors, allow_pickle=False)
    info = {
        "clamp3_commit": official.commit,
        "weights": Path(args.weights).name,
        "weights_sha256": source.file_sha256(args.weights),
        "checkpoint_epoch": result.checkpoint_epoch,
        "device": device,
        "n_files": len(paths),
        "dim": int(result.vectors.shape[1]),
        "n_patches": list(result.n_patches),
        "seconds_model_load": round(result.seconds_model, 3),
        "seconds_embed": round(result.seconds_files, 3),
        "versions": _versions(),
    }
    _write_json(output.with_suffix(".json"), info)
    print(f"{output} {result.vectors.shape[0]}x{result.vectors.shape[1]} {result.seconds_files:.1f} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Parser komend setup, mtf i embed."""
    parser = argparse.ArgumentParser(prog="clamp3_tool", description="Embeddingi CLaMP 3 dla MIDI.")
    parser.add_argument("-v", "--verbose", action="store_true", help="logi DEBUG")
    parser.add_argument("--third-party", type=Path, default=source.THIRD_PARTY_DIR, help="katalog kodu")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="rozpakuj kod CLaMP 3 z archiwum")
    setup.add_argument("--archive", type=Path, required=True, help="clamp3-<commit>.tar.gz")
    setup.set_defaults(handler=_cmd_setup)
    mtf = commands.add_parser("mtf", help="zapisz teksty MTF plików z listy")
    mtf.add_argument("--list", type=Path, required=True, help="plik z jedną ścieżką MIDI na linię")
    mtf.add_argument("--output-dir", type=Path, required=True)
    mtf.set_defaults(handler=_cmd_mtf)
    emb = commands.add_parser("embed", help="policz embeddingi globalne")
    emb.add_argument("--list", type=Path, required=True, help="plik z jedną ścieżką MIDI na linię")
    emb.add_argument("--output", type=Path, required=True, help="wynik .npy, obok powstaje .json")
    emb.add_argument("--weights", type=Path, required=True, help="checkpoint CLaMP 3 .pth")
    emb.add_argument("--text-model", type=Path, required=True, help="lokalny katalog xlm-roberta-base")
    emb.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    emb.set_defaults(handler=_cmd_embed)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia. Kod wyjścia 0 przy sukcesie, 1 przy błędzie z komunikatem na stderr."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return int(args.handler(args))
    except (OSError, ValueError, RuntimeError, ImportError) as err:
        if args.verbose:
            raise
        print(f"Błąd: {err}", file=sys.stderr)
        return 1
