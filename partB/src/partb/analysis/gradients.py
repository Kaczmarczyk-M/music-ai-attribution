"""GradCos i GradDot na dokładnych gradientach, bez projekcji: liczenie, kontrola sensu i zapis wyników.

Rdzeń liczenia jest w partb.analysis.grad_core. Ten moduł wczytuje model przebiegu, wybór utworów
z results/b1/pieces.json i dane processed sprawdzone z manifestem, a potem zapisuje
results/b1/gradcos i results/b1/graddot: scores.npy, top20.json i meta.json.
Remis w top-20 rozstrzyga niższy wiersz train.npy.

Kontrola sensu kodu gradientów części B: początki kilku utworów train o długości utworu wygenerowanego
idą jako zapytania tą samą drogą co utwory wygenerowane. meta.json zapisuje, na którym miejscu
rankingu jest utwór, z którego pochodzi początek. B0 sprawdza kod dattri, a nie ten moduł, więc
zgodność ARIA nie przenosi się tu sama. Ta kontrola jest zapisana przy wyniku.

Polecenie: uv run python -m partb gradcos [--device cuda]
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from partb import determinism, paths
from partb.analysis.b1_common import hub_summary, self_rank_summary, top_record, train_unit_ids
from partb.analysis.grad_core import SDPA_BACKEND, piece_gradients, score_units
from partb.analysis.pieces import PiecesSelection, load_verified_selection
from partb.config import load_config
from partb.dataset import load_processed, load_vocab
from partb.evaluate import load_pieces
from partb.fileio import file_sha256, save_npy_atomic, write_json_atomic
from partb.manifest import device_name
from partb.model import count_parameters, load_gpt
from partb.run_inputs import check_pieces
from partb.runs import run_dir_from_arg, verified_manifest

logger = logging.getLogger(__name__)

METHODS = ("gradcos", "graddot")
DEFAULT_TOP_K = 20
DEFAULT_SANITY_CROPS = 30
DEFAULT_OUT_DIR = paths.PARTB_ROOT / "results" / "b1"


@dataclass(frozen=True)
class RunOptions:
    """Opcje jednego liczenia GradCos i GradDot."""

    run: str
    generated: Path
    pieces_json: Path
    out_dir: Path
    config: Path | None
    device: torch.device
    n_pieces: int | None
    top_k: int
    sanity_crops: int = DEFAULT_SANITY_CROPS


def crop_rows(n_units: int, count: int) -> tuple[int, ...]:
    """Wiersze train do kontroli sensu, równo rozłożone od 0 do n_units-1, jak w metodzie clamp3."""
    count = min(count, n_units)
    if count <= 0:
        return ()
    return tuple(int(row) for row in np.linspace(0, n_units - 1, count).astype(np.int64))


def load_selection(pieces_json: Path, generated: Path, *, n_pieces: int) -> PiecesSelection:
    """Wybór z pieces.json sprawdzony wobec generated. Liczba utworów musi być równa n_pieces."""
    selection = load_verified_selection(pieces_json, generated)
    if len(selection.indices) != n_pieces:
        raise ValueError(f"{pieces_json}: indices ma {len(selection.indices)} utworów, oczekiwano {n_pieces}")
    return selection


def _summary(scores: np.ndarray, k: int) -> dict[str, float]:
    """Średnie po utworach z wyniku top-1, k-tego wyniku i mediany wyników."""
    ordered = np.sort(scores, axis=1)
    return {
        "mean_top1": float(np.mean(ordered[:, -1])),
        "mean_top_k_last": float(np.mean(ordered[:, -k])),
        "mean_median": float(np.mean(np.median(scores, axis=1))),
    }


def write_method(
    out_dir: Path,
    method: str,
    scores: np.ndarray,
    selection: PiecesSelection,
    unit_ids: Sequence[str],
    meta: dict[str, Any],
) -> None:
    """Zapisuje scores.npy float32, top20.json i meta.json metody w out_dir/method."""
    target = Path(out_dir) / method
    target.mkdir(parents=True, exist_ok=True)
    values = scores.astype(np.float32)
    k = int(meta["top_k"])
    save_npy_atomic(target / "scores.npy", values)
    record = top_record(method, values, selection.indices, unit_ids, selection.file_sha256, k=k)
    write_json_atomic(target / "top20.json", record)
    summary = {**_summary(values, k), "hubs": hub_summary(record)}
    write_json_atomic(target / "meta.json", {"method": method, **meta, "summary": summary})
    logger.info("%s: zapisane w %s", method, target)


def _prepare_device(device: torch.device) -> None:
    """Deterministyczne kernele, bez TF32. Na CUDA wymagany CUBLAS_WORKSPACE_CONFIG=:4096:8."""
    if device.type == "cuda":
        determinism.ensure_cublas_workspace_env()
    determinism.configure(seed=0, deterministic=True)
    determinism.require_cublas_workspace(device.type, True)
    determinism.require_triton_fp_fusion(device.type, True)


def _crops(windows: torch.Tensor, rows: Sequence[int], length: int) -> torch.Tensor:
    """Pierwsze length tokenów utworów train z wierszy rows, bez BOS, z ich pierwszego okna."""
    if length > windows.shape[2] - 1:
        raise ValueError(f"utwory mają {length} tokenów, okno treningowe {windows.shape[2] - 1}")
    return windows[list(rows), 0, 1 : length + 1]


def _load_inputs(options: RunOptions) -> dict[str, Any]:
    """Model, okna utworów treningowych, ich unit_id, wybór, tokeny utworów i początki do kontroli."""
    cfg = load_config(options.config)
    run_dir = run_dir_from_arg(options.run)
    manifest = verified_manifest(run_dir)
    model = load_gpt(run_dir / "model.pt", cfg.model, options.device)
    vocab = load_vocab(paths.processed_dir() / "vocab.json")
    if vocab.vocab_size != model.vocab_size or next(model.parameters()).dtype != torch.float32:
        raise ValueError(
            f"model ma vocab {model.vocab_size} albo nie jest fp32, vocab.json {vocab.vocab_size}"
        )
    check_pieces(options.generated, cfg)
    data = load_processed(cfg.model.block_size)
    unit_ids = train_unit_ids(paths.processed_dir())
    if tuple(int(u) for u in unit_ids) != data.train.row_unit_ids:
        raise ValueError("unit_id z units.csv różnią się od unit_id wczytanych przez partb.dataset")
    n_units = len(unit_ids)
    windows = data.train.windows.view(n_units, data.train.n_windows // n_units, -1)
    n_pieces = cfg.experiment.n_eval_pieces if options.n_pieces is None else options.n_pieces
    selection = load_selection(options.pieces_json, options.generated, n_pieces=n_pieces)
    pieces = load_pieces(options.generated)[list(selection.indices)]
    rows = crop_rows(n_units, options.sanity_crops)
    return {
        "model": model,
        "windows": windows,
        "unit_ids": unit_ids,
        "selection": selection,
        "pieces": pieces,
        "crop_rows": rows,
        "crops": _crops(windows, rows, int(pieces.shape[1])),
        "bos_id": vocab.bos_id,
        "manifest": manifest,
        "data_manifest_sha256": data.manifest_sha256,
    }


def _meta(options: RunOptions, inputs: dict[str, Any], times: dict[str, float]) -> dict[str, Any]:
    selection: PiecesSelection = inputs["selection"]
    return {
        "run_id": inputs["manifest"].get("run_id"),
        "model_sha256": inputs["manifest"]["model_sha256"],
        "pieces_json": str(options.pieces_json),
        "pieces_sha256": selection.file_sha256,
        "indices": list(selection.indices),
        "generated": str(options.generated),
        "generated_sha256": file_sha256(options.generated),
        "data_manifest_sha256": inputs["data_manifest_sha256"],
        "n_params": count_parameters(inputs["model"]),
        "n_units": len(inputs["unit_ids"]),
        "windows_per_unit": int(inputs["windows"].shape[1]),
        "top_k": options.top_k,
        "sdpa_backend": SDPA_BACKEND,
        "device": str(options.device),
        "device_name": device_name(str(options.device)),
        "torch_version": torch.__version__,
        "determinism": determinism.settings(),
        **{f"seconds_{name}": round(value, 3) for name, value in times.items()},
    }


def _now(device: torch.device) -> float:
    """Czas po zakończeniu pracy urządzenia. CUDA działa asynchronicznie, więc najpierw synchronizacja."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _sanity(crop_scores: Any, rows: Sequence[int]) -> dict[str, Any]:
    """Kontrola sensu: miejsce własnego utworu dla początków utworów train, osobno GradCos i GradDot."""
    if not rows:
        return {}
    return {
        "query": "pierwsze tokeny utworu train o długości utworu wygenerowanego, -log p od BOS",
        "gradcos": self_rank_summary(crop_scores.cosine, rows),
        "graddot": self_rank_summary(crop_scores.dot, rows),
    }


def run_gradients(options: RunOptions) -> dict[str, Any]:
    """Liczy GradCos i GradDot, zapisuje oba wyniki w out_dir i zwraca opis z meta.json."""
    start = time.perf_counter()
    _prepare_device(options.device)
    inputs = _load_inputs(options)
    loaded = time.perf_counter()
    model, bos_id = inputs["model"], inputs["bos_id"]
    piece_grads = piece_gradients(model, inputs["pieces"], bos_id=bos_id)
    crop_grads = piece_gradients(model, inputs["crops"], bos_id=bos_id)
    pieces_done = _now(options.device)
    logger.info(
        "gradienty %d utworów i %d początków: %.1f s", len(piece_grads), len(crop_grads), pieces_done - loaded
    )
    queries = (piece_grads, crop_grads) if len(crop_grads) else (piece_grads,)
    scores, *crop_scores = score_units(model, queries, inputs["windows"])
    done = _now(options.device)
    times = {"load": loaded - start, "pieces": pieces_done - loaded, "units": done - pieces_done}
    meta = {
        **_meta(options, inputs, {**times, "total": done - start}),
        "piece_grad_norms": scores.piece_norms.tolist(),
        "sanity": _sanity(crop_scores[0], inputs["crop_rows"]) if crop_scores else {},
    }
    for method, values in zip(METHODS, (scores.cosine, scores.dot), strict=True):
        write_method(options.out_dir, method, values, inputs["selection"], inputs["unit_ids"], meta)
    return meta


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="partb gradcos", description="GradCos i GradDot na gradientach")
    parser.add_argument("--run", default="base", help="przebieg z runs/ albo ścieżka katalogu")
    parser.add_argument("--generated", type=Path, default=None, help="domyślnie data/interim/generated.npy")
    parser.add_argument("--pieces-json", type=Path, default=DEFAULT_OUT_DIR / "pieces.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--config", type=Path, default=None, help="domyślnie configs/experiment.toml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--n-pieces", type=int, default=None, help="domyślnie experiment.n_eval_pieces")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--sanity-crops", type=int, default=DEFAULT_SANITY_CROPS, help="początki utworów train do kontroli"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI: python -m partb.analysis.gradients [opcje]. Zwraca 0 po zapisaniu wyników."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    options = RunOptions(
        run=args.run,
        generated=args.generated or paths.interim_dir() / "generated.npy",
        pieces_json=args.pieces_json,
        out_dir=args.out_dir,
        config=args.config,
        device=torch.device("cpu" if name == "auto" else name),
        n_pieces=args.n_pieces,
        top_k=args.top_k,
        sanity_crops=args.sanity_crops,
    )
    meta = run_gradients(options)
    sanity = meta["sanity"].get("gradcos")
    if sanity:
        print(
            f"kontrola: własny utwór pierwszy w {sanity['self_top1']} z {len(sanity['crop_rows'])} początków"
        )
    print(f"gradcos i graddot gotowe w {meta['seconds_total']:.1f} s, wyniki w {options.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
