"""Trening GPT z maskowaniem usuniętych utworów.

Usunięte utwory zostają w batchach z wagą 0 w loss. Mianownik loss to zawsze B*T, więc wkład
pozostałych okien jest taki sam jak w base run. Okna usuniętych utworów dostają same
tokeny pad, więc ich treść nie trafia do modelu. Kolejność batchy, liczba kroków i lr schedule
nie zależą od zbioru usuniętych. bf16 działa tylko na CUDA, CPU liczy w fp32.

Gradient clipping skaluje cały gradient, gdy gradient norm przekracza grad_clip. Gradient norm
zależy też od okien usuniętych utworów, więc w krokach z gradient clippingiem wkład pozostałych okien
różni się od base run. Dlatego gradient norm przed gradient clippingiem idzie do TensorBoard w każdym kroku,
a liczba kroków z gradient clippingiem do wyniku i manifestu. grad_clip = 0 wyłącza gradient clipping.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional
from torch.utils.tensorboard import SummaryWriter

from partb import determinism
from partb.config import Config, TrainConfig, with_overrides
from partb.dataset import ProcessedData, batch_order, blank_removed_windows, window_weights
from partb.fileio import file_sha256, write_atomic_with
from partb.model import GPT, state_sha256

logger = logging.getLogger(__name__)

ADAM_EPS = 1e-8


@dataclass(frozen=True)
class StepLog:
    step: int
    loss: float
    lr: float


@dataclass(frozen=True)
class TrainResult:
    """Wynik treningu. batches_sha256 to hash indeksów okien w kolejności użycia."""

    run_dir: Path
    model_path: Path
    model_sha256: str
    params_sha256: str
    batches_sha256: str
    steps: int
    final_train_loss: float
    epoch_train_losses: tuple[float, ...]
    val_loss: float
    epoch_val_losses: tuple[float, ...]
    logged: tuple[StepLog, ...]
    duration_s: float
    device: str
    grad_clip: float
    clipped_per_epoch: tuple[int, ...]
    max_grad_norm_per_epoch: tuple[float, ...]


@dataclass(frozen=True)
class StepPlan:
    steps_per_epoch: int
    total_steps: int
    epochs: int


def plan_steps(n_windows: int, batch_size: int, epochs: int, max_steps: int | None = None) -> StepPlan:
    """Liczba kroków. drop_last: niepełny batch na końcu epoki jest pomijany."""
    steps_per_epoch = n_windows // batch_size
    if steps_per_epoch == 0:
        raise ValueError(f"{n_windows} okien to mniej niż jeden batch, batch_size={batch_size}")
    total = steps_per_epoch * epochs
    if max_steps is not None:
        if max_steps <= 0:
            raise ValueError(f"max_steps musi być dodatnie, jest {max_steps}")
        total = min(total, max_steps)
    return StepPlan(steps_per_epoch, total, math.ceil(total / steps_per_epoch))


def lr_at(step: int, total_steps: int, tcfg: TrainConfig) -> float:
    """lr dla kroku liczonego od 0: liniowy warmup, potem kosinus do min_lr w ostatnim kroku."""
    if step < tcfg.warmup_steps:
        return tcfg.lr * (step + 1) / tcfg.warmup_steps
    span = max(1, total_steps - 1 - tcfg.warmup_steps)
    progress = min(1.0, (step - tcfg.warmup_steps) / span)
    return tcfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (tcfg.lr - tcfg.min_lr)


def weighted_window_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Suma po oknach: waga okna razy suma CE jego tokenów, podzielona przez B*T."""
    batch, length, vocab = logits.shape
    flat = functional.cross_entropy(
        logits.reshape(batch * length, vocab), targets.reshape(batch * length), reduction="none"
    )
    per_window = flat.view(batch, length).sum(dim=1)
    return (per_window * weights).sum() / (batch * length)


def resolve_device(name: str) -> torch.device:
    """auto wybiera CUDA, gdy jest dostępna, inaczej CPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA jest niedostępna, a wybrano urządzenie cuda")
        return torch.device("cuda")
    raise ValueError(f"nieznane urządzenie {name!r}. Dozwolone: auto, cpu, cuda")


def effective_train_config(tcfg: TrainConfig, device: torch.device) -> TrainConfig:
    """Na CPU flash SDPA i torch.compile są wyłączone, zostaje math bez kompilacji. Na CUDA bez zmian."""
    if device.type == "cuda" or (tcfg.sdpa_backend == "math" and not tcfg.compile):
        return tcfg
    logger.info(
        "urządzenie %s: sdpa_backend %s zastąpiony przez math, compile %s przez False",
        device,
        tcfg.sdpa_backend,
        tcfg.compile,
    )
    return replace(tcfg, sdpa_backend="math", compile=False)


def autocast_context(device: torch.device, precision: str) -> AbstractContextManager[object]:
    """Autocast bf16 tylko na CUDA. Na CPU obliczenia zostają w fp32."""
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_optimizer(model: nn.Module, tcfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW. Weight decay tylko dla macierzy, bez biasów i LayerNorm."""
    params = list(model.parameters())
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": tcfg.weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=tcfg.lr, betas=tcfg.betas, eps=ADAM_EPS)


@dataclass(frozen=True)
class _Loop:
    model: GPT
    forward: Callable[[torch.Tensor], torch.Tensor]
    optimizer: torch.optim.Optimizer
    windows: torch.Tensor
    weights: torch.Tensor
    device: torch.device
    tcfg: TrainConfig
    plan: StepPlan
    writer: SummaryWriter


@dataclass(frozen=True)
class _EpochOutcome:
    next_step: int
    indices: torch.Tensor
    last_loss: float
    mean_loss: float
    logged: tuple[StepLog, ...]
    clipped: int
    max_grad_norm: float


@dataclass(frozen=True)
class _History:
    steps: int
    batches_sha256: str
    epoch_train_losses: tuple[float, ...]
    epoch_val_losses: tuple[float, ...]
    final_train_loss: float
    logged: tuple[StepLog, ...]
    clipped_per_epoch: tuple[int, ...]
    max_grad_norm_per_epoch: tuple[float, ...]


def _train_step(loop: _Loop, idx: torch.Tensor, lr: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Jeden optimizer step. Zwraca loss i gradient norm przed gradient clippingiem."""
    for group in loop.optimizer.param_groups:
        group["lr"] = lr
    batch = loop.windows.index_select(0, idx)
    inputs, targets = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
    with autocast_context(loop.device, loop.tcfg.precision), determinism.sdpa_context(loop.tcfg.sdpa_backend):
        logits = loop.forward(inputs)
    loss = weighted_window_loss(logits.float(), targets, loop.weights.index_select(0, idx))
    loop.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    max_norm = loop.tcfg.grad_clip if loop.tcfg.grad_clip > 0 else math.inf
    norm = torch.nn.utils.clip_grad_norm_(loop.model.parameters(), max_norm)
    loop.optimizer.step()
    return loss.detach(), norm.detach()


def _finite(value: float, step: int) -> float:
    if not math.isfinite(value):
        raise FloatingPointError(f"strata treningu nie jest skończona, krok {step}: {value}")
    return value


def _log_step(loop: _Loop, step: int, loss: torch.Tensor, lr: float) -> StepLog:
    value = _finite(loss.item(), step)
    loop.writer.add_scalar("train/loss", value, step)
    loop.writer.add_scalar("train/lr", lr, step)
    logger.info("krok %d/%d strata %.4f lr %.3e", step, loop.plan.total_steps, value, lr)
    return StepLog(step, value, lr)


def _run_epoch(loop: _Loop, epoch: int, first_step: int) -> _EpochOutcome:
    """Jedna epoka. Kroki liczone od 1, lr_at dostaje numer kroku od 0."""
    size = loop.tcfg.batch_size
    n_steps = min(loop.plan.steps_per_epoch, loop.plan.total_steps - first_step)
    used = batch_order(loop.windows.shape[0], loop.tcfg.seed, epoch)[: n_steps * size]
    on_device = used.to(loop.device)
    loss_sum = torch.zeros((), device=loop.device)
    logged: list[StepLog] = []
    norms: list[torch.Tensor] = []
    loss = torch.zeros((), device=loop.device)
    for offset in range(n_steps):
        step = first_step + offset + 1
        lr = lr_at(step - 1, loop.plan.total_steps, loop.tcfg)
        loss, norm = _train_step(loop, on_device[offset * size : (offset + 1) * size], lr)
        loss_sum = loss_sum + loss
        norms.append(norm)
        if step % loop.tcfg.log_every == 0 or step == loop.plan.total_steps:
            logged.append(_log_step(loop, step, loss, lr))
    last_step = first_step + n_steps
    mean = _finite((loss_sum / n_steps).item(), last_step)
    clipped, max_norm = _log_grad_norms(loop, first_step, torch.stack(norms).float().cpu())
    return _EpochOutcome(
        last_step, used, _finite(loss.item(), last_step), mean, tuple(logged), clipped, max_norm
    )


def _log_grad_norms(loop: _Loop, first_step: int, norms: torch.Tensor) -> tuple[int, float]:
    """Gradient norm każdego kroku epoki do TensorBoard.

    Zwraca liczbę kroków z gradient clippingiem i największy gradient norm.
    """
    for offset, value in enumerate(norms.tolist()):
        loop.writer.add_scalar("train/grad_norm", value, first_step + offset + 1)
    threshold = loop.tcfg.grad_clip
    clipped = int((norms > threshold).sum()) if threshold > 0 else 0
    return clipped, float(norms.max())


@torch.no_grad()
def _val_loss(loop: _Loop, val_windows: torch.Tensor) -> float:
    """Średnia CE po wszystkich tokenach walidacji, w tej samej precyzji co trening."""
    loop.model.eval()
    total = torch.zeros((), dtype=torch.float64, device=loop.device)
    size = loop.tcfg.batch_size
    for start in range(0, val_windows.shape[0], size):
        batch = val_windows[start : start + size]
        with (
            autocast_context(loop.device, loop.tcfg.precision),
            determinism.sdpa_context(loop.tcfg.sdpa_backend),
        ):
            logits = loop.model(batch[:, :-1])
        flat = logits.float().reshape(-1, logits.shape[-1])
        total = total + functional.cross_entropy(flat, batch[:, 1:].reshape(-1), reduction="sum").double()
    loop.model.train()
    return total.item() / (val_windows.shape[0] * (val_windows.shape[1] - 1))


def _run_epochs(loop: _Loop, val_windows: torch.Tensor) -> _History:
    digest = hashlib.sha256()
    step, last = 0, float("nan")
    train_losses: list[float] = []
    val_losses: list[float] = []
    logged: list[StepLog] = []
    clipped: list[int] = []
    max_norms: list[float] = []
    for epoch in range(loop.plan.epochs):
        outcome = _run_epoch(loop, epoch, step)
        digest.update(outcome.indices.numpy().astype("<i8").tobytes())
        val = _finite(_val_loss(loop, val_windows), outcome.next_step)
        loop.writer.add_scalar("train/epoch_loss", outcome.mean_loss, epoch + 1)
        loop.writer.add_scalar("val/loss", val, epoch + 1)
        loop.writer.add_scalar("train/clipped_steps", outcome.clipped, epoch + 1)
        logger.info(
            "epoka %d/%d: trening %.4f, walidacja %.4f, przycięte kroki %d",
            epoch + 1,
            loop.plan.epochs,
            outcome.mean_loss,
            val,
            outcome.clipped,
        )
        step, last = outcome.next_step, outcome.last_loss
        train_losses.append(outcome.mean_loss)
        val_losses.append(val)
        logged.extend(outcome.logged)
        clipped.append(outcome.clipped)
        max_norms.append(outcome.max_grad_norm)
    return _History(
        step,
        digest.hexdigest(),
        tuple(train_losses),
        tuple(val_losses),
        last,
        tuple(logged),
        tuple(clipped),
        tuple(max_norms),
    )


def _save_model(model: GPT, path: Path) -> str:
    """Zapisuje state_dict z CPU atomowo: model.pt jest kompletny albo go nie ma. Zwraca hash parametrów."""
    cpu_model = model.to("cpu")
    state = cpu_model.state_dict()
    write_atomic_with(path, lambda handle: torch.save(state, handle))
    return state_sha256(state)


def train(
    cfg: Config,
    data: ProcessedData,
    removed: frozenset[int],
    run_dir: Path,
    *,
    device: str = "auto",
    max_steps: int | None = None,
) -> TrainResult:
    """Trenuje GPT od zera i zapisuje run_dir/model.pt oraz logi TensorBoard w run_dir/tb."""
    started = time.monotonic()
    dev = resolve_device(device)
    tcfg = effective_train_config(cfg.train, dev)
    determinism.require_cublas_workspace(dev.type, tcfg.deterministic)
    determinism.require_triton_fp_fusion(dev.type, tcfg.deterministic)
    weights = window_weights(data.train.unit_ids, frozenset(removed))
    plan = plan_steps(data.train.n_windows, tcfg.batch_size, tcfg.epochs, max_steps)
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("trening: %d kroków, %d usuniętych utworów, %s", plan.total_steps, len(removed), dev)
    determinism.configure(tcfg.seed, tcfg.deterministic)
    model = GPT(cfg.model, data.vocab.vocab_size).to(dev)
    forward = torch.compile(model) if tcfg.compile else model
    writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    try:
        loop = _Loop(
            model,
            forward,
            build_optimizer(model, tcfg),
            blank_removed_windows(data.train.windows, weights, data.vocab.pad_id).to(dev),
            weights.to(dev),
            dev,
            tcfg,
            plan,
            writer,
        )
        history = _run_epochs(loop, data.val.windows.to(dev))
    finally:
        writer.close()
    return _finish(model, history, out_dir, dev, started, tcfg.grad_clip)


def train_run(
    cfg: Config, data: ProcessedData, run_dir: Path, *, seed: int, removed: Iterable[int], device: str
) -> TrainResult:
    """Przebieg kolejki: seed zastępuje train.seed. Tu, nie w harness, bo harness nie wchodzi do hasha."""
    return train(with_overrides(cfg, train={"seed": seed}), data, frozenset(removed), run_dir, device=device)


def _finish(
    model: GPT, history: _History, out_dir: Path, dev: torch.device, started: float, grad_clip: float
) -> TrainResult:
    """Zapisuje run_dir/model.pt i składa niezmienny wynik treningu."""
    model_path = out_dir / "model.pt"
    params_sha256 = _save_model(model, model_path)
    return TrainResult(
        run_dir=out_dir,
        model_path=model_path,
        model_sha256=file_sha256(model_path),
        params_sha256=params_sha256,
        batches_sha256=history.batches_sha256,
        steps=history.steps,
        final_train_loss=history.final_train_loss,
        epoch_train_losses=history.epoch_train_losses,
        val_loss=history.epoch_val_losses[-1],
        epoch_val_losses=history.epoch_val_losses,
        logged=history.logged,
        duration_s=time.monotonic() - started,
        device=str(dev),
        grad_clip=grad_clip,
        clipped_per_epoch=history.clipped_per_epoch,
        max_grad_norm_per_epoch=history.max_grad_norm_per_epoch,
    )
