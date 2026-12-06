"""Budget-aware training session.

A `BudgetSession` owns one energy meter and one energy budget (joules). Every
joule spent inside the session - training, validation, probing candidate
configs - counts against the budget. Strategies (see ``strategies.py``) drive
the session through a small set of primitives:

* ``session.new_run(cfg)``            build model + optimizer for a config
* ``session.train(run, ...)``         train until epochs / energy cap / budget end
* ``session.evaluate(run)``           validation accuracy (charged to budget)
* ``session.remaining_j``             how much budget is left

The final *test* evaluation happens after the budget closes and is reported
separately, so all strategies are compared on equal terms.
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn

from .data import DataBundle, TensorLoader
from .energy import EnergyMeter
from .models import build_model, count_params, estimate_flops


@dataclass
class TrainConfig:
    """Every knob the optimizer may turn."""

    arch: str = "resnet20"
    width: float = 1.0
    batch_size: int = 128
    precision: str = "fp32"  # fp32 | fp16 | bf16
    lr: float = 0.1  # peak LR at batch 128; scaled linearly with batch size
    weight_decay: float = 5e-4
    momentum: float = 0.9
    data_fraction: float = 1.0  # fraction of training set used
    epochs: float = 30  # planned epochs (used by epoch-based schedules)
    schedule: str = "cosine_epochs"  # cosine_epochs | linear_budget | constant
    warmup_steps: int = 100
    resolution: int | None = None  # train-time input size (progressive resizing); None = native
    label_smoothing: float = 0.0
    grad_clip: float | None = 5.0  # max grad norm; guards high-LR probes against divergence
    channels_last: bool = False
    cpu_threads: int | None = None  # hardware knob on CPU
    compile: bool = False

    def scaled_lr(self) -> float:
        return self.lr * self.batch_size / 128

    def short(self) -> str:
        return (
            f"{self.arch}x{self.width:g}/bs{self.batch_size}/{self.precision}"
            f"/data{self.data_fraction:g}" + (f"/res{self.resolution}" if self.resolution else "")
        )

    def with_(self, **kw) -> TrainConfig:
        return replace(self, **kw)


@dataclass
class CurvePoint:
    energy_j: float
    time_s: float
    samples_seen: int
    epoch: float
    val_acc: float
    train_loss: float
    config: str
    phase: str = "train"


@dataclass
class Run:
    """A model being trained, with its optimizer and progress counters."""

    cfg: TrainConfig
    model: nn.Module
    opt: torch.optim.Optimizer
    scaler: object
    loader: TensorLoader
    step: int = 0
    epochs_done: float = 0.0
    samples_seen: int = 0
    energy_j: float = 0.0  # energy attributed to this run
    last_val_acc: float = 0.0
    last_loss: float = float("nan")
    flops_per_sample: int = 0
    params: int = 0
    diverged: bool = False
    j_per_step: float | None = None  # EMA of measured energy per optimizer step


class BudgetExhausted(Exception):
    pass


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BudgetSession:
    def __init__(
        self,
        data: DataBundle,
        budget_j: float,
        device: str = "auto",
        seed: int = 0,
        meter: EnergyMeter | None = None,
        check_every: int = 1,
        safety_steps: float = 2.0,
        log_fn=None,
    ) -> None:
        self.device = resolve_device(device)
        self.data = data.to(self.device)
        self.budget_j = float(budget_j)
        self.seed = seed
        self.meter = meter or EnergyMeter(device=self.device)
        self.check_every = check_every
        # stop early enough that the next `check_every + safety_steps` steps (incl. GPU work
        # already queued asynchronously) still fit in the budget
        self.safety_steps = safety_steps
        self._eval_j: float | None = None
        self._default_threads = torch.get_num_threads()
        self.curve: list[CurvePoint] = []
        self.events: list[dict] = []
        self.log = log_fn or (lambda *a, **k: None)
        self._started = False
        self._closed = False
        self.spent_at_close: float | None = None

    # --------------------------------------------------------------- budget
    def __enter__(self):
        torch.manual_seed(self.seed)
        self.meter.start()
        self._started = True
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if not self._closed:
            self.close()
        return exc[0] is BudgetExhausted  # swallow budget-exhausted

    def close(self):
        self._sync()
        self.report = self.meter.stop()
        self.spent_at_close = self.report.total_j
        self._closed = True
        return self.report

    @property
    def spent_j(self) -> float:
        return self.meter.joules()

    @property
    def remaining_j(self) -> float:
        return max(0.0, self.budget_j - self.spent_j)

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self._t0

    def _sync(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def event(self, kind: str, **info):
        e = {"kind": kind, "energy_j": self.spent_j, "time_s": self.elapsed_s, **info}
        self.events.append(e)
        self.log(f"[{kind}] " + ", ".join(f"{k}={v}" for k, v in info.items()))

    # ----------------------------------------------------------------- runs
    def new_run(self, cfg: TrainConfig, model: nn.Module | None = None) -> Run:
        if cfg.cpu_threads and self.device == "cpu":
            torch.set_num_threads(cfg.cpu_threads)
        model = model or build_model(cfg.arch, self.data.num_classes, self.data.in_channels, cfg.width)
        model = model.to(self.device)
        if cfg.channels_last:
            model = model.to(memory_format=torch.channels_last)
        flops = estimate_flops(model, (1, self.data.in_channels, *self.data.x_train.shape[2:]))
        params = count_params(model)
        if cfg.compile:
            model = torch.compile(model)
        decay, no_decay = [], []
        for p in model.parameters():
            (no_decay if p.ndim <= 1 else decay).append(p)
        opt = torch.optim.SGD(
            [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0}],
            lr=cfg.scaled_lr(),
            momentum=cfg.momentum,
            nesterov=True,
        )
        scaler = _make_scaler(cfg.precision, self.device)
        loader = self._loader(cfg)
        return Run(cfg, model, opt, scaler, loader, flops_per_sample=flops, params=params)

    def _loader(self, cfg: TrainConfig) -> TensorLoader:
        return TensorLoader(
            self.data, cfg.batch_size, "train", cfg.data_fraction, True, True, self.seed,
            channels_last=cfg.channels_last, resolution=cfg.resolution,
        )

    def reconfigure(self, run: Run, **changes) -> Run:
        """Change batch size / precision / data fraction mid-training, keeping weights."""
        new = run.cfg.with_(**changes)
        if (new.batch_size, new.data_fraction, new.resolution) != (
            run.cfg.batch_size, run.cfg.data_fraction, run.cfg.resolution
        ):
            run.loader = self._loader(new)
        if new.precision != run.cfg.precision:
            run.scaler = _make_scaler(new.precision, self.device)
        if new.cpu_threads and self.device == "cpu":
            torch.set_num_threads(new.cpu_threads)
        run.cfg = new
        self.event("reconfigure", config=new.short())
        return run

    # ------------------------------------------------------------- training
    def _lr_at(self, run: Run, progress_budget: float, base_lr: float) -> float:
        cfg = run.cfg
        if cfg.schedule == "constant":
            f = 1.0
        elif cfg.schedule == "linear_budget":
            # Li, Yumer & Ramanan (ICLR 2020) "Budgeted Training": linearly decay the
            # LR to zero exactly when the budget runs out. Here the budget is energy.
            f = max(0.0, 1.0 - progress_budget)
        elif cfg.schedule == "cosine_epochs":
            frac = min(run.epochs_done / max(cfg.epochs, 1e-9), 1.0)
            f = 0.5 * (1 + math.cos(math.pi * frac))
        else:
            raise ValueError(f"unknown schedule {cfg.schedule!r}")
        warm = min(1.0, (run.step + 1) / max(cfg.warmup_steps, 1))
        return base_lr * f * warm

    def train(
        self,
        run: Run,
        epochs: float | None = None,
        energy_cap_j: float | None = None,
        schedule_span_j: float | None = None,
        schedule_offset_j: float = 0.0,
        eval_every_epochs: float = 1.0,
        phase: str = "train",
        evaluate_at_end: bool = True,
        eval_max_samples: int | None = None,
    ) -> Run:
        """Train ``run`` until ``epochs`` more epochs, ``energy_cap_j`` more joules,
        or the session budget - whichever first. Raises BudgetExhausted at budget end.

        ``schedule_span_j`` / ``schedule_offset_j`` define the energy window the
        ``linear_budget`` LR schedule decays over (defaults to the whole budget).
        ``eval_max_samples`` limits the validation passes during this call to the first
        n validation images (cheaper probes); None uses the full validation set.
        """
        cfg = run.cfg
        if run.diverged:
            return run
        if self.device == "cpu":  # thread count is process-global: re-apply per run
            torch.set_num_threads(cfg.cpu_threads or self._default_threads)
        run.model.train()
        start_e = self.spent_j
        start_epochs = run.epochs_done
        span = schedule_span_j or self.budget_j
        steps_per_epoch = len(run.loader)
        next_eval = run.epochs_done + eval_every_epochs
        amp_ctx = _autocast(cfg.precision, self.device)
        crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        # running loss kept on-device (no per-step GPU sync); every step counts, so short
        # probes still report a real loss instead of NaN
        loss_sum = torch.zeros((), device=self.device)
        n_acc = 0
        stop_reason = None
        while stop_reason is None:
            last_check_e, last_check_step = self.spent_j, run.step
            for xb, yb in run.loader:
                # Budget checks only read a float under a lock (no GPU sync), so they are
                # cheap enough to do every step. The stop is *predictive*: it leaves room for
                # the steps until the next check plus the GPU work already in flight.
                if run.step % self.check_every == 0:
                    spent = self.spent_j
                    if run.step > last_check_step:
                        jps = (spent - last_check_e) / (run.step - last_check_step)
                        run.j_per_step = jps if run.j_per_step is None else 0.8 * run.j_per_step + 0.2 * jps
                    last_check_e, last_check_step = spent, run.step
                    margin = (run.j_per_step or 0.0) * (self.check_every + self.safety_steps)
                    if spent + margin >= self.budget_j:
                        stop_reason = "budget"
                    elif energy_cap_j is not None and spent + margin - start_e >= energy_cap_j:
                        stop_reason = "energy_cap"
                    if stop_reason:
                        break
                    prog = (spent - schedule_offset_j) / max(span, 1e-9)
                    lr = self._lr_at(run, min(max(prog, 0.0), 1.0), cfg.scaled_lr())
                    for g in run.opt.param_groups:
                        g["lr"] = lr
                with amp_ctx:
                    out = run.model(xb)
                    loss = crit(out, yb)
                run.opt.zero_grad(set_to_none=True)
                if run.scaler is not None:
                    run.scaler.scale(loss).backward()
                    if cfg.grad_clip:
                        run.scaler.unscale_(run.opt)
                        nn.utils.clip_grad_norm_(run.model.parameters(), cfg.grad_clip)
                    run.scaler.step(run.opt)
                    run.scaler.update()
                else:
                    loss.backward()
                    if cfg.grad_clip:
                        nn.utils.clip_grad_norm_(run.model.parameters(), cfg.grad_clip)
                    run.opt.step()
                run.step += 1
                run.samples_seen += len(yb)
                run.epochs_done += 1.0 / steps_per_epoch
                loss_sum += loss.detach().float()
                n_acc += 1
                if run.step % 20 == 0 and not math.isfinite(loss_sum.item()):
                    stop_reason = "diverged"
                    break
                if epochs is not None and run.epochs_done - start_epochs >= epochs - 1e-9:
                    stop_reason = "epochs"
                    break
                if run.epochs_done >= next_eval - 1e-9:
                    break  # evaluate at epoch boundary
            if n_acc:
                run.last_loss = loss_sum.item() / n_acc
                loss_sum.zero_()
                n_acc = 0
                if not math.isfinite(run.last_loss) and stop_reason != "budget":
                    stop_reason = "diverged"
            if stop_reason == "diverged" and not run.diverged:
                run.diverged = True
                self.event("diverged", config=cfg.short(), step=run.step)
            if stop_reason == "diverged":
                run.last_val_acc = 0.0
            elif stop_reason != "budget":
                # only evaluate if the (measured) cost of an eval pass still fits the budget
                if self.spent_j + (self._eval_j or 0.0) >= self.budget_j:
                    stop_reason = "budget"
                elif stop_reason is not None and not evaluate_at_end:
                    pass  # e.g. a micro-benchmark slice: no validation pass needed
                else:
                    # epoch boundary, end of an energy/epoch slice: refresh val accuracy
                    self.evaluate(run, phase=phase, max_samples=eval_max_samples)
                    next_eval = run.epochs_done + eval_every_epochs
        run.energy_j += self.spent_j - start_e
        if stop_reason == "budget":
            raise BudgetExhausted()
        return run

    @torch.no_grad()
    def accuracy(
        self, model: nn.Module, split: str = "val", precision: str = "fp32", batch_size=1000,
        resolution: int | None = None, max_samples: int | None = None,
    ) -> float:
        """Accuracy on ``split``; ``max_samples`` uses only its first n images."""
        model.eval()
        x = getattr(self.data, f"x_{split}")
        y = getattr(self.data, f"y_{split}")
        if max_samples is not None:
            x, y = x[:max_samples], y[:max_samples]
        mean = torch.tensor(self.data.mean, device=self.device).view(1, -1, 1, 1)
        std = torch.tensor(self.data.std, device=self.device).view(1, -1, 1, 1)
        correct = 0
        with _autocast(precision, self.device):
            for i in range(0, len(x), batch_size):
                xb = (x[i : i + batch_size].float() / 255.0 - mean) / std
                if resolution and resolution != xb.shape[-1]:
                    xb = F.interpolate(xb, size=resolution, mode="bilinear", align_corners=False,
                                       antialias=xb.device.type != "mps")
                correct += (model(xb).argmax(1) == y[i : i + batch_size]).sum().item()
        model.train()
        return correct / len(x)

    def evaluate(self, run: Run, phase: str = "train", max_samples: int | None = None) -> float:
        """Validation accuracy (energy is charged to the budget). Logs a curve point.

        ``max_samples`` evaluates on the first n validation images only (cheaper probes).
        """
        # evaluate at the current training resolution (progressive resizing phases)
        e0 = self.spent_j
        acc = self.accuracy(run.model, "val", run.cfg.precision, resolution=run.cfg.resolution,
                            max_samples=max_samples)
        self._sync()
        # _eval_j predicts the cost of the next (full) eval pass for the budget check, so
        # scale a subset pass up to the full validation set
        n_val = len(self.data.y_val)
        n_used = min(max_samples, n_val) if max_samples is not None else n_val
        self._eval_j = (self.spent_j - e0) * n_val / max(n_used, 1)
        run.last_val_acc = acc
        self.curve.append(
            CurvePoint(self.spent_j, self.elapsed_s, run.samples_seen, round(run.epochs_done, 3), acc,
                       run.last_loss, run.cfg.short(), phase)
        )
        self.log(
            f"  {phase:>7} ep {run.epochs_done:5.2f} | {self.spent_j:9.0f}/{self.budget_j:.0f} J "
            f"| val {acc:.4f} | loss {run.last_loss:.3f} | {run.cfg.short()}"
        )
        return acc


# ---------------------------------------------------------------- helpers
def _amp_dtype(precision: str):
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)


def _autocast(precision: str, device: str):
    dt = _amp_dtype(precision)
    if dt is None:
        return nullcontext()
    dev_type = "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else "cpu")
    if dev_type == "cpu" and dt == torch.float16:
        dt = torch.bfloat16  # fp16 autocast on CPU is poorly supported
    return torch.autocast(device_type=dev_type, dtype=dt)


def _make_scaler(precision: str, device: str):
    if precision == "fp16" and device.startswith("cuda"):
        return torch.amp.GradScaler("cuda")
    return None


def config_to_dict(cfg: TrainConfig) -> dict:
    return asdict(cfg)
