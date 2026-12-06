"""Training strategies compared under a fixed energy budget.

Baselines
---------
* ``static``      - the usual recipe: fixed config, cosine LR over a planned
                    number of epochs. It ignores the budget, so it is either
                    cut off mid-schedule or finishes early.
* ``budget_lr``   - same fixed config, but the LR decays linearly to zero
                    exactly as the *energy* budget runs out (budgeted training).

Adaptive
--------
* ``progressive`` - progressive resizing + batch growth: cheap low-resolution
                    small-batch phases early, full resolution late.
* ``green_stop``  - predicts the accuracy the run would reach at the full
                    budget from its own learning curve; once the predicted
                    remaining gain is below a tolerance it anneals the LR quickly
                    and stops, returning unused energy.
* ``carbon_opt``  - the optimizer: equal-energy successive halving over a
                    candidate grid (architecture, width, batch size, precision,
                    resolution, data fraction, CPU threads), then spends what is
                    left of the budget on the winner, warm-started.

Every strategy implements ``run(session)`` and keeps ``self.current`` pointing
at the model it would submit if the budget ran out right now.
"""

from __future__ import annotations

import math
from dataclasses import fields

import numpy as np

from .trainer import BudgetExhausted, BudgetSession, Run, TrainConfig

REGISTRY: dict[str, type[Strategy]] = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


class Strategy:
    name = "base"
    adaptive = False

    def __init__(self, base: TrainConfig, label: str | None = None, **params) -> None:
        self.base = base
        self.label = label or self.name
        self.params = params
        self.current: Run | None = None
        self.notes: dict = {}

    def execute(self, s: BudgetSession) -> Run | None:
        try:
            self.run(s)
        except BudgetExhausted:
            s.event("budget_exhausted")
        return self.current

    def run(self, s: BudgetSession) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


# ---------------------------------------------------------------- baselines
@register
class StaticBaseline(Strategy):
    """Fixed config + cosine schedule over ``epochs``. Budget-unaware."""

    name = "static"

    def run(self, s):
        cfg = self.base.with_(schedule="cosine_epochs")
        self.current = s.new_run(cfg)
        s.train(self.current, epochs=cfg.epochs)
        s.event("finished_planned_epochs", epochs=cfg.epochs)


@register
class BudgetLR(Strategy):
    """Fixed config, LR decays linearly to 0 at the energy budget."""

    name = "budget_lr"

    def run(self, s):
        self.current = s.new_run(self.base.with_(schedule="linear_budget"))
        s.train(self.current)


# ----------------------------------------------------------------- adaptive
@register
class Progressive(Strategy):
    """Progressive resizing and batch growth over the energy budget.

    ``phases`` is a list of ``[budget_fraction_end, overrides]``. Default:
    0-35 %: 16px, batch/2   35-70 %: 24px, batch   70-100 %: 32px, batch*2
    """

    name = "progressive"
    adaptive = True

    def run(self, s):
        bs = self.base.batch_size
        phases = self.params.get(
            "phases",
            [
                [0.35, {"resolution": 16, "batch_size": max(32, bs // 2)}],
                [0.70, {"resolution": 24, "batch_size": bs}],
                [1.00, {"resolution": None, "batch_size": bs * 2}],
            ],
        )
        self.current = None
        for end_frac, overrides in phases:
            if self.current is None:
                self.current = s.new_run(self.base.with_(schedule="linear_budget", **overrides))
            else:
                s.reconfigure(self.current, **overrides)
            cap = end_frac * s.budget_j - s.spent_j
            if cap <= 0:
                continue
            s.train(self.current, energy_cap_j=cap if end_frac < 1.0 else None)
            if self.current.diverged:
                return


def fit_saturating(e: np.ndarray, acc: np.ndarray):
    """Fit acc(E) = a - b * E^-c (power-law learning curve). Returns (a, b, c) or None."""
    if len(e) < 4:
        return None
    e = e / e.max()
    best = None
    for c in np.linspace(0.2, 2.0, 37):
        X = np.stack([np.ones_like(e), -(e ** -c)], 1)
        coef, res, *_ = np.linalg.lstsq(X, acc, rcond=None)
        err = float(np.sum((X @ coef - acc) ** 2))
        if coef[1] > 0 and (best is None or err < best[0]):
            best = (err, coef[0], coef[1], c)
    if best is None:
        return None
    return best[1], best[2], best[3]


@register
class GreenStop(Strategy):
    """Learning-curve extrapolation + early annealing to save energy.

    Trains with the budget-aware schedule. After ``min_frac`` of the budget it
    fits a power-law to (energy, val accuracy) points. If the predicted gain
    from spending the rest of the budget is below ``tolerance`` (absolute
    accuracy), it runs a short LR anneal (``anneal_frac`` of energy spent so
    far) and stops early - the unused energy is the saving.
    """

    name = "green_stop"
    adaptive = True

    def run(self, s):
        tol = self.params.get("tolerance", 0.01)
        min_frac = self.params.get("min_frac", 0.3)
        anneal_frac = self.params.get("anneal_frac", 0.15)
        run = self.current = s.new_run(self.base.with_(schedule="linear_budget"))
        pts_e, pts_a = [], []
        while True:
            e0 = s.spent_j
            s.train(run, epochs=1.0)
            if run.diverged:
                s.event("green_stop_diverged")
                return
            pts_e.append(s.spent_j)
            pts_a.append(run.last_val_acc)
            frac = s.spent_j / s.budget_j
            if frac < min_frac or len(pts_e) < 4:
                continue
            # use the latest half of the curve - early points are LR-warmup noise
            k = max(4, len(pts_e) // 2)
            fit = fit_saturating(np.array(pts_e[-k:]), np.array(pts_a[-k:]))
            if fit is None:
                continue
            a, b, c = fit
            emax = max(pts_e[-k:])
            pred_now = a - b * (s.spent_j / emax) ** -c
            pred_full = a - b * (s.budget_j / emax) ** -c
            # LR annealing at the end adds accuracy the fit cannot see; be conservative
            gain = pred_full - pred_now
            if gain < tol:
                s.event("green_stop_trigger", spent_frac=round(frac, 3), predicted_gain=round(gain, 4))
                anneal_j = anneal_frac * s.spent_j
                # restart a short linear decay from the current LR to 0 over anneal_j
                cur_lr_factor = max(0.0, 1.0 - frac)
                run.cfg = run.cfg.with_(lr=run.cfg.lr * cur_lr_factor)
                s.train(run, energy_cap_j=anneal_j, schedule_span_j=anneal_j, schedule_offset_j=s.spent_j)
                self.notes["stopped_at_frac"] = s.spent_j / s.budget_j
                return
            if s.spent_j - e0 > s.remaining_j:  # not enough left for another epoch: finish
                s.train(run)
                return


DEFAULT_CANDIDATES = [
    {"arch": "cnn", "width": 1.0},
    {"arch": "resnet8", "width": 1.0},
    {"arch": "resnet20", "width": 1.0},
    {"arch": "resnet20", "width": 0.5},
    {"arch": "mobilenet", "width": 1.0},
    {"arch": "resnet20", "precision": "bf16"},
    {"arch": "resnet14", "batch_size": 256},
    {"arch": "resnet20", "resolution": 24},
]


@register
class CarbonOptimizer(Strategy):
    """Energy-aware successive halving + warm-started exploitation.

    1. Every candidate gets the same energy slice. Validation accuracy after an
       *equal energy spend* is a fair comparison across configs with very
       different joules-per-sample.
    2. Keep the top 1/eta, give survivors eta x more energy (resuming, so no
       work is thrown away). Repeat until one is left.
    3. Spend the remaining budget on the winner with a linear-to-zero LR.

    ``explore_frac`` caps how much of the budget exploration may use.
    """

    name = "carbon_opt"
    adaptive = True

    def _fit_candidates_to_budget(self, s, runs, eta, explore_frac):
        """Small budgets can't afford meaningful probes of many candidates.

        Micro-benchmark every candidate for ``bench_steps`` steps (charged to the
        budget, and kept as training) to measure its joules per epoch, then keep
        the first n candidates (list order = priority) such that each first-round
        probe still gets at least ``min_probe_epochs`` of the median candidate's epoch.
        """
        min_ep = self.params.get("min_probe_epochs", 0.5)
        steps = self.params.get("bench_steps", 10)
        # benchmarking may use at most half of the exploration budget; candidates not
        # reached by then are dropped (list order = priority), at least one is kept
        bench_cap = self.params.get("bench_frac", 0.5) * explore_frac * s.budget_j
        e0 = s.spent_j
        # if the budget runs out during benchmarking, the submitted model is the first
        # candidate; record that so the note exists either way
        self.notes["candidates_kept"] = 1
        j_epoch = []
        for ru in runs:
            if j_epoch and s.spent_j - e0 >= bench_cap:
                break
            s.train(ru, epochs=steps / len(ru.loader), evaluate_at_end=False, phase="bench")
            j_epoch.append(ru.energy_j / max(ru.samples_seen, 1) * ru.loader.num_samples)
        keep = len(j_epoch)
        while keep > 2:
            rounds = math.ceil(math.log(keep, eta))
            slice_j = explore_frac * s.budget_j / (rounds * keep)
            if slice_j >= min_ep * float(np.median(j_epoch[:keep])):
                break
            keep -= 1
        keep = max(1, keep)
        self.notes["candidates_kept"] = keep
        if keep < len(runs):
            s.event("candidates_trimmed", kept=keep, of=len(runs), budget_j=round(s.budget_j))
        for ru in runs[keep:]:
            ru.model = ru.opt = None
        return runs[:keep]

    def run(self, s):
        cands = self.params.get("candidates", DEFAULT_CANDIDATES)
        eta = self.params.get("eta", 2)
        explore_frac = self.params.get("explore_frac", 0.3)
        valid = {f.name for f in fields(TrainConfig)}
        configs = []
        for c in cands:
            bad = set(c) - valid
            if bad:
                raise ValueError(f"unknown TrainConfig fields in candidate {c}: {bad}")
            configs.append(self.base.with_(schedule="constant", **c))

        runs = [s.new_run(c) for c in configs]
        self.current = runs[0]
        runs = self._fit_candidates_to_budget(s, runs, eta, explore_frac)
        n = len(runs)
        rounds = max(1, math.ceil(math.log(n, eta))) if n > 1 else 1
        # energy per round is equal: n*slice0 = (n/eta)*(slice0*eta) = ...
        slice_j = explore_frac * s.budget_j / (rounds * n)
        self.notes["profile"] = []
        alive = list(range(n))
        for r in range(rounds):
            for i in alive:
                s.train(runs[i], energy_cap_j=slice_j, phase=f"probe{r}")
                if self.current is None or runs[i].last_val_acc > self.current.last_val_acc:
                    self.current = runs[i]
            if r == 0:
                for i in alive:
                    ru = runs[i]
                    self.notes["profile"].append({
                        "config": ru.cfg.short(),
                        "j_per_sample": ru.energy_j / max(ru.samples_seen, 1),
                        "mflops_per_sample": ru.flops_per_sample / 1e6,
                        "params": ru.params,
                        "val_acc_after_probe": ru.last_val_acc,
                    })
            # diverged candidates rank last (val acc 0) and never survive if anything else does
            ranked = sorted(alive, key=lambda i: (not runs[i].diverged, runs[i].last_val_acc), reverse=True)
            keep = max(1, len(alive) // eta)
            alive = ranked[:keep]
            s.event("halving_round", round=r, survivors=[runs[i].cfg.short() for i in alive])
            slice_j *= eta
            if len(alive) == 1:
                break
        win = runs[alive[0]]
        for i, ru in enumerate(runs):
            if i != alive[0]:
                ru.model = ru.opt = None
        self.current = win
        self.notes["winner"] = win.cfg.short()
        s.event("winner", config=win.cfg.short(), probe_val=win.last_val_acc)
        win.cfg = win.cfg.with_(schedule="linear_budget")
        s.train(win, schedule_span_j=s.remaining_j, schedule_offset_j=s.spent_j)


def make_strategy(spec: dict | str, base: TrainConfig) -> Strategy:
    """Build a strategy from ``"name"`` or ``{"name":..., "label":..., "config": {...}, **params}``."""
    if isinstance(spec, str):
        spec = {"name": spec}
    spec = dict(spec)
    name = spec.pop("name")
    if name not in REGISTRY:
        raise ValueError(f"Unknown strategy {name!r}. Choices: {sorted(REGISTRY)}")
    cfg = base.with_(**spec.pop("config", {}))
    return REGISTRY[name](cfg, label=spec.pop("label", None), **spec)
