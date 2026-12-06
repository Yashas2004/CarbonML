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
* ``carbon_opt_lc`` - carbon_opt, but candidates are ranked by the accuracy their
                    learning curve predicts at the energy they would get if they
                    won, not by their accuracy after a short probe.
* ``carbon_opt_anneal`` - carbon_opt with probes that anneal the LR to zero over
                    each slice, and a protected reference candidate that cannot
                    be eliminated in round 0.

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


def fit_saturating(e: np.ndarray, acc: np.ndarray, min_points: int = 4):
    """Fit acc(E) = a - b * E^-c (power-law learning curve). Returns (a, b, c) or None.

    ``E`` is normalised by its maximum, so predictions use ``E / e.max()``.
    """
    if len(e) < min_points:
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

    def _probe(self, s, run, slice_j, r):
        """Train one candidate for its probe slice in round ``r``."""
        s.train(run, energy_cap_j=slice_j, phase=f"probe{r}")

    def _score(self, run):
        """Ranking score of a candidate after a round: its latest validation accuracy."""
        return run.last_val_acc

    def _order_candidates(self, configs):
        """Candidate order before benchmarking/trimming (list order = priority)."""
        return configs

    def _n_rounds(self, n, eta):
        """Number of successive-halving rounds for ``n`` candidates."""
        return max(1, math.ceil(math.log(n, eta))) if n > 1 else 1

    def _select(self, r, ranked, keep, runs):
        """Survivors of round ``r``: the ``keep`` best of ``ranked`` (best first)."""
        return ranked[:keep]

    def run(self, s):
        cands = self.params.get("candidates", DEFAULT_CANDIDATES)
        eta = self.params.get("eta", 2)
        explore_frac = self.params.get("explore_frac", 0.3)
        self._session, self._explore_frac = s, explore_frac
        valid = {f.name for f in fields(TrainConfig)}
        configs = []
        for c in cands:
            bad = set(c) - valid
            if bad:
                raise ValueError(f"unknown TrainConfig fields in candidate {c}: {bad}")
            configs.append(self.base.with_(schedule="constant", **c))
        configs = self._order_candidates(configs)

        runs = [s.new_run(c) for c in configs]
        self.current = runs[0]
        runs = self._fit_candidates_to_budget(s, runs, eta, explore_frac)
        n = len(runs)
        rounds = self._n_rounds(n, eta)
        # energy per round is equal: n*slice0 = (n/eta)*(slice0*eta) = ...
        slice_j = explore_frac * s.budget_j / (rounds * n)
        self.notes["profile"] = []
        alive = list(range(n))
        for r in range(rounds):
            for i in alive:
                self._probe(s, runs[i], slice_j, r)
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
            # diverged candidates rank last and never survive if anything else does
            scores = {i: self._score(runs[i]) for i in alive}
            ranked = sorted(alive, key=lambda i: (not runs[i].diverged, scores[i]), reverse=True)
            keep = max(1, len(alive) // eta)
            survivors = self._select(r, ranked, keep, runs)
            s.event("halving_round", round=r, survivors=[runs[i].cfg.short() for i in survivors],
                    scores={runs[i].cfg.short(): round(float(scores[i]), 4) for i in ranked})
            alive = survivors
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


@register
class CarbonOptimizerLC(CarbonOptimizer):
    """carbon_opt with learning-curve-aware ranking.

    Plain successive halving ranks candidates by validation accuracy after a short,
    equal-energy probe, which favours models that learn fast early but plateau low.
    Here every probe slice is split into two halves with a validation pass after each,
    so a candidate collects (energy, accuracy) points across rounds. With 3 or more
    points, a power law (``fit_saturating``) is extrapolated to the energy the
    candidate would end with if it won: its energy so far plus the non-exploration
    budget. That prediction, clipped to [latest val acc, 1], is the ranking score;
    with fewer points or a failed fit the score is the latest val accuracy.

    Probe validation passes use only the first ``probe_val_size`` (default 1000)
    validation images to keep their energy cost down. The winner's training and the
    final test accuracy are unchanged.
    """

    name = "carbon_opt_lc"
    adaptive = True

    def _probe(self, s, run, slice_j, r):
        if not hasattr(self, "_points"):
            self._points: dict[int, list[tuple[float, float]]] = {}
            self.notes["lc_predictions"] = []
        n_val = self.params.get("probe_val_size", 1000)
        pts = self._points.setdefault(id(run), [])
        for half in range(2):
            s.train(run, energy_cap_j=slice_j / 2, phase=f"probe{r}.{half}", eval_max_samples=n_val)
            if run.diverged:
                return
            pts.append((float(run.energy_j), float(run.last_val_acc)))

    def _score(self, run):
        last = float(run.last_val_acc)
        if run.diverged:
            return last
        pts = getattr(self, "_points", {}).get(id(run), [])
        e_final = run.energy_j + (1.0 - self._explore_frac) * self._session.budget_j
        fit, pred = None, last
        if len(pts) >= 3:
            e = np.array([p[0] for p in pts])
            a = np.array([p[1] for p in pts])
            fit = fit_saturating(e, a, min_points=3)
            if fit is not None:
                A, B, C = fit
                raw = A - B * (e_final / e.max()) ** -C
                if np.isfinite(raw):
                    pred = float(min(max(raw, last), 1.0))
                else:
                    fit = None
        rec = {
            "config": run.cfg.short(),
            "points": [[round(x, 1), round(y, 4)] for x, y in pts],
            "fit": [float(v) for v in fit] if fit is not None else None,
            "e_final_j": round(float(e_final), 1),
            "last_val_acc": last,
            "predicted": pred,
        }
        preds = self.notes.setdefault("lc_predictions", [])
        # keep the latest record per candidate (runs are scored once per round)
        for k, old in enumerate(preds):
            if old.get("_id") == id(run):
                preds[k] = {**rec, "_id": id(run)}
                break
        else:
            preds.append({**rec, "_id": id(run)})
        return pred

    def run(self, s):
        try:
            super().run(s)
        finally:  # also when the budget runs out mid-strategy (BudgetExhausted)
            # drop internal ids before the notes are written to runs.jsonl
            self.notes["lc_predictions"] = [
                {k: v for k, v in p.items() if k != "_id"} for p in self.notes.get("lc_predictions", [])
            ]


@register
class CarbonOptimizerAnneal(CarbonOptimizer):
    """carbon_opt with annealed probes and a protected reference candidate.

    Plain probes run at a constant, high LR, which flatters models that learn fast
    early: a deeper model's val accuracy mid-way through a high-LR phase says little
    about where it ends up. Here every probe slice is trained with a linear-to-zero
    LR over the slice (warm restart to the peak LR at the next slice), so each score
    is the val accuracy of an *annealed* model for that energy. No curve fitting.

    ``protect`` (default: the base config's arch) names the reference candidate: the
    first candidate whose arch matches (or, for a dict, whose fields all match). It is
    moved to the front of the candidate list, so budget trimming always keeps it, and
    it gets a bye in round 0: it survives round 0 in addition to the usual survivors
    and competes from round 1. Probe validations use the first ``probe_val_size``
    (default 1000) validation images, as in carbon_opt_lc.
    """

    name = "carbon_opt_anneal"
    adaptive = True

    def _matches_protect(self, cfg):
        spec = self.params.get("protect", self.base.arch)
        if isinstance(spec, dict):
            return all(getattr(cfg, k) == v for k, v in spec.items())
        return cfg.arch == spec

    def _order_candidates(self, configs):
        self._protected_cfg = next((c for c in configs if self._matches_protect(c)), None)
        if self._protected_cfg is None:
            return configs
        self.notes["protected"] = self._protected_cfg.short()
        return [self._protected_cfg] + [c for c in configs if c is not self._protected_cfg]

    def _protected_index(self, runs):
        cfg = getattr(self, "_protected_cfg", None)
        return next((i for i, ru in enumerate(runs) if cfg is not None and ru.cfg == cfg.with_(
            schedule=ru.cfg.schedule)), None)

    def _n_rounds(self, n, eta):
        # simulate the halving with the round-0 bye so the last round leaves one winner
        alive, rounds = n, 0
        while alive > 1:
            nxt = max(1, alive // eta)
            if rounds == 0 and n > 1 and getattr(self, "_protected_cfg", None) is not None:
                nxt = min(alive, nxt + 1)
            alive, rounds = nxt, rounds + 1
            if rounds > 50:  # pragma: no cover - guard against eta <= 1
                break
        return max(1, rounds)

    def _select(self, r, ranked, keep, runs):
        survivors = ranked[:keep]
        p = self._protected_index(runs)
        if r == 0 and p is not None and p in ranked and p not in survivors and not runs[p].diverged:
            survivors = survivors + [p]  # bye: the reference competes from round 1
        return survivors

    def _probe(self, s, run, slice_j, r):
        # linear-to-zero LR over this slice; the next slice restarts at the peak LR
        run.cfg = run.cfg.with_(schedule="linear_budget")
        s.train(run, energy_cap_j=slice_j, schedule_span_j=slice_j, schedule_offset_j=s.spent_j,
                phase=f"probe{r}", eval_max_samples=self.params.get("probe_val_size", 1000))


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
