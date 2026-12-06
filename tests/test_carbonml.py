import json
import math

import numpy as np
import pytest
import torch

from carbonml.data import TensorLoader, make_synthetic
from carbonml.energy import EnergyMeter
from carbonml.models import ARCHS, build_model, estimate_flops
from carbonml.runner import run_experiment
from carbonml.strategies import REGISTRY, fit_saturating, make_strategy
from carbonml.trainer import BudgetSession, TrainConfig


@pytest.fixture(scope="module")
def data():
    return make_synthetic(n_train=600, n_val=200, n_test=200)


def _overshoot_limit(budget, session, run, frac):
    """Highest total energy a budgeted session may report.

    The budget plus the larger of ``frac * budget`` and ten training steps at the energy
    per step this run measured. On a busy machine every step costs more (slower steps burn
    more estimated CPU energy), so the allowance scales with the measured step cost instead
    of being a fixed number of joules. ``Run.j_per_step`` is only recorded from a run's
    second step on; if the budget ran out before that, use the run's average per step.
    """
    jps = run.j_per_step if run is not None and run.j_per_step else None
    if jps is None:
        steps = run.step if run is not None else 0
        jps = session.report.total_j / max(steps, 1)
    return budget + max(frac * budget, 10 * jps), jps


def test_meter_is_monotonic_and_reports():
    m = EnergyMeter(device="cpu", interval_s=0.02).start()
    a = m.joules()
    x = torch.randn(300, 300)
    for _ in range(50):
        x = x @ x.T / 300
    b = m.joules()
    rep = m.stop()
    assert b >= a >= 0
    assert rep.total_j > 0 and rep.elapsed_s > 0
    assert rep.sources["cpu"] in {"rapl", "estimated_tdp"}


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_models_forward(arch):
    m = build_model(arch, 10, 3, 0.5)
    assert m(torch.randn(2, 3, 32, 32)).shape == (2, 10)
    assert m(torch.randn(2, 3, 16, 16)).shape == (2, 10)  # progressive resizing
    assert estimate_flops(m) > 0


def test_loader_fraction_and_resolution(data):
    ld = TensorLoader(data, 64, fraction=0.5, resolution=16)
    xb, yb = next(iter(ld))
    assert xb.shape == (64, 3, 16, 16) and ld.num_samples == 300


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_strategy_respects_budget(data, name):
    base = TrainConfig(arch="cnn", width=0.5, batch_size=64, epochs=2, warmup_steps=5)
    spec = {"name": name}
    if name.startswith("carbon_opt"):
        spec["candidates"] = [{"arch": "cnn", "width": 0.5}, {"arch": "cnn", "width": 0.25}]
    strat = make_strategy(spec, base)
    budget = 40.0  # joules - small
    with BudgetSession(data, budget, device="cpu", check_every=1) as s:
        final = strat.execute(s)
    assert final is not None
    allowed, jps = _overshoot_limit(budget, s, final, frac=0.5)
    assert s.report.total_j <= allowed, (name, s.report.total_j, allowed, jps)
    acc = s.accuracy(final.model, "test")
    assert 0.0 <= acc <= 1.0


def test_fit_saturating_recovers_curve():
    e = np.linspace(1, 10, 10)
    acc = 0.9 - 0.5 * e ** -0.7
    a, b, c = fit_saturating(e, acc)
    assert abs(a - 0.9) < 0.02


def test_run_experiment_end_to_end(tmp_path):
    cfg = {
        "name": "t",
        "dataset": "synthetic",
        "dataset_kwargs": {"n_train": 400, "n_val": 100, "n_test": 100},
        "device": "cpu",
        "base_config": {"arch": "cnn", "width": 0.25, "batch_size": 64, "epochs": 1},
        "budgets_kj": [0.02],
        "strategies": ["static", "budget_lr"],
    }
    out = run_experiment(cfg, tmp_path, log=lambda *a: None)
    rows = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    assert {r["strategy"] for r in rows} == {"static", "budget_lr"}
    assert all(not math.isnan(r["test_acc"]) for r in rows)
    from carbonml.analysis import plot_all, write_summary

    assert plot_all(out)
    assert write_summary(out).exists()


def test_idle_baseline_records_active_energy(tmp_path):
    cfg = {
        "name": "idle",
        "dataset": "synthetic",
        "dataset_kwargs": {"n_train": 400, "n_val": 100, "n_test": 100},
        "device": "cpu",
        "seeds": [0, 1],
        "energy": {"idle_baseline": True, "idle_seconds": 0.3, "idle_settle_s": 0},
        "base_config": {"arch": "cnn", "width": 0.25, "batch_size": 64, "epochs": 1},
        "budgets_kj": [0.02],
        "strategies": ["budget_lr"],
    }
    out = run_experiment(cfg, tmp_path, log=lambda *a: None)
    rows = [json.loads(line) for line in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        assert r["idle_w"] > 0 and r["idle_s"] >= 0.25
        assert r["active_j"] == pytest.approx(max(0.0, r["energy_j"] - r["idle_w"] * r["time_s"]))
        assert r["budget_used_frac"] == pytest.approx(r["energy_j"] / r["budget_j"])  # budget on gross energy
    from carbonml.analysis import write_summary

    text = write_summary(out).read_text(encoding="utf-8")
    assert "active energy (idle W)" in text and " W) |" in text and "not recorded" not in text


def test_summary_without_idle_columns_and_bootstrap_cis():
    import pandas as pd

    from carbonml.analysis import bootstrap_accuracy_ci, bootstrap_savings_ci, energy_savings, summarize

    rows = []
    for seed, (r_lo, r_hi, f_lo) in enumerate([(0.70, 0.90, 0.80), (0.72, 0.92, 0.90)]):
        rows += [
            {"strategy": "ref", "budget_j": 1000.0, "seed": seed, "test_acc": r_lo, "energy_j": 1000.0},
            {"strategy": "ref", "budget_j": 2000.0, "seed": seed, "test_acc": r_hi, "energy_j": 2000.0},
            {"strategy": "fast", "budget_j": 1000.0, "seed": seed, "test_acc": f_lo, "energy_j": 1000.0},
        ]
    df = pd.DataFrame(rows)
    for col in ("gpu_j", "cpu_j", "budget_used_frac", "time_s", "gpu_util_mean", "gpu_mem_peak_mb",
                "rss_peak_mb", "co2_g"):
        df[col] = 1.0
    s = summarize(df)  # old runs: no idle_w / active_j columns
    assert s.idle_w.isna().all() and s.active_kj.isna().all()

    ci = bootstrap_accuracy_ci(df, b=4000).set_index(["strategy", "budget_j"])
    # with 2 seeds the percentile interval is the range of the two seeds
    assert ci.loc[("ref", 2000.0)].acc_ci_lo == pytest.approx(0.90)
    assert ci.loc[("ref", 2000.0)].acc_ci_hi == pytest.approx(0.92)

    # point estimate: target = 0.91 - 0.005 and fast's mean is 0.85, so it is not reached
    assert math.isnan(energy_savings(df, "ref").set_index("strategy").loc["fast"].saving_vs_reference)
    sv = bootstrap_savings_ci(df, "ref", b=4000).set_index("strategy")
    assert sv.loc["ref"].reached_frac == 1.0 and sv.loc["ref"].saving_ci_lo == pytest.approx(0.0)
    # reached only if fast resamples seed 1 twice (0.90) and ref resamples seed 0 twice (target 0.895): p = 1/16
    assert 0.03 < sv.loc["fast"].reached_frac < 0.1
    assert sv.loc["fast"].saving_ci_hi == pytest.approx(0.5)


def test_cli_meter_idle(capsys):
    from carbonml.cli import main

    assert main(["meter", "--idle", "0.3", "--device", "cpu", "--arch", "cnn"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["arch"] == "cnn" and res["idle_w"] > 0 and res["idle_s"] >= 0.25


def test_budget_overshoot_is_small():
    data = make_synthetic(n_train=2000, n_val=200, n_test=200)
    base = TrainConfig(arch="cnn", width=0.5, batch_size=64, warmup_steps=5)
    for budget in (60.0, 150.0):
        strat = make_strategy("budget_lr", base)
        with BudgetSession(data, budget, device="cpu") as s:
            strat.execute(s)
        assert s.report.total_j <= budget * 1.03, (budget, s.report.total_j)


def test_divergence_is_detected_and_stops(data):
    base = TrainConfig(arch="cnn", width=0.5, batch_size=64, lr=1e6, grad_clip=None, warmup_steps=1)
    strat = make_strategy("green_stop", base)
    with BudgetSession(data, 200.0, device="cpu") as s:
        final = strat.execute(s)
    assert final.diverged
    assert any(e["kind"] == "diverged" for e in s.events)


def test_carbon_opt_trims_candidates_on_small_budget(data):
    base = TrainConfig(arch="cnn", width=0.25, batch_size=64, warmup_steps=5)
    cands = [{"arch": "cnn", "width": w} for w in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)]
    strat = make_strategy({"name": "carbon_opt", "candidates": cands, "min_probe_epochs": 1.0}, base)
    with BudgetSession(data, 30.0, device="cpu") as s:
        final = strat.execute(s)
    assert strat.notes["candidates_kept"] < len(cands)
    # benchmarking is capped at half the exploration budget
    bench = [e for e in s.events if e["kind"] == "candidates_trimmed"]
    allowed, jps = _overshoot_limit(30.0, s, final, frac=0.1)
    assert bench and s.report.total_j <= allowed, (s.report.total_j, allowed, jps)
    assert all(math.isfinite(p["val_acc_after_probe"]) for p in strat.notes["profile"])


def test_short_probe_reports_finite_loss(data):
    base = TrainConfig(arch="cnn", width=0.25, batch_size=64, warmup_steps=5)
    with BudgetSession(data, 1e9, device="cpu") as s:
        run = s.new_run(base)
        s.train(run, epochs=3 / len(run.loader))  # 3 steps, fewer than the old 20-step logging interval
    assert math.isfinite(run.last_loss) and not run.diverged


class _FakeNVML:
    """Stand-in for pynvml: 50 W power sensor, energy counter running at 2x (a faulty counter)."""

    class NVMLError(Exception):
        pass

    def __init__(self):
        import time as _t

        self._t = _t
        self.t0 = _t.perf_counter()

    def nvmlInit(self):
        pass

    def nvmlDeviceGetHandleByIndex(self, i):
        return object()

    def nvmlDeviceGetTotalEnergyConsumption(self, h):  # mJ
        return int((self._t.perf_counter() - self.t0) * 100.0 * 1000)

    def nvmlDeviceGetPowerUsage(self, h):  # mW
        return 50_000

    def nvmlDeviceGetUtilizationRates(self, h):
        return type("U", (), {"gpu": 90})()

    def nvmlDeviceGetMemoryInfo(self, h):
        return type("M", (), {"used": 2**30})()


@pytest.mark.parametrize("method,expected_w", [("counter", 100.0), ("power", 50.0)])
def test_gpu_method_and_cross_check(monkeypatch, method, expected_w):
    import time

    import carbonml.energy as en

    monkeypatch.setattr(en, "_HAS_NVML", True)
    monkeypatch.setattr(en, "pynvml", _FakeNVML(), raising=False)
    m = en.EnergyMeter(device="cuda", interval_s=0.02, include_cpu=False, gpu_method=method).start()
    time.sleep(0.5)
    rep = m.stop()
    assert rep.gpu_j / rep.elapsed_s == pytest.approx(expected_w, rel=0.15)
    assert rep.gpu_j_counter / rep.gpu_j_power == pytest.approx(2.0, rel=0.15)


def test_carbon_opt_score_is_last_val_acc():
    """carbon_opt's ranking is unchanged: it scores a candidate by its latest val accuracy."""
    from types import SimpleNamespace

    strat = make_strategy("carbon_opt", TrainConfig(arch="cnn"))
    for acc in (0.0, 0.42, 0.9):
        assert strat._score(SimpleNamespace(last_val_acc=acc, diverged=False)) == acc


def test_carbon_opt_lc_extrapolates_learning_curve():
    """A rising, saturating curve is extrapolated above the last point and stays <= 1."""
    from types import SimpleNamespace

    strat = make_strategy("carbon_opt_lc", TrainConfig(arch="cnn"))
    strat._session, strat._explore_frac = SimpleNamespace(budget_j=10_000.0), 0.25
    run = SimpleNamespace(last_val_acc=0.60, diverged=False, energy_j=400.0, cfg=TrainConfig(arch="cnn"))
    e = np.array([50.0, 100.0, 200.0, 400.0])
    strat._points = {id(run): [(float(x), float(0.8 - 0.3 * (x / 400.0) ** -0.5 / 1.5)) for x in e]}
    run.last_val_acc = strat._points[id(run)][-1][1]
    pred = strat._score(run)
    rec = strat.notes["lc_predictions"][-1]
    assert rec["fit"] is not None and rec["e_final_j"] == 400.0 + 0.75 * 10_000.0
    assert run.last_val_acc < pred <= 1.0
    # too few points: falls back to the latest val accuracy
    strat._points = {id(run): [(100.0, 0.5), (200.0, 0.55)]}
    run.last_val_acc = 0.55
    assert strat._score(run) == 0.55


def test_carbon_opt_lc_records_predictions(data):
    base = TrainConfig(arch="cnn", width=0.25, batch_size=64, warmup_steps=5)
    cands = [{"arch": "cnn", "width": w} for w in (0.25, 0.5, 0.75, 1.0)]
    strat = make_strategy(
        {"name": "carbon_opt_lc", "candidates": cands, "min_probe_epochs": 0.0, "probe_val_size": 100}, base
    )
    with BudgetSession(data, 150.0, device="cpu") as s:
        final = strat.execute(s)
    assert final is not None
    preds = strat.notes["lc_predictions"]
    assert preds and all("_id" not in p for p in preds)
    for p in preds:
        assert {"config", "points", "fit", "e_final_j", "last_val_acc", "predicted"} <= set(p)
        assert p["last_val_acc"] <= p["predicted"] <= 1.0
    assert all(len(p["points"]) >= 2 for p in preds)
    rounds = [e for e in s.events if e["kind"] == "halving_round"]
    assert rounds and all("scores" in e for e in rounds)


def _record_lrs(run):
    """Record the LR used at every optimizer step of ``run``."""
    lrs, orig = [], run.opt.step

    def step(*a, **k):
        lrs.append(run.opt.param_groups[0]["lr"])
        return orig(*a, **k)

    run.opt.step = step
    return lrs


def test_carbon_opt_anneal_probe_anneals_lr_to_zero(data):
    base = TrainConfig(arch="cnn", width=0.25, batch_size=32, warmup_steps=1)
    strat = make_strategy({"name": "carbon_opt_anneal", "probe_val_size": 100}, base)
    with BudgetSession(data, 1e9, device="cpu") as s:
        run = s.new_run(base.with_(schedule="constant"))
        peak = run.cfg.scaled_lr()
        # measure J/step over enough steps for the meter (100 ms sampling) to have real samples
        s.train(run, epochs=2.0, evaluate_at_end=False)
        assert run.j_per_step and run.j_per_step > 0
        slice_j = 60 * run.j_per_step
        for _ in range(2):  # two slices: anneal, warm restart, anneal again
            lrs = _record_lrs(run)
            strat._probe(s, run, slice_j, r=0)
            assert max(lrs) >= 0.7 * peak  # starts (again) near the peak LR
            assert lrs[-1] <= 0.2 * peak  # ends close to zero
            # decays over the slice. Not checked step by step: the schedule follows the energy
            # meter, whose reading can step back slightly when a real sample replaces its
            # extrapolation, which is visible on a slice this small.
            q = max(1, len(lrs) // 4)
            assert sum(lrs[-q:]) / q < 0.5 * sum(lrs[:q]) / q


def test_carbon_opt_anneal_protected_survives_round_0(data):
    from types import SimpleNamespace

    base = TrainConfig(arch="resnet8", width=0.25, batch_size=64, warmup_steps=5)
    cands = [{"arch": "cnn", "width": 0.5}, {"arch": "cnn", "width": 0.25}, {"arch": "resnet8", "width": 0.25}]
    strat = make_strategy({"name": "carbon_opt_anneal", "candidates": cands, "min_probe_epochs": 0.0}, base)
    # unit level: the protected candidate ranked last still survives round 0, not later rounds
    configs = strat._order_candidates([base.with_(**c) for c in cands])
    assert configs[0].arch == "resnet8" and strat.notes["protected"] == configs[0].short()
    runs = [SimpleNamespace(cfg=c, diverged=False) for c in configs]
    assert strat._select(0, [1, 2, 0], 1, runs) == [1, 0]
    assert strat._select(1, [1, 0], 1, runs) == [1]
    assert strat._n_rounds(3, 2) == 2  # 3 -> 1 + bye = 2 -> 1
    # end to end on synthetic data
    with BudgetSession(data, 100.0, device="cpu") as s:
        strat2 = make_strategy({"name": "carbon_opt_anneal", "candidates": cands, "min_probe_epochs": 0.0,
                                "probe_val_size": 100}, base)
        final = strat2.execute(s)
    assert final is not None
    r0 = [e for e in s.events if e["kind"] == "halving_round" and e["round"] == 0]
    assert r0 and strat2.notes["protected"] in r0[0]["survivors"]
    assert "scores" in r0[0]
