"""Experiment runner: strategies x energy budgets x seeds -> results/<name>/runs.jsonl."""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from .data import load_dataset
from .energy import EnergyMeter, measure_idle_power, try_set_gpu_power_limit
from .models import build_model
from .strategies import make_strategy
from .trainer import BudgetSession, TrainConfig, resolve_device


def load_config(path: str | os.PathLike) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def hardware_info(device: str) -> dict:
    info = {
        "device": device,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu": platform.processor() or platform.machine(),
        "cpu_threads": torch.get_num_threads(),
    }
    if device.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def calibrate(data, base: TrainConfig, device: str, epochs: float = 1.0, log=print, meter_kw=None) -> dict:
    """Measure joules for ``epochs`` of the base config (used to size budgets)."""
    meter = EnergyMeter(device=device, **(meter_kw or {}))
    with BudgetSession(data, budget_j=float("inf"), device=device, meter=meter) as s:
        run = s.new_run(base.with_(schedule="constant"))
        # warm-up a few steps so cuDNN autotune / allocation isn't billed to the epoch
        s.train(run, epochs=0.05)
        e0, t0 = s.spent_j, s.elapsed_s
        s.train(run, epochs=epochs)
        j = (s.spent_j - e0) / epochs
        t = (s.elapsed_s - t0) / epochs
    out = {
        "config": base.short(),
        "joules_per_epoch": j,
        "seconds_per_epoch": t,
        "energy_sources": meter.sources,
        "estimated": meter.is_estimated,
    }
    log(f"[calibrate] {base.short()}: {j:,.0f} J/epoch, {t:.1f} s/epoch, sources={meter.sources}")
    return out


def run_experiment(cfg: dict, out_dir: str | None = None, log=print) -> Path:
    name = cfg.get("name", "experiment")
    out = Path(out_dir or cfg.get("out_dir", "results")) / name
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.get("device", "auto"))
    power_status = try_set_gpu_power_limit(cfg.get("gpu_power_limit_w"))
    seeds = cfg.get("seeds", [0])
    base = TrainConfig(**cfg.get("base_config", {}))
    ds_kw = cfg.get("dataset_kwargs", {})
    data = load_dataset(cfg.get("dataset", "cifar10"), cfg.get("data_root", "./data"), seed=0, **ds_kw)
    log(f"device={device} dataset={data.name} train={len(data.x_train)} val={len(data.x_val)} "
        f"test={len(data.x_test)} power_limit={power_status}")

    # ---- meter options, e.g. energy: {include_cpu: false} for GPU-only budgets, or
    # energy: {cpu_tdp_w: 45} to set the CPU power used by the estimate (laptops!)
    meter_kw = dict(cfg.get("energy", {}))
    # energy: {idle_baseline: true} measures idle power before each run (outside the budget)
    # and records active energy = gross - idle_w x time. Budgets always stay on gross energy.
    idle = None
    if meter_kw.pop("idle_baseline", False):
        idle = {"seconds": float(meter_kw.pop("idle_seconds", 10.0)),
                "settle_s": float(meter_kw.pop("idle_settle_s", 2.0))}
    else:
        meter_kw.pop("idle_seconds", None)
        meter_kw.pop("idle_settle_s", None)
    if cfg.get("carbon_intensity_g_per_kwh"):
        meter_kw["carbon_intensity_g_per_kwh"] = cfg["carbon_intensity_g_per_kwh"]

    # ---- budgets: absolute (kJ) or relative to measured J/epoch of the base config
    calib = None
    if "budgets_kj" in cfg:
        budgets = [b * 1000.0 for b in cfg["budgets_kj"]]
    else:
        calib = calibrate(data, base, device, cfg.get("calibration_epochs", 1.0), log=log, meter_kw=meter_kw)
        if calib["joules_per_epoch"] <= 0:
            raise ValueError(
                f"The meter measured 0 J (sources={calib['energy_sources']}). With energy.include_cpu: false "
                "you need a GPU with NVML metering (pip install nvidia-ml-py, CUDA build of torch)."
            )
        budgets = [k * calib["joules_per_epoch"] for k in cfg.get("budgets_epochs", [5, 10, 20])]
    meta = {
        "name": name,
        "config": cfg,
        "hardware": hardware_info(device),
        "calibration": calib,
        "budgets_j": budgets,
        "gpu_power_limit": power_status,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    done = set()
    runs_path = out / "runs.jsonl"
    if runs_path.exists() and cfg.get("resume", True):
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["strategy"], round(r["budget_j"]), r["seed"]))

    for budget in budgets:
        for spec in cfg["strategies"]:
            for seed in seeds:
                strat = make_strategy(spec, base)
                key = (strat.label, round(budget), seed)
                if key in done:
                    log(f"skip {key} (already in runs.jsonl)")
                    continue
                log(f"\n=== {strat.label} | budget {_fmt_j(budget)} | seed {seed} ===")
                rec = run_one(data, strat, budget, seed, device, meter_kw, log, idle=idle)
                with runs_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=float) + "\n")
                log(f"=> test_acc={rec['test_acc']:.4f} energy={_fmt_j(rec['energy_j'])} "
                    f"({100 * rec['budget_used_frac']:.0f}% of budget) time={rec['time_s']:.0f}s")
    return out


def _fmt_j(j: float) -> str:
    return f"{j / 1000:.2f} kJ" if j >= 1000 else f"{j:.0f} J"


def idle_baseline(data, cfg: TrainConfig, device: str, seconds: float = 10.0, settle_s: float = 0.0,
                  meter_kw=None) -> dict:
    """Idle power with ``cfg``'s model resident on ``device`` (nothing training)."""
    model = build_model(cfg.arch, data.num_classes, data.in_channels, cfg.width).to(device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    try:
        return measure_idle_power(device, seconds, settle_s=settle_s, **(meter_kw or {}))
    finally:
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def run_one(data, strat, budget_j, seed, device, meter_kw=None, log=print, idle=None) -> dict:
    idle_rec = None
    if idle:
        idle_rec = idle_baseline(data, strat.base, device, idle["seconds"], idle.get("settle_s", 0.0), meter_kw)
        log(f"[idle_baseline] {idle_rec['idle_w']:.1f} W over {idle_rec['idle_s']:.1f} s (not counted in the budget)")
    torch.manual_seed(seed)  # after the idle model, so runs are identical with or without the baseline
    meter = EnergyMeter(device=device, **(meter_kw or {}))
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    s = BudgetSession(data, budget_j, device=device, seed=seed, meter=meter, log_fn=log)
    with s:
        final = strat.execute(s)
    rep = s.report
    test_acc = s.accuracy(final.model, "test", final.cfg.precision) if final else 0.0
    val_acc = s.accuracy(final.model, "val", final.cfg.precision) if final else 0.0
    return {
        "strategy": strat.label,
        "strategy_type": strat.name,
        "adaptive": strat.adaptive,
        "seed": seed,
        "budget_j": budget_j,
        "test_acc": test_acc,
        "val_acc": val_acc,
        "energy_j": rep.total_j,
        "gpu_j": rep.gpu_j,
        "gpu_j_counter": rep.gpu_j_counter,
        "gpu_j_power": rep.gpu_j_power,
        "cpu_j": rep.cpu_j,
        "budget_used_frac": rep.total_j / budget_j,
        "time_s": rep.elapsed_s,
        "avg_power_w": rep.avg_power_w,
        "gpu_util_mean": rep.gpu_util_mean,
        "gpu_mem_peak_mb": rep.gpu_mem_peak_mb,
        "torch_cuda_mem_peak_mb": (torch.cuda.max_memory_allocated() / 2**20) if device.startswith("cuda") else None,
        "cpu_util_mean": rep.cpu_util_mean,
        "rss_peak_mb": rep.rss_peak_mb,
        "kwh": rep.kwh,
        "co2_g": rep.co2_g,
        "energy_sources": rep.sources,
        # idle baseline (None unless energy.idle_baseline): active = gross - idle power x time
        "idle_w": idle_rec["idle_w"] if idle_rec else None,
        "idle_s": idle_rec["idle_s"] if idle_rec else None,
        "active_j": max(0.0, rep.total_j - idle_rec["idle_w"] * rep.elapsed_s) if idle_rec else None,
        "final_config": asdict(final.cfg) if final else None,
        "samples_seen": final.samples_seen if final else 0,
        "params": final.params if final else 0,
        "mflops_per_sample": final.flops_per_sample / 1e6 if final else 0,
        "curve": [asdict(p) for p in s.curve],
        "events": s.events,
        "notes": strat.notes,
    }
