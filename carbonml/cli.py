"""Command line entry point: ``carbonml {run,plot,calibrate,meter}``."""

from __future__ import annotations

import argparse
import json
import sys
import time

from .analysis import plot_all, write_summary
from .runner import calibrate, load_config, run_experiment
from .trainer import TrainConfig, resolve_device


def main(argv=None):
    p = argparse.ArgumentParser(prog="carbonml", description="Energy-budgeted ML training experiments")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run an experiment from a YAML config, then plot")
    r.add_argument("config")
    r.add_argument("--out", default=None, help="output root (default: results/)")
    r.add_argument("--device", default=None, help="override device: auto|cpu|cuda|mps")
    r.add_argument("--no-plot", action="store_true")

    pl = sub.add_parser("plot", help="(re)build figures + summary.md for a results folder")
    pl.add_argument("exp_dir")
    pl.add_argument("--reference", default="static")

    c = sub.add_parser("calibrate", help="measure joules/epoch for a config to size budgets")
    c.add_argument("--dataset", default="cifar10")
    c.add_argument("--arch", default="resnet20")
    c.add_argument("--batch-size", type=int, default=128)
    c.add_argument("--precision", default="fp32")
    c.add_argument("--device", default="auto")

    m = sub.add_parser("meter", help="print which energy backends are available on this machine")
    m.add_argument("--device", default="auto")
    m.add_argument("--seconds", type=float, default=3.0)
    m.add_argument("--idle", type=float, default=None, metavar="SECONDS",
                   help="measure idle power for SECONDS with the model loaded (no training)")
    m.add_argument("--arch", default="resnet20", help="model to load for --idle")
    m.add_argument("--gpu-method", default="counter", choices=["counter", "power"])
    m.add_argument("--no-cpu", action="store_true", help="GPU energy only (like energy: {include_cpu: false})")

    a = p.parse_args(argv)
    if a.cmd == "run":
        cfg = load_config(a.config)
        if a.device:
            cfg["device"] = a.device
        out = run_experiment(cfg, a.out)
        if not a.no_plot:
            plot_all(out)
            print(f"summary: {write_summary(out)}")
    elif a.cmd == "plot":
        plot_all(a.exp_dir)
        print(f"summary: {write_summary(a.exp_dir, a.reference)}")
    elif a.cmd == "calibrate":
        from .data import load_dataset

        dev = resolve_device(a.device)
        data = load_dataset(a.dataset)
        cfg = TrainConfig(arch=a.arch, batch_size=a.batch_size, precision=a.precision)
        print(json.dumps(calibrate(data, cfg, dev), indent=2))
    elif a.cmd == "meter":
        from .energy import EnergyMeter, measure_idle_power

        dev = resolve_device(a.device)
        kw = {"gpu_method": a.gpu_method, "include_cpu": not a.no_cpu}
        if a.idle:
            import torch

            from .models import build_model

            model = build_model(a.arch).to(dev)
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            res = measure_idle_power(dev, a.idle, **kw)
            del model
            print(json.dumps({"arch": a.arch, "device": dev, **res}, indent=2))
            return 0
        meter = EnergyMeter(device=dev, **kw).start()
        time.sleep(a.seconds)
        print(json.dumps(meter.stop().to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
