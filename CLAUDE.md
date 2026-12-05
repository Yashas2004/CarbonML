# CarbonML - notes for Claude Code

Energy-budgeted training research project (PyTorch). Goal: best model quality under a fixed energy budget (joules).

## Commands
- Install: `pip install -e ".[gpu,dev]"` (Mac/CPU: `pip install -e ".[dev]"`). Windows + NVIDIA: install torch/torchvision from `--index-url https://download.pytorch.org/whl/cu130` first, or torch is CPU-only and NVML is never used.
- Always open text files with `encoding="utf-8"` (Windows defaults to cp1252).
- Tests: `pytest -q` (~10 s, CPU, synthetic data). Run after every change.
- Pipeline check: `carbonml run configs/smoke.yaml` (~1 min, CPU).
- Real experiments: `carbonml run configs/cifar10_gpu.yaml` (GPU) or `configs/cifar10_cpu.yaml`.
- Rebuild figures/summary: `carbonml plot results/<name>`.
- Energy backends on this machine: `carbonml meter`.

## Architecture
- `carbonml/energy.py` EnergyMeter: background thread, NVML (GPU) + RAPL or TDP estimate (CPU). `joules()` is cheap.
- `carbonml/trainer.py` TrainConfig (all knobs) and BudgetSession (owns meter + budget; `new_run`, `train`, `evaluate`, `reconfigure`). `train` raises BudgetExhausted when the budget is spent.
- `carbonml/strategies.py` Strategy subclasses registered with `@register`; each implements `run(session)` and keeps `self.current` = the model to submit.
- `carbonml/runner.py` grid over budgets x strategies x seeds -> `results/<name>/runs.jsonl` (resumable).
- `carbonml/analysis.py` figures + `summary.md`.

## Rules
- Every joule spent inside a session (training, validation, probes) counts against the budget. Test accuracy is computed after the budget closes. Keep it that way: it is what makes comparisons fair.
- Never present estimated energy (`sources.estimated == true`) as measured.
- Keep the code CPU-runnable; tests must not need a GPU or a download.
- New strategies need a test in `tests/test_carbonml.py` (the parametrised budget test covers registered strategies automatically).
- Plots: fixed colour per strategy (analysis.PALETTE order), one y-axis per chart.
- Commits: author is the user only. Never add Co-Authored-By, Claude-Session or any Claude/AI attribution lines to commit messages or PRs.
