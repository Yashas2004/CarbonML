# CarbonML ⚡🌱

[![tests](https://github.com/Yashas2004/CarbonML/actions/workflows/tests.yml/badge.svg)](https://github.com/Yashas2004/CarbonML/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

**What's the best model you can train with a fixed amount of energy?**

Most training pipelines optimise for accuracy, wall-clock time or GPU utilisation.
CarbonML makes **energy (joules)** the budget instead. You give it a budget, it
measures energy live while training, and its strategies decide the architecture,
batch size, precision, input resolution, dataset fraction, training length and
hardware settings to get the best model before the budget runs out.

> **Research question:** can *adaptive* training strategies reach the same model
> quality as standard training while using significantly less energy?

Runs on a laptop CPU, a Mac (MPS), Google Colab or a single NVIDIA GPU.

> **Key findings** (CIFAR-10, RTX 3050 Laptop GPU, measured GPU energy, 2 seeds; [details](#results))
> - **`progressive` reaches baseline quality with about half the GPU energy:** 90.1 % at
>   32 kJ, vs 89.1–90.1 % for the baselines at 64 kJ.
> - **Fitting the LR schedule to the budget matters:** a 20-epoch schedule that finishes
>   inside the budget (`static_e20`) beats the truncated 30-epoch `static` by 2.1–3.5
>   points at 16–32 kJ.
> - **Spending energy on architecture search did not pay off at these budgets:** all
>   three `carbon_opt` variants finish last at 64 kJ and behind `progressive`,
>   `budget_lr` and `green_stop` at 32 kJ.

**Read the paper:** [docs/paper.md](docs/paper.md)

---

## Highlights

- **Live energy metering.** NVIDIA GPUs through NVML's hardware energy counter
  (or power integration on older GPUs), CPUs through Intel/AMD RAPL, and a
  clearly labelled utilisation × TDP estimate when no counter is readable.
- **Hard energy budgets.** Training stops when the budget is spent. Validation
  passes and the optimizer's exploration count against the budget too.
- **Seven strategies** behind one interface: two baselines and five adaptive methods.
- **Everything is measured:** accuracy, energy (GPU/CPU split), kWh, gCO₂e,
  wall time, GPU utilisation, GPU memory, process RAM, energy per sample and MFLOPs per sample.
- **Reproducible experiments:** YAML configs, several seeds, resumable `runs.jsonl`,
  auto-generated figures and a `summary.md` that answers the research question.

## How it works

```mermaid
flowchart LR
    C[YAML config<br/>budgets x strategies x seeds] --> R[Runner]
    R -->|calibrate J/epoch| B[Energy budgets]
    R --> S[BudgetSession]
    M[EnergyMeter<br/>NVML / RAPL / estimate<br/>background thread] -->|joules so far| S
    S <-->|train / evaluate / reconfigure| ST[Strategy]
    ST --> O[runs.jsonl]
    O --> A[figures + summary.md]
```

A `BudgetSession` owns one meter and one budget. Strategies drive it through a
small API: `new_run(cfg)`, `train(run, epochs=…, energy_cap_j=…)`,
`evaluate(run)` and `reconfigure(run, batch_size=…, precision=…, resolution=…)`.
Final **test** accuracy is measured after the budget closes, so every strategy
is judged on the same held-out data.

## Strategies

| name | type | idea |
|---|---|---|
| `static` | baseline | Standard recipe: fixed config, cosine LR over a planned number of epochs. Ignores the budget, so it is either cut off mid-schedule or stops early. |
| `budget_lr` | baseline | Same config, but the LR decays linearly to zero exactly when the **energy** budget runs out (energy version of *Budgeted Training*, Li et al. 2020). |
| `progressive` | adaptive | Progressive resizing + batch growth: 16 px with small batches first, then 24 px, then 32 px with large batches. Early epochs cost a fraction of the FLOPs. |
| `green_stop` | adaptive | Fits a power-law learning curve `acc(E) = a − b·E^(−c)` as it trains. When the predicted gain from the rest of the budget drops below a tolerance, it runs a short LR anneal and **stops early**, leaving the remaining energy unspent. |
| `carbon_opt` | adaptive | **The optimizer.** Successive halving where every candidate gets an equal *energy* slice (not equal epochs), across architecture, width, batch size, precision, resolution, data fraction and CPU threads. Survivors resume, so no work is thrown away. The winner gets the rest of the budget with a budget-aware LR. Also writes an energy-per-sample profile of every candidate. |
| `carbon_opt_lc` | adaptive | `carbon_opt`, but ranks candidates by accuracy *extrapolated to the full budget* from a power-law fit of each candidate's probe curve (1000-image probe evaluations). |
| `carbon_opt_anneal` | adaptive | `carbon_opt`, but every probe slice anneals the LR linearly to zero (warm restarts) and is scored by the annealed val accuracy. The base architecture is protected: it cannot be eliminated in round 0. |

Knobs the optimizer can turn (`TrainConfig`): `arch` (`cnn`, `resnet8/14/20/32`,
`mobilenet`), `width`, `batch_size`, `precision` (`fp32`/`fp16`/`bf16`),
`resolution`, `data_fraction`, `epochs`, `schedule`, `cpu_threads`,
`channels_last`, `compile`. Optional hardware knob: `gpu_power_limit_w` (needs admin rights).

## Quickstart

```bash
git clone https://github.com/Yashas2004/CarbonML.git && cd CarbonML
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[gpu,dev]"     # on a Mac or CPU-only machine: pip install -e ".[dev]"
# Windows + NVIDIA: plain pip installs CPU-only PyTorch. Install the CUDA build first, e.g.
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
# then check: python -c "import torch; print(torch.cuda.is_available())"   -> True

carbonml meter                          # which energy backends work on this machine?
carbonml meter --idle 10                # idle power for 10 s with the model loaded
pytest -q                               # 31 tests on CPU
carbonml run configs/smoke.yaml         # whole pipeline on synthetic data, ~1 min on CPU
```

Real experiments (CIFAR-10 downloads automatically to `./data`):

```bash
carbonml run configs/cifar10_gpu_v2.yaml  # the Results below: GPU-only energy, 2 seeds (~9 h on an RTX 3050 Laptop)
carbonml run configs/cifar10_gpu.yaml   # single GPU / Colab: 3 seeds, CPU+GPU energy
carbonml run configs/cifar10_cpu.yaml   # CPU-only: smaller models and budgets
carbonml plot results/cifar10_gpu       # rebuild figures + summary.md at any time
```

Runs are appended to `results/<name>/runs.jsonl` as they finish, so an
interrupted experiment resumes where it stopped.

**Colab:** open `notebooks/colab_quickstart.ipynb`, choose *Runtime → Change runtime type → T4 GPU* and run all cells.

### Budgets

Budgets are given either in absolute kilojoules (`budgets_kj: [10, 20, 50]`) or
relative to the measured cost of one epoch of the base config
(`budgets_epochs: [3, 6, 12, 24]`). The relative form makes configs portable
across machines: "a budget of 6 epochs of ResNet-20" means the same thing on a
laptop and on an A100.

## Output

```
results/cifar10_gpu/
├── meta.json            hardware, calibration, config
├── runs.jsonl           one record per (strategy, budget, seed) with curves + events
├── summary.md           tables + headline "energy to match the baseline"
└── figures/
    ├── accuracy_vs_budget.png       test accuracy vs energy budget (mean ± std)
    ├── accuracy_vs_energy.png       every run: accuracy vs energy actually used
    ├── learning_curves.png          validation accuracy vs joules
    ├── budget_used.png              how much of each budget each strategy spends
    └── config_energy_profile.png    mJ per training sample for carbon_opt's candidates
```

The headline table in `summary.md` reports, for each strategy, the **least
energy needed to come within 0.5 percentage points of a reference strategy's
best accuracy**, and the percentage saved. The reference is `static` by default;
choose another with `carbonml plot <dir> --reference static_e20`.

## Results

**Setup.** CIFAR-10, ResNet-20 base config, NVIDIA GeForce RTX 3050 6GB Laptop GPU,
2 seeds, energy budgets of 8, 16, 32 and 64 kJ
([`configs/cifar10_gpu_v2.yaml`](configs/cifar10_gpu_v2.yaml)). Budgets count **GPU
energy only**, measured by integrating NVML's power sensor (`energy: {include_cpu: false,
gpu_method: power}`). CPU, RAM and the rest of the machine are not counted. All 64
runs are fully measured; none are estimated.

**Headline.** `progressive` at **32 kJ** reaches **90.08 ± 0.12 %**. That matches the
best baseline at **64 kJ** (`budget_lr`, 90.05 %) and beats `static` (89.85 %) and
`static_e20` (89.06 %) at 64 kJ: the same quality for half the GPU energy. Against
the strongest fixed-schedule baseline, `progressive` needs **35 % less energy than
`static_e20`** to come within 0.5 points of `static_e20`'s best accuracy (32.0 kJ vs 49.3 kJ).

**Test accuracy (%), mean ± std over 2 seeds**

| strategy | 8 kJ | 16 kJ | 32 kJ | 64 kJ |
|---|---|---|---|---|
| static (30 planned epochs) | 71.69 ± 0.08 | 76.61 ± 2.09 | 82.28 ± 2.14 | 89.85 ± 0.09 |
| static_e20 (20 planned epochs) | 70.63 ± 1.46 | 78.75 ± 0.59 | 85.78 ± 0.18 | 89.06 ± 0.12 |
| budget_lr | 76.70 ± 0.35 | 83.69 ± 0.89 | 87.62 ± 0.34 | 90.05 ± 0.02 |
| progressive | **82.86 ± 0.62** | **87.58 ± 0.07** | **90.08 ± 0.12** | **91.60 ± 0.07** |
| green_stop | 77.64 ± 0.55 | 83.38 ± 0.49 | 87.17 ± 0.73 | 89.68 ± 0.34 |
| carbon_opt | 78.81 ± 0.13 | 83.03 ± 0.55 | 85.11 ± 0.16 | 86.36 ± 0.13 |
| carbon_opt_lc | 78.70 ± 0.35 | 83.19 ± 0.01 | 86.08 ± 0.08 | 86.45 ± 0.16 |
| carbon_opt_anneal | 77.78 ± 0.35 | 82.16 ± 0.37 | 84.59 ± 0.04 | 86.72 ± 0.88 |

Energy used, time, GPU utilisation and memory per run are in the
[full summary table](docs/results/cifar10_gpu_v2_summary.md), generated by
`carbonml run configs/cifar10_gpu_v2.yaml` (about 9 h on this GPU).

![Test accuracy vs energy budget](docs/figures/accuracy_vs_budget.png)

![Validation accuracy vs energy spent, 64 kJ budget](docs/figures/learning_curves.png)

![Share of the budget each strategy spends](docs/figures/budget_used.png)

**Energy to match `static_e20`** (within 0.5 points of its best accuracy, 89.06 %).
Only the four budget points are checked, so this is the energy used at the smallest
budget where a strategy reached the target, not the exact crossing point.

| strategy | target acc | energy to target | saving vs static_e20 |
|---|---|---|---|
| progressive | 88.56 % | 32.0 kJ | **35 %** |
| static_e20 | 88.56 % | 49.3 kJ | 0 % (reference) |
| green_stop | 88.56 % | 59.0 kJ | −20 % |
| budget_lr | 88.56 % | 64.0 kJ | −30 % |
| static | 88.56 % | 64.0 kJ | −30 % |
| carbon_opt | 88.56 % | not reached | – |
| carbon_opt_lc | 88.56 % | not reached | – |
| carbon_opt_anneal | 88.56 % | not reached | – |

What these results show:

- **`progressive` wins at every budget**, ahead of the next-best strategy by 4.1,
  3.9, 2.5 and 1.5 points at 8, 16, 32 and 64 kJ, with seed-to-seed spread of
  0.6 points or less.
- **Fitting the schedule to the budget matters.** `static_e20` plans 20 epochs and
  finishes its learning-rate schedule inside the budget at 64 kJ (using 77 % of it).
  It beats the truncated 30-epoch `static` by 2.1 points at 16 kJ and 3.5 points at
  32 kJ. At 64 kJ, `static` spends the whole budget and ends 0.8 points higher. Note
  that `static` varies a lot between seeds at 16–32 kJ (std about 2.1).
- **`green_stop` trades a little accuracy for energy.** At 32 and 64 kJ it stops at
  89 % and 92 % of the budget (8–11 % less energy), about 0.4 points below `budget_lr`.
- **Architecture search did not work here.** All three `carbon_opt` variants are last
  at 64 kJ and never reach the `static_e20` target; see
  [Why architecture search lost](#why-architecture-search-lost).
- **`budget_lr` is roughly tied with `static` at 64 kJ** (90.05 vs 89.85 %), even
  though it is 5–7 points ahead at 8–32 kJ.

An earlier single-seed run (CPU energy partly estimated, budgets 9–72 kJ) showed the
same ranking.

### Why architecture search lost

Test accuracy (%, mean ± std over 2 seeds) and the config each run picked (seed 0, seed 1).
All variants search the same 10 candidates with 25 % of the budget (`explore_frac: 0.25`).

| strategy | 8 kJ | 16 kJ | 32 kJ | 64 kJ |
|---|---|---|---|---|
| carbon_opt | 78.81 ± 0.13<br>cnn, cnn | 83.03 ± 0.55<br>cnn, cnn | 85.11 ± 0.16<br>cnn, cnn | 86.36 ± 0.13<br>cnn, cnn |
| carbon_opt_lc | 78.70 ± 0.35<br>cnn, cnn | 83.19 ± 0.01<br>cnn, cnn | 86.08 ± 0.08<br>**resnet8, resnet8** | 86.45 ± 0.16<br>cnn, cnn |
| carbon_opt_anneal | 77.78 ± 0.35<br>cnn, cnn | 82.16 ± 0.37<br>cnn, cnn | 84.59 ± 0.04<br>cnn, cnn | 86.72 ± 0.88<br>**resnet8**, cnn |
| progressive (for reference) | 82.86 ± 0.62 | 87.58 ± 0.07 | 90.08 ± 0.12 | 91.60 ± 0.07 |

The search picked the small CNN in 21 of 24 runs. The only consistent gain was
`carbon_opt_lc` choosing ResNet-8 at 32 kJ in both seeds (+1.0 point over `carbon_opt`).

Short equal-energy probes reward models that learn fast early: the CNN led round 0 in
15 of the 16 `_lc`/`_anneal` runs (`carbon_opt` did not log round scores). Extrapolating
the probe curves (`carbon_opt_lc`) didn't fix this: round 0 has too few points to fit, so
it falls back to raw probe accuracy, and later fits from a few noisy points were poorly
calibrated. Annealing each
probe to zero LR (`carbon_opt_anneal`) narrowed the gaps in later rounds but did not change
the round-0 ranking. Protecting ResNet-20 spent exploration energy on a model that never won;
it was 5–15 points behind the leader in round 1 of every run.

The anneal result at 64 kJ is mostly luck: seed 0 picked ResNet-8 by 0.003
(0.782 vs 0.779 for the CNN) and got 87.34 %. Seed 1 picked the CNN by 0.001
(0.758 vs 0.757) and got 86.10 %, hence the ±0.88.

## Measurement notes and limitations

- **What is measured.** GPU energy is the whole board (NVML). CPU energy is the
  whole package (RAPL), so other processes on the machine are included. Close
  other heavy programs while running experiments. DRAM, fans and PSU losses are not counted.
- **GPU cross-check.** Every run records two GPU totals: NVML's energy counter
  and the integrated power sensor. `summary.md` reports their ratio and warns
  when they disagree by more than 25 %. Some laptop GPUs have an energy counter
  that intermittently reads ~2x; there, set `energy: {gpu_method: power}`.
- **Counter vs power sensor on the RTX 3050 Laptop.** On this GPU the NVML energy
  counter read about 2.07x the power sensor (median; range 2.00–2.30) in all 64 runs
  of the v2 experiment. The power sensor matches `nvidia-smi`, so the counter was not
  used: v2 budgets on the integrated power sensor.
- **Idle baseline (optional).** With `energy: {idle_baseline: true}` each run first measures idle
  power for `idle_seconds` (default 10) with the model loaded, outside the budget, and records
  `idle_w` and `active_j` = gross − idle × time next to gross energy. Budgets always stay on gross
  energy. The v2 runs predate this option, so their summary shows it as not recorded.
- **Estimated mode.** On machines without readable counters (macOS, Windows,
  most containers, Colab's CPU) CPU energy is `(idle + util × (TDP − idle)) × time`.
  Those runs are marked `estimated` and `summary.md` says so. Use them to compare
  strategies on the same machine, not as absolute numbers.
- **Budget overshoot.** The stop is predictive: the meter extrapolates energy
  since its last 100 ms sample, and training stops when the next few steps
  (including GPU work already queued) would no longer fit. A validation pass is
  skipped if its measured cost doesn't fit. Runs typically land at 98–100 % of budget.
- **Divergence.** Gradients are clipped (`grad_clip`, default 5). A run whose
  loss goes NaN/inf is stopped, logged as a `diverged` event and scores 0, so
  `carbon_opt` never picks it.
- **Successive-halving bias.** Equal-energy probes favour configs that learn
  fast early. `explore_frac` controls how much budget exploration may use. On small budgets
  `carbon_opt` micro-benchmarks every candidate and keeps only as many (in list
  order, so list them by priority) as can each get `min_probe_epochs` of training.
  Learning-curve extrapolation (`carbon_opt_lc`) and annealed probes
  (`carbon_opt_anneal`) did not remove this bias in our runs.

## Project layout

```
carbonml/
  energy.py       EnergyMeter (NVML / RAPL / estimate), GPU power-limit knob
  data.py         CIFAR-10 + synthetic data held on the device, on-device augmentation
  models.py       CNN, CIFAR ResNets, tiny MobileNet; width multiplier; FLOP counter
  trainer.py      TrainConfig, BudgetSession (budget-aware training loop, AMP, LR schedules)
  strategies.py   static, budget_lr, progressive, green_stop, carbon_opt (+ _lc, _anneal)
  runner.py       experiment grid, calibration, resumable JSONL logging
  analysis.py     figures + summary.md
  cli.py          `carbonml run | plot | calibrate | meter`
configs/          smoke, cifar10_cpu, cifar10_gpu, cifar10_gpu_v2 (README results)
tests/            pytest suite (CPU, synthetic data)
docs/             paper draft, roadmap, figures, results summary, Claude Code prompts
```

## Adding a strategy

```python
from carbonml.strategies import Strategy, register

@register
class MyStrategy(Strategy):
    name = "mine"
    adaptive = True

    def run(self, s):                      # s is a BudgetSession
        self.current = s.new_run(self.base.with_(schedule="linear_budget", precision="bf16"))
        s.train(self.current, energy_cap_j=0.5 * s.budget_j)
        s.reconfigure(self.current, batch_size=256)
        s.train(self.current)              # until the budget is gone
```

Then add `- mine` under `strategies:` in a config.

## Related work

- Schwartz et al., *Green AI*, CACM 2020. The case for reporting efficiency alongside accuracy.
- Strubell et al., *Energy and Policy Considerations for Deep Learning in NLP*, ACL 2019.
- Henderson et al., *Towards the Systematic Reporting of the Energy and Carbon Footprints of Machine Learning*, JMLR 2020.
- Li, Yumer & Ramanan, *Budgeted Training: Rethinking Deep Neural Network Training Under Resource Constraints*, ICLR 2020.
- Li et al., *Hyperband*, JMLR 2018. Successive halving, here with an energy resource.
- You, Chung & Chowdhury, *Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training*, NSDI 2023.
- Domhan et al., *Speeding up Automatic Hyperparameter Optimization by Extrapolation of Learning Curves*, IJCAI 2015.
- Tan & Le, *EfficientNetV2* (progressive learning), ICML 2021.

## License

MIT. Author: **Yashas R** ([GitHub](https://github.com/Yashas2004) · [LinkedIn](https://www.linkedin.com/in/yashas-r-790316308)).
