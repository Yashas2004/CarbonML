# CarbonML ⚡🌱

**What's the best model you can train with a fixed amount of energy?**

Most training pipelines optimise for accuracy, wall-clock time or GPU utilisation.
CarbonML makes **energy (joules)** the budget instead. You give it a budget, it
measures energy live while training, and its strategies decide the architecture,
batch size, precision, input resolution, dataset fraction, training length and
hardware settings to get the best model before the budget runs out.

> **Research question:** can *adaptive* training strategies reach the same model
> quality as standard training while using significantly less energy?

Runs on a laptop CPU, a Mac (MPS), Google Colab or a single NVIDIA GPU.

---

## Highlights

- **Live energy metering.** NVIDIA GPUs through NVML's hardware energy counter
  (or power integration on older GPUs), CPUs through Intel/AMD RAPL, and a
  clearly labelled utilisation × TDP estimate when no counter is readable.
- **Hard energy budgets.** Training stops when the budget is spent. Validation
  passes and the optimizer's exploration count against the budget too.
- **Five strategies** behind one interface: two baselines and three adaptive methods.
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

Knobs the optimizer can turn (`TrainConfig`): `arch` (`cnn`, `resnet8/14/20/32`,
`mobilenet`), `width`, `batch_size`, `precision` (`fp32`/`fp16`/`bf16`),
`resolution`, `data_fraction`, `epochs`, `schedule`, `cpu_threads`,
`channels_last`, `compile`. Optional hardware knob: `gpu_power_limit_w` (needs admin rights).

## Quickstart

```bash
git clone https://github.com/Yashas2004/carbonml.git && cd carbonml
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[gpu,dev]"     # on a Mac or CPU-only machine: pip install -e ".[dev]"
# Windows + NVIDIA: plain pip installs CPU-only PyTorch. Install the CUDA build first, e.g.
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
# then check: python -c "import torch; print(torch.cuda.is_available())"   -> True

carbonml meter                          # which energy backends work on this machine?
pytest -q                               # 17 tests, ~10 s on CPU
carbonml run configs/smoke.yaml         # whole pipeline on synthetic data, ~1 min on CPU
```

Real experiments (CIFAR-10 downloads automatically to `./data`):

```bash
carbonml run configs/cifar10_gpu.yaml   # single GPU / Colab: main experiment, 3 seeds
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
energy needed to come within 0.5 percentage points of the `static` baseline's
best accuracy**, and the percentage saved.

## Results

CIFAR-10, ResNet-20 base config, config [`configs/cifar10_gpu_trim.yaml`](configs/cifar10_gpu_trim.yaml).

**Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU, Intel Raptor Lake laptop CPU
(10 threads), Windows 11, PyTorch 2.14.1 + CUDA 13.0. One epoch of the base config
cost about 3.0 kJ and 41 s, so the budgets of 3, 6, 12 and 24 epochs are
9.0, 18.1, 36.1 and 72.2 kJ.

> **Read with care:** this is a **single seed** (no error bars) and a trimmed
> grid (budgets up to 24 epochs instead of 36, 1 seed instead of 3) to fit about
> 2.5 h on a laptop GPU. **Energy is partly estimated:** GPU energy (74 % of
> the total) is measured with NVML's hardware counter; CPU energy (26 %) is
> the utilisation × TDP estimate, because Windows exposes no RAPL counter.
> Every run is therefore tagged `estimated`.

![Test accuracy vs energy budget](docs/figures/accuracy_vs_budget.png)

![Validation accuracy vs energy spent, 72 kJ budget](docs/figures/learning_curves.png)

**Energy to match `static`** (within 0.5 pp of static's best test accuracy, 88.62 % at 72 kJ).
Only the four budget points are checked, so "energy to target" is the smallest
*budget* at which a strategy reached the target, not the exact crossing point.

| strategy | target acc | energy to target | saving vs static |
|---|---|---|---|
| progressive | 88.12 % | 36.2 kJ | **50 %** |
| budget_lr | 88.12 % | 72.3 kJ | 0 % |
| green_stop | 88.12 % | 72.2 kJ | 0 % |
| carbon_opt | 88.12 % | not reached (88.11 % at 72 kJ) | – |
| static | 88.12 % | 72.3 kJ | 0 % (reference) |

What these results show:

- **`progressive` was the clear winner.** It had the best test accuracy at every
  budget: 82.6 / 86.8 / 90.0 / 91.2 % against static's 71.8 / 76.8 / 83.0 / 88.6 %.
  It reached static's 72 kJ accuracy with half the energy (90.0 % at 36 kJ). Its
  lead is 1.7 pp or more at every budget, which is likely larger than seed-to-seed
  noise, but that has not been tested with more seeds.
- **The advantage shrinks as the budget grows.** Every adaptive strategy beats
  static by 3–11 pp at the 9 and 18 kJ budgets. At 72 kJ, `budget_lr` and
  `green_stop` are only about 1 pp ahead, within plausible single-seed noise,
  and on the coarse budget grid they show **no measurable energy saving**. The
  static baseline plans 30 epochs, so every budget here (≤ 24 epochs) cuts it
  off mid-schedule. That handicaps static, and the gap would probably narrow
  further with the omitted 36-epoch budget.
- **`carbon_opt` did not help at larger budgets.** At 72 kJ it was the only
  strategy below static (88.1 % vs 88.6 %). Its equal-energy probes favour models that
  learn fast early, so it chose the small CNN at 9–36 kJ and ResNet-8 at 72 kJ,
  never ResNet-20 or ResNet-32. It was second best at 9 kJ, where a small, fast
  model is the right call. See [successive-halving bias](#measurement-notes-and-limitations).
- **`green_stop` stopped early only once.** At 36 kJ it used 88 % of the budget
  for 86.6 %, about level with `budget_lr` (86.7 %), so that run saved about
  4.4 kJ at no accuracy cost. At the other budgets it spent everything.

Full per-run table, including GPU utilisation, memory and gCO₂e, is in
`results/cifar10_gpu_trim/summary.md` after running the config.

Energy per training sample of every candidate `carbon_opt` profiled (GPU
energy measured, CPU energy estimated; from short probes, so treat small
differences as noise). Cheaper per sample is not the same as better per joule:
the cheapest configs learn fastest early but plateau lower (see
*Successive-halving bias* under [Measurement notes](#measurement-notes-and-limitations)).

![Energy per training sample of carbon_opt's candidate configs](docs/figures/config_energy_profile.png)

## Measurement notes and limitations

- **What is measured.** GPU energy is the whole board (NVML). CPU energy is the
  whole package (RAPL), so other processes on the machine are included. Close
  other heavy programs while running experiments. DRAM, fans and PSU losses are not counted.
- **GPU cross-check.** Every run records two GPU totals: NVML's energy counter
  and the integrated power sensor. `summary.md` reports their ratio and warns
  when they disagree by more than 25 %. Some laptop GPUs have an energy counter
  that intermittently reads ~2x; there, set `energy: {gpu_method: power}`.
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
  Learning-curve-aware ranking is on the roadmap.

## Project layout

```
carbonml/
  energy.py       EnergyMeter (NVML / RAPL / estimate), GPU power-limit knob
  data.py         CIFAR-10 + synthetic data held on the device, on-device augmentation
  models.py       CNN, CIFAR ResNets, tiny MobileNet; width multiplier; FLOP counter
  trainer.py      TrainConfig, BudgetSession (budget-aware training loop, AMP, LR schedules)
  strategies.py   static, budget_lr, progressive, green_stop, carbon_opt
  runner.py       experiment grid, calibration, resumable JSONL logging
  analysis.py     figures + summary.md
  cli.py          `carbonml run | plot | calibrate | meter`
configs/          smoke, cifar10_cpu, cifar10_gpu
tests/            pytest suite (CPU, synthetic data)
docs/             roadmap and Claude Code prompts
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
