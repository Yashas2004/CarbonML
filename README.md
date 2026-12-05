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

carbonml meter                          # which energy backends work on this machine?
pytest -q                               # 15 tests, ~10 s on CPU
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

> 🚧 Results for CIFAR-10 on a single GPU will go here: `figures/accuracy_vs_budget.png`,
> `learning_curves.png` and the "energy to match the baseline" table from `summary.md`.

## Measurement notes and limitations

- **What is measured.** GPU energy is the whole board (NVML). CPU energy is the
  whole package (RAPL), so other processes on the machine are included. Close
  other heavy programs while running experiments. DRAM, fans and PSU losses are not counted.
- **Estimated mode.** On machines without readable counters (macOS, Windows,
  most containers, Colab's CPU) CPU energy is `(idle + util × (TDP − idle)) × time`.
  Those runs are marked `estimated` and `summary.md` says so. Use them to compare
  strategies on the same machine, not as absolute numbers.
- **Budget overshoot.** The meter samples every 100 ms and the budget is checked
  every few steps, so runs can overshoot by up to about one sampling interval
  plus one validation pass (usually 1–5 % on short runs, less on long ones).
- **Successive-halving bias.** Equal-energy probes favour configs that learn
  fast early. `explore_frac` controls how much budget exploration may use.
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
