# Training Under a Joule Budget: Progressive Resizing Beats Architecture Search on a Laptop GPU

**Yashas R** · GitHub: [Yashas2004](https://github.com/Yashas2004) · Code: <https://github.com/Yashas2004/CarbonML>

*Workshop-style draft. All numbers are from [`results/cifar10_gpu_v2_summary.md`](results/cifar10_gpu_v2_summary.md) (64 runs).*

---

## Abstract

We ask which training strategy gives the best model when the budget is a fixed amount of
energy, in joules, instead of epochs or wall-clock time. CarbonML measures GPU energy live
during training and stops each run when its budget is spent, counting validation and any
exploration against the budget. On CIFAR-10 with a laptop RTX 3050, 2 seeds and budgets of
8–64 kJ of measured GPU energy, we compare seven strategies across 64 runs. Progressive
resizing reaches 90.08 % test accuracy at 32 kJ, matching the best baseline at 64 kJ
(90.05 %), and needs 35 % less energy than a well-tuned fixed schedule to reach that
schedule's accuracy. Fitting the learning-rate schedule to the budget is worth 2–3.5 points
at mid-size budgets. Energy-sliced architecture search, in three variants, did not pay off:
it picked a small CNN in 21 of 24 runs and finished last at 64 kJ.

## 1 Introduction

Training cost is usually reported as GPU-hours or FLOPs, and model quality as accuracy at
convergence. The Green AI agenda [Schwartz et al. 2020; Strubell et al. 2019] argues that
efficiency should be reported next to accuracy, and that energy is the quantity that
matters for cost and emissions [Henderson et al. 2020]. Energy is not the same as time or
FLOPs: utilisation, precision, batch size and input resolution all change joules per
useful update.

We study a simple, practical question: **given a fixed energy budget, what is the best
model you can train?** The budget is enforced on measured energy, and everything spent
inside the budget counts, including validation passes and the exploration a search method
performs. Test accuracy is computed only after the budget closes.

Contributions:

- **A small, open framework (CarbonML)** that meters GPU/CPU energy in a background
  thread, enforces a hard joule budget on training, and runs grids of budgets × strategies
  × seeds reproducibly, with a cross-check between two GPU energy sources.
- **A measured comparison of seven strategies** on CIFAR-10 (64 runs, all GPU energy
  measured, none estimated). Progressive resizing matches the baselines' 64 kJ accuracy
  with half the energy, and budget-aware LR schedules clearly beat truncated ones.
- **A negative result for energy-sliced architecture search** at these budgets, with
  three variants (plain successive halving, learning-curve extrapolation, annealed probes)
  and an analysis of why they fail.

## 2 Related work

**Green AI and energy reporting.** Schwartz et al. [2020] make the case for reporting
efficiency alongside accuracy; Strubell et al. [2019] quantify the energy and carbon cost
of NLP training; Henderson et al. [2020] propose systematic energy and carbon reporting.
We follow their recommendation to measure rather than estimate and to state exactly what is
measured.

**Budgeted training.** Li, Yumer and Ramanan [2020] show that under a fixed iteration
budget, a learning-rate schedule that decays to zero at the end of the budget beats
truncating a standard schedule. Our `budget_lr` strategy is the energy version of this idea.

**GPU energy optimisation.** Zeus [You, Chung and Chowdhury 2023] tunes batch size and GPU
power limit to trade time for energy. CarbonML supports a power-limit knob but does not use
it in these experiments.

**Multi-fidelity search and learning curves.** Hyperband and successive halving
[Li et al. 2018] allocate a resource to many configurations and keep the best;
we use energy as the resource. Domhan et al. [2015] extrapolate learning curves to stop
poor configurations early, which motivates our `green_stop` and `carbon_opt_lc` strategies.

**Progressive learning.** EfficientNetV2 [Tan and Le 2021] trains on small images first and
increases resolution over time; our `progressive` strategy applies this under an energy budget.

## 3 Method

### 3.1 Live energy metering

An `EnergyMeter` samples energy every 100 ms in a background thread. GPU energy comes from
NVML, either from the hardware energy counter or by integrating the board power sensor
(`gpu_method: counter | power`). CPU energy comes from Intel/AMD RAPL where readable;
otherwise a utilisation × TDP estimate is used and the run is flagged `estimated`. Between
samples the meter extrapolates at the last measured power, so reading the current total is cheap.

**Cross-check.** Every run records both GPU totals: the NVML energy counter and the
integrated power sensor. The summary reports their ratio and warns when they disagree by
more than 25 %. On our laptop GPU the counter read 2.07x the power sensor (median; range
2.00–2.30, all 64 runs flagged). We therefore budget on the power sensor (Section 7).

### 3.2 Budget sessions

A `BudgetSession` owns one meter and one budget. Strategies act only through it:
`new_run`, `train`, `evaluate` and `reconfigure` (batch size, precision, resolution).
Training stops predictively: the session tracks joules per step and stops when the next
few steps would no longer fit. **Every joule spent inside the session counts**, including
validation passes, micro-benchmarks and search probes. A validation pass whose measured
cost does not fit is skipped. Test accuracy is measured after the budget closes, so all
strategies are judged on the same held-out data at no budget cost.

### 3.3 Strategies

All strategies start from the same base config (Section 4).

| strategy | idea |
|---|---|
| `static` | Fixed config, cosine LR over 30 planned epochs. Budget-unaware: cut off mid-schedule or finishes early. |
| `static_e20` | As `static`, but 20 planned epochs. A stronger fixed-schedule baseline. |
| `budget_lr` | Same config; LR decays linearly to zero exactly when the energy budget runs out. |
| `progressive` | Budget-aware LR plus progressive resizing and batch growth: 16 px at half batch for the first 35 % of the budget, 24 px to 70 %, then 32 px at double batch. |
| `green_stop` | Budget-aware LR; after 30 % of the budget fits a power law `acc(E) = a − b·E^(−c)` to validation points. If the predicted remaining gain is below 1 point, it anneals briefly and stops, leaving energy unspent. |
| `carbon_opt` | Successive halving (η = 2) with equal *energy* slices per candidate, using 25 % of the budget; survivors resume their training. Candidates are micro-benchmarked first and trimmed to those that fit. The winner gets the remaining budget with a budget-aware LR. |
| `carbon_opt_lc` | As `carbon_opt`, but ranks by accuracy extrapolated to the full budget from a power-law fit of each candidate's probe curve (1000-image probe evaluations). |
| `carbon_opt_anneal` | As `carbon_opt`, but each probe slice anneals the LR to zero (warm restarts) and is scored on the annealed model. The base architecture is protected from elimination in round 0. |

The search space for all `carbon_opt` variants is 10 candidates: a small CNN, ResNet-8,
ResNet-20, ResNet-20 at half width, ResNet-32, a small MobileNet, and four fp16 variants of
ResNet-20/32 (batch 256, or 24 px input).

## 4 Setup

- **Hardware:** one NVIDIA GeForce RTX 3050 6GB Laptop GPU, PyTorch 2.14.1 (CUDA 13.0).
- **Data:** CIFAR-10, 5000 training images held out for validation; standard test set.
- **Base config:** ResNet-20, batch 128, fp32, SGD with peak LR 0.1, channels-last.
- **Budgets:** 8, 16, 32 and 64 kJ of **GPU energy only**, measured by integrating NVML's
  power sensor. CPU, RAM and the rest of the machine are not counted.
- **Seeds:** 2 per (strategy, budget); 8 strategies × 4 budgets × 2 seeds = 64 runs.
  We report mean ± std over the two seeds.

## 5 Results

**Table 1. Test accuracy (%), mean ± std over 2 seeds.**

| strategy | 8 kJ | 16 kJ | 32 kJ | 64 kJ |
|---|---|---|---|---|
| static | 71.69 ± 0.08 | 76.61 ± 2.09 | 82.28 ± 2.14 | 89.85 ± 0.09 |
| static_e20 | 70.63 ± 1.46 | 78.75 ± 0.59 | 85.78 ± 0.18 | 89.06 ± 0.12 |
| budget_lr | 76.70 ± 0.35 | 83.69 ± 0.89 | 87.62 ± 0.34 | 90.05 ± 0.02 |
| progressive | **82.86 ± 0.62** | **87.58 ± 0.07** | **90.08 ± 0.12** | **91.60 ± 0.07** |
| green_stop | 77.64 ± 0.55 | 83.38 ± 0.49 | 87.17 ± 0.73 | 89.68 ± 0.34 |
| carbon_opt | 78.81 ± 0.13 | 83.03 ± 0.55 | 85.11 ± 0.16 | 86.36 ± 0.13 |
| carbon_opt_lc | 78.70 ± 0.35 | 83.19 ± 0.01 | 86.08 ± 0.08 | 86.45 ± 0.16 |
| carbon_opt_anneal | 77.78 ± 0.35 | 82.16 ± 0.37 | 84.59 ± 0.04 | 86.72 ± 0.88 |

![Test accuracy vs energy budget](figures/accuracy_vs_budget.png)

*Figure 1. Test accuracy vs energy budget (log scale); bands show ± std over seeds.*

**Progressive resizing wins at every budget.** It leads the next-best strategy by 4.05,
3.89, 2.46 and 1.55 points at 8, 16, 32 and 64 kJ, with a seed-to-seed std of at most
0.62. At 32 kJ it reaches 90.08 %, matching `budget_lr` at 64 kJ (90.05 %) and exceeding
`static` (89.85 %) and `static_e20` (89.06 %) at 64 kJ.

**Budget-aware schedules matter.** `static_e20` finishes its 20-epoch schedule inside the
budget at 64 kJ and beats the truncated 30-epoch `static` by 2.14 points at 16 kJ and 3.50
points at 32 kJ. `budget_lr`, which always ends its schedule exactly at the budget, is ahead
of both at every budget below 64 kJ. At 64 kJ, `static` completes enough of its schedule
to come within 0.2 points of `budget_lr`. `static` is also unstable between seeds at
16–32 kJ (std 2.09 and 2.14), when it is cut off mid-schedule.

**Early stopping trades a little accuracy for energy.** `green_stop` stops at 89 % of the
budget at 32 kJ (28.35 kJ used) and 92 % at 64 kJ (59.01 kJ used), and ends 0.45 and 0.37
points below `budget_lr`. `static_e20` uses 77 % of the 64 kJ budget (49.31 kJ) because its
schedule ends early. All other runs use 100 % of their budget (Figure 2).

![Share of the budget each strategy spends](figures/budget_used.png)

*Figure 2. Fraction of each budget actually spent.*

**Table 2. Energy to come within 0.5 points of `static_e20`'s best accuracy (target 88.56 %).**
Only the four budgets are evaluated, so this is the energy used at the smallest budget where a
strategy reached the target, not an exact crossing point.

| strategy | energy to target | saving vs static_e20 |
|---|---|---|
| progressive | 31.97 kJ | **35 %** |
| static_e20 | 49.31 kJ | 0 % (reference) |
| green_stop | 59.01 kJ | −20 % |
| budget_lr | 63.98 kJ | −30 % |
| static | 63.98 kJ | −30 % |
| carbon_opt, carbon_opt_lc, carbon_opt_anneal | not reached | – |

![Validation accuracy vs energy spent, 64 kJ budget](figures/learning_curves.png)

*Figure 3. Validation accuracy vs joules spent, 64 kJ budget, seed 0.*

## 6 Why architecture search lost

The three `carbon_opt` variants search the same 10 candidates with 25 % of the budget.
Table 3 lists the configuration each run trained to the end.

**Table 3. Search strategies: test accuracy (%) and picked config (seed 0, seed 1).**

| strategy | 8 kJ | 16 kJ | 32 kJ | 64 kJ |
|---|---|---|---|---|
| carbon_opt | 78.81 · cnn, cnn | 83.03 · cnn, cnn | 85.11 · cnn, cnn | 86.36 · cnn, cnn |
| carbon_opt_lc | 78.70 · cnn, cnn | 83.19 · cnn, cnn | 86.08 · **resnet8, resnet8** | 86.45 · cnn, cnn |
| carbon_opt_anneal | 77.78 · cnn, cnn | 82.16 · cnn, cnn | 84.59 · cnn, cnn | 86.72 · **resnet8**, cnn |

The search picked the small CNN in 21 of 24 runs. At 8 kJ the CNN is a reasonable choice:
the search variants beat both fixed-schedule baselines and `budget_lr` there, though not
`progressive`. As the budget grows, the CNN's low ceiling dominates, and at 64 kJ all three
variants are 2.3–2.7 points below even `static_e20`. The only consistent improvement is
`carbon_opt_lc` switching to ResNet-8 at 32 kJ in both seeds (+0.97 points over `carbon_opt`).

We see four reasons:

1. **Short probes reward fast starters.** Each candidate's probe is a small slice of a
   quarter of the budget. Over such a short horizon a small CNN reaches higher accuracy
   than deeper ResNets, which overtake it only later in training.
2. **Extrapolation did not fix it.** In round 0 `carbon_opt_lc` has too few points per
   candidate to fit a learning curve, so it falls back to raw probe accuracy; later fits
   from a handful of noisy points were not reliable enough to reverse the ranking.
3. **Annealed probes did not change the round-0 ranking.** Annealing each slice to zero LR
   removes the penalty of scoring a model mid-schedule, but the CNN still led.
4. **Protecting the base model cost energy.** Keeping ResNet-20 alive through round 0 spent
   exploration energy on a model that never won. This is the most likely reason
   `carbon_opt_anneal` is the weakest variant at 8–32 kJ.

The 64 kJ result for `carbon_opt_anneal` illustrates the fragility of the selection. The two
seeds picked different configs (ResNet-8 and the CNN), giving the largest std in Table 1
(0.88). The final-round probe scores, logged per run in `runs.jsonl`, were within a fraction
of a point of each other in both seeds, so the pick was effectively a coin flip.

## 7 Limitations

- **GPU energy only.** Budgets count the GPU board's energy. CPU, DRAM, fans and power-supply
  losses are not included, so wall-socket energy is higher. Strategies that shift work to
  the CPU (none here do substantially) would be under-charged.
- **One GPU.** All results are from a single RTX 3050 Laptop GPU. Rankings may differ on
  data-centre GPUs, where utilisation and precision behave differently.
- **One dataset and model family.** CIFAR-10 with small ResNets/CNNs only.
- **Two seeds.** Standard deviations from two seeds are rough; small differences
  (e.g. under half a point) should not be read as rankings.
- **Unreliable laptop energy counter.** NVML's hardware energy counter read about 2x the
  power sensor on this GPU in every run. We budget on the integrated power sensor, which
  matches `nvidia-smi`, but we have no external wattmeter to confirm absolute values.
- **Coarse energy-to-target.** Table 2 checks only four budget points.
- **Limited search tuning.** The `carbon_opt` variants use one exploration fraction (25 %),
  one halving rate and one candidate list; other settings might do better.

## 8 Conclusion and future work

Under a measured joule budget on a laptop GPU, the cheapest gains come from *how* a fixed
model is trained, not from *which* model is trained. Progressive resizing with a
budget-aware schedule reached the baselines' 64 kJ accuracy at 32 kJ, and simply ending the
LR schedule at the budget was worth several points at mid-size budgets. Spending a quarter
of the budget on architecture search did not pay off: short probes favour fast-starting small
models, and neither learning-curve extrapolation nor annealed probes changed that.

Future work, from the project roadmap:

- **Search over cheap knobs on top of `progressive`** (precision, batch size, resolution
  schedule) instead of architectures.
- **Choose the architecture without spending budget**, using zero-cost proxies or energy and
  accuracy profiles from earlier runs.
- **Budget-proportional probes:** scale the exploration fraction and probe length with the
  budget so slow starters are ranked fairly.
- Cost-aware Bayesian optimisation with energy as the cost; GPU power capping as a knob;
  data pruning; carbon-aware scheduling against grid carbon intensity; more tasks
  (CIFAR-100, Tiny-ImageNet, a small text model) and a second device.

## References

- Domhan, Springenberg and Hutter. *Speeding up Automatic Hyperparameter Optimization of Deep Neural Networks by Extrapolation of Learning Curves.* IJCAI 2015.
- Henderson et al. *Towards the Systematic Reporting of the Energy and Carbon Footprints of Machine Learning.* JMLR 2020.
- Li, Jamieson, DeSalvo, Rostamizadeh and Talwalkar. *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization.* JMLR 2018.
- Li, Yumer and Ramanan. *Budgeted Training: Rethinking Deep Neural Network Training Under Resource Constraints.* ICLR 2020.
- Schwartz, Dodge, Smith and Etzioni. *Green AI.* Communications of the ACM, 2020.
- Strubell, Ganesh and McCallum. *Energy and Policy Considerations for Deep Learning in NLP.* ACL 2019.
- Tan and Le. *EfficientNetV2: Smaller Models and Faster Training.* ICML 2021.
- You, Chung and Chowdhury. *Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training.* NSDI 2023.
