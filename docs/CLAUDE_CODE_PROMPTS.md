# Claude Code prompts for CarbonML

Paste these into Claude Code, one at a time, from inside the `carbonml` folder.
Each prompt is self-contained. Do them in order the first time.

---

## 1. Set up and verify

```
Set up this repo on my machine. Create a Python virtual environment in .venv,
install the package with `pip install -e ".[dev]"` (add the `gpu` extra if
`nvidia-smi` works here), then run `carbonml meter`, `pytest -q` and
`carbonml run configs/smoke.yaml`. Tell me which energy backends were detected
(NVML / RAPL / estimated), whether all tests passed, and show me the smoke
summary table from results/smoke/summary.md. Fix anything that fails on my OS
without changing the measurement logic, and explain each fix.
```

## 2. Run the main experiment

```
Look at my hardware (GPU model and memory, or CPU cores if there is no GPU) and
pick the right config: configs/cifar10_gpu.yaml for an NVIDIA GPU,
configs/cifar10_cpu.yaml otherwise. If a full run would take more than ~3 hours
here, make a trimmed copy (fewer budgets or seeds) and tell me what you cut.
Start it in the background, logging to results/<name>/log.txt, and check it
periodically. When it finishes, run `carbonml plot` on it and summarise the
results: which strategy wins at each budget, and how much energy each adaptive
strategy needs to match the static baseline.
```

## 3. Put the results into the README

```
Read results/<experiment>/summary.md and the figures in results/<experiment>/figures.
Copy accuracy_vs_budget.png, learning_curves.png and config_energy_profile.png into
docs/figures/ and replace the "Results" placeholder section in README.md with:
the hardware used, the two most informative figures, the
"energy to match static" table, and 3-4 honest bullet points on what the results
show, including where adaptive strategies did NOT help. Do not overstate results;
if energy was estimated rather than measured, say so.
```

## 4. Publish to GitHub

```
Initialise git if needed, make sure results/ and data/ are ignored except the
figures in docs/figures, and create a public GitHub repo named carbonml under my
account Yashas2004 with the description "Energy-aware ML training: the best
model under a fixed energy budget". Push the main branch. Add topics: green-ai,
energy-efficiency, pytorch, machine-learning, sustainability. Show me the URL.
```

## 5. Research improvement: learning-curve-aware optimizer

```
Read docs/ROADMAP.md item 2. In carbonml/strategies.py add a new strategy
`carbon_opt_lc` that works like CarbonOptimizer but ranks candidates by their
predicted accuracy at the full budget: evaluate each candidate a few times
within its probe slice, fit `fit_saturating` on its (energy, val_acc) points and
extrapolate to the energy it would get if chosen. Fall back to raw accuracy when
the fit fails. Add it to the tests and to configs/cifar10_gpu.yaml, run a
trimmed comparison against carbon_opt, and report whether it picks better
configs and whether final accuracy improves.
```

## 6. Research improvement: GPU power capping (NVIDIA only)

```
Add a `power_sweep` experiment: for the static and budget_lr strategies, run
ResNet-20 at GPU power limits of 100%, 80%, 65% and 50% of the default limit
(use carbonml.energy.try_set_gpu_power_limit and restore the default at the end,
even on errors). Record energy, time and accuracy and plot energy vs time with
one point per power limit. If setting the limit fails without admin rights, tell
me the exact command to grant it instead of working around it.
```

## 7. Turn it into a short paper

```
Using README.md, docs/ROADMAP.md and the results in results/, draft a 4-page
workshop-style paper in docs/paper.md: abstract, introduction, related work
(use the references in the README), method (energy metering, budget sessions,
each strategy), experimental setup, results with the figures, limitations of
energy measurement, and future work. Keep every number traceable to summary.md.
```

## 8. Portfolio polish

```
Review this repo as a hiring manager for an ML engineering role would. Suggest
and then make the 5 highest-impact improvements to README.md and the code
(clarity, docs, type hints, a small architecture diagram, badges for tests and
license), keeping all tests green. Then write a 3-line project description I can
put on my resume and LinkedIn.
```
