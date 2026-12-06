# Research roadmap

Ideas for turning CarbonML from a solid portfolio project into a research contribution, roughly in order.

1. **Real results.** Run `configs/cifar10_gpu.yaml` (3 seeds) on one GPU. Report the
   energy-to-match-baseline table with confidence intervals. Repeat on a second
   device (e.g. Colab T4 vs a local GPU, or GPU vs CPU) to test whether the best
   strategy depends on hardware.
2. **Architecture search under a joule budget: what we learned.** Three successive-
   halving variants were tried on CIFAR-10 (v2, 2 seeds, 8-64 kJ): plain `carbon_opt`,
   learning-curve extrapolation (`carbon_opt_lc`) and annealed probes with a protected
   base architecture (`carbon_opt_anneal`). All three picked the small CNN in 21 of 24
   runs and finished last at 64 kJ (86.4-86.7 % vs 91.6 % for `progressive`). Short
   probes favour fast starters; extrapolating 2-3 noisy points and annealing probes
   did not change that, and protecting ResNet-20 cost energy without winning. Next ideas:
   - **Search only over cheap knobs on top of `progressive`** (precision, batch size,
     resolution schedule) instead of architectures, so exploration does not discard
     the schedule that already works.
   - **Pick the architecture without spending budget:** zero-cost proxies, or energy
     and accuracy profiles from earlier runs (the `config_energy_profile` data).
   - **Budget-proportional probes:** scale `explore_frac` (and probe length) with the
     budget so large budgets get probes long enough to rank slow starters fairly.
3. **Bayesian optimisation over configs** with energy as the cost (cost-aware BO /
   expected improvement per joule), warm-started from the energy profile table.
4. **GPU power capping as a knob** (Zeus-style): sweep `gpu_power_limit_w` and learn
   the energy/time trade-off per model. Needs admin rights on the GPU.
5. **Data-side efficiency:** coreset selection / data pruning by EL2N or forgetting
   scores; curriculum by example difficulty; compare to `data_fraction` subsampling.
6. **Carbon-aware scheduling:** use a time-varying grid carbon-intensity trace
   (e.g. Electricity Maps exports) and shift energy-heavy phases to low-carbon hours.
   The budget becomes gCO2e, not joules.
7. **More tasks:** CIFAR-100, Tiny-ImageNet, a small text classifier (fine-tuning
   DistilBERT) to show the method is not CIFAR-specific.
8. **Write-up:** 4-6 page workshop-style paper (e.g. for a Green AI / efficient ML
   workshop) with method, setup, results, limitations of energy measurement.
