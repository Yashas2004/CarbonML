# Research roadmap

Ideas for turning CarbonML from a solid portfolio project into a research contribution, roughly in order.

1. **Real results.** Run `configs/cifar10_gpu.yaml` (3 seeds) on one GPU. Report the
   energy-to-match-baseline table with confidence intervals. Repeat on a second
   device (e.g. Colab T4 vs a local GPU, or GPU vs CPU) to test whether the best
   strategy depends on hardware.
2. **Learning-curve-aware carbon_opt.** Rank candidates by *extrapolated accuracy
   at the full budget* (fit the power law on each candidate's probe curve) instead
   of accuracy after the probe. Should fix successive halving's bias toward
   fast-starting small models. Compare with plain SH and with Hyperband brackets.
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
