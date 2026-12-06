# Results: cifar10_gpu_v2

Hardware: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` on `cuda`, torch 2.14.1+cu130

> **Energy sources:** GPU `nvml_power_integration`, all measured (GPU only; CPU, RAM and the rest of the machine are not counted).

GPU cross-check (energy counter / power sensor): median 2.07, range 2.00-2.30 over 64 runs.

> **Note:** the NVML energy counter disagrees with the power sensor by more than 25% (all 64 flagged runs). These runs budgeted on the **power sensor** (`gpu_method: power`), so their energy numbers are not affected; the counter on this GPU is unreliable.

## Accuracy and resources per budget

| strategy | budget | test acc | ± std | 95% CI | energy used | active energy (idle W) | GPU / CPU | budget used | time s | GPU util % | GPU mem MB | RSS MB | gCO2e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| budget_lr | 8.00 kJ | 76.70% | 0.35 | 76.46-76.95 | 7.98 kJ | not recorded | GPU only | 100% | 132 | 95 | 998 | 230 | 1.05 |
| carbon_opt | 8.00 kJ | 78.81% | 0.13 | 78.72-78.90 | 8.00 kJ | not recorded | GPU only | 100% | 135 | 95 | 1330 | 597 | 1.05 |
| carbon_opt_anneal | 8.00 kJ | 77.78% | 0.35 | 77.53-78.03 | 7.99 kJ | not recorded | GPU only | 100% | 135 | 94 | 1710 | 1790 | 1.05 |
| carbon_opt_lc | 8.00 kJ | 78.70% | 0.35 | 78.46-78.95 | 7.99 kJ | not recorded | GPU only | 100% | 142 | 89 | 1458 | 1952 | 1.05 |
| green_stop | 8.00 kJ | 77.64% | 0.55 | 77.25-78.03 | 7.98 kJ | not recorded | GPU only | 100% | 131 | 96 | 1020 | 244 | 1.05 |
| progressive | 8.00 kJ | 82.86% | 0.62 | 82.42-83.30 | 7.96 kJ | not recorded | GPU only | 100% | 152 | 75 | 1020 | 292 | 1.05 |
| static | 8.00 kJ | 71.69% | 0.08 | 71.63-71.75 | 7.98 kJ | not recorded | GPU only | 100% | 132 | 95 | 998 | 364 | 1.05 |
| static_e20 | 8.00 kJ | 70.63% | 1.46 | 69.60-71.66 | 7.98 kJ | not recorded | GPU only | 100% | 133 | 95 | 998 | 1625 | 1.05 |
| budget_lr | 16.00 kJ | 83.69% | 0.89 | 83.06-84.32 | 15.98 kJ | not recorded | GPU only | 100% | 263 | 96 | 1330 | 272 | 2.11 |
| carbon_opt | 16.00 kJ | 83.03% | 0.55 | 82.64-83.42 | 15.99 kJ | not recorded | GPU only | 100% | 278 | 92 | 1330 | 228 | 2.11 |
| carbon_opt_anneal | 16.00 kJ | 82.16% | 0.37 | 81.90-82.42 | 16.00 kJ | not recorded | GPU only | 100% | 272 | 93 | 1710 | 362 | 2.11 |
| carbon_opt_lc | 16.00 kJ | 83.19% | 0.01 | 83.19-83.20 | 15.99 kJ | not recorded | GPU only | 100% | 276 | 93 | 1458 | 340 | 2.11 |
| green_stop | 16.00 kJ | 83.38% | 0.49 | 83.04-83.73 | 15.98 kJ | not recorded | GPU only | 100% | 255 | 96 | 1330 | 227 | 2.11 |
| progressive | 16.00 kJ | 87.58% | 0.07 | 87.53-87.63 | 15.97 kJ | not recorded | GPU only | 100% | 273 | 90 | 1330 | 228 | 2.11 |
| static | 16.00 kJ | 76.61% | 2.09 | 75.14-78.09 | 15.98 kJ | not recorded | GPU only | 100% | 263 | 96 | 1330 | 272 | 2.11 |
| static_e20 | 16.00 kJ | 78.75% | 0.59 | 78.33-79.16 | 15.98 kJ | not recorded | GPU only | 100% | 263 | 96 | 1330 | 286 | 2.11 |
| budget_lr | 32.00 kJ | 87.62% | 0.34 | 87.38-87.86 | 31.98 kJ | not recorded | GPU only | 100% | 530 | 96 | 1337 | 226 | 4.22 |
| carbon_opt | 32.00 kJ | 85.11% | 0.16 | 84.99-85.22 | 31.99 kJ | not recorded | GPU only | 100% | 542 | 96 | 1330 | 237 | 4.22 |
| carbon_opt_anneal | 32.00 kJ | 84.59% | 0.04 | 84.57-84.62 | 31.99 kJ | not recorded | GPU only | 100% | 544 | 93 | 1710 | 312 | 4.22 |
| carbon_opt_lc | 32.00 kJ | 86.08% | 0.08 | 86.03-86.14 | 31.99 kJ | not recorded | GPU only | 100% | 549 | 93 | 1455 | 313 | 4.22 |
| green_stop | 32.00 kJ | 87.17% | 0.73 | 86.65-87.68 | 28.35 kJ | not recorded | GPU only | 89% | 470 | 96 | 1330 | 235 | 3.74 |
| progressive | 32.00 kJ | 90.08% | 0.12 | 90.00-90.17 | 31.97 kJ | not recorded | GPU only | 100% | 564 | 87 | 1333 | 233 | 4.22 |
| static | 32.00 kJ | 82.28% | 2.14 | 80.77-83.79 | 31.98 kJ | not recorded | GPU only | 100% | 533 | 96 | 1330 | 219 | 4.22 |
| static_e20 | 32.00 kJ | 85.78% | 0.18 | 85.66-85.91 | 31.98 kJ | not recorded | GPU only | 100% | 534 | 95 | 1330 | 228 | 4.22 |
| budget_lr | 64.00 kJ | 90.05% | 0.02 | 90.04-90.07 | 63.98 kJ | not recorded | GPU only | 100% | 1072 | 95 | 1330 | 227 | 8.44 |
| carbon_opt | 64.00 kJ | 86.36% | 0.13 | 86.26-86.45 | 63.99 kJ | not recorded | GPU only | 100% | 1085 | 96 | 1833 | 248 | 8.44 |
| carbon_opt_anneal | 64.00 kJ | 86.72% | 0.88 | 86.10-87.34 | 63.99 kJ | not recorded | GPU only | 100% | 1110 | 94 | 2210 | 386 | 8.44 |
| carbon_opt_lc | 64.00 kJ | 86.45% | 0.16 | 86.34-86.57 | 64.00 kJ | not recorded | GPU only | 100% | 1103 | 94 | 1452 | 390 | 8.44 |
| green_stop | 64.00 kJ | 89.68% | 0.34 | 89.44-89.92 | 59.01 kJ | not recorded | GPU only | 92% | 991 | 95 | 1330 | 236 | 7.79 |
| progressive | 64.00 kJ | 91.60% | 0.07 | 91.55-91.65 | 63.97 kJ | not recorded | GPU only | 100% | 1238 | 73 | 1330 | 233 | 8.44 |
| static | 64.00 kJ | 89.85% | 0.09 | 89.79-89.92 | 63.98 kJ | not recorded | GPU only | 100% | 1072 | 95 | 1330 | 214 | 8.44 |
| static_e20 | 64.00 kJ | 89.06% | 0.12 | 88.98-89.15 | 49.31 kJ | not recorded | GPU only | 77% | 820 | 96 | 1330 | 296 | 6.51 |

95% CI: percentile bootstrap over seeds (10,000 resamples). With only 2 seeds per cell these intervals are not reliable: each is just the range of the two seeds, which understates the real uncertainty (a t-interval with 1 degree of freedom would be about 13x wider). Read them as seed spread, not as significance.

Active energy: idle baseline not recorded for these runs (enable with `energy: {idle_baseline: true}`). Budgets are on gross energy.

## Energy to match `static_e20` (within 0.5 pp of its best accuracy)

| strategy | target acc | energy to target | saving vs reference | 95% CI (bootstrap) |
|---|---|---|---|---|
| budget_lr | 88.56% | 63.98 kJ | -30% | -30% to -30% |
| carbon_opt | 88.56% | not reached | - | - |
| carbon_opt_anneal | 88.56% | not reached | - | - |
| carbon_opt_lc | 88.56% | not reached | - | - |
| green_stop | 88.56% | 59.01 kJ | -20% | -30% to -9% |
| progressive | 88.56% | 31.97 kJ | 35% | 35% to 35% |
| static | 88.56% | 63.98 kJ | -30% | -30% to -30% |
| static_e20 | 88.56% | 49.31 kJ | 0% | 0% to 0% |

The CI resamples seeds within every (strategy, budget) cell, so the target and the reference's energy move too. Only the measured budgets are candidates, so the energy to target is coarse: a zero-width interval means the same budget reached the target in every resample, not that the saving is known exactly. The same 2-seed caveat applies.

## Configs chosen by the search strategies

- carbon_opt - 8 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt - 8 kJ s1: `cnnx1/bs128/fp32/data1`
- carbon_opt - 16 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt - 16 kJ s1: `cnnx1/bs128/fp32/data1`
- carbon_opt - 32 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt - 32 kJ s1: `cnnx1/bs128/fp32/data1`
- carbon_opt - 64 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt - 64 kJ s1: `cnnx1/bs128/fp32/data1`

- carbon_opt_anneal - 8 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt_anneal - 8 kJ s1: `cnnx1/bs128/fp32/data1`
- carbon_opt_anneal - 16 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt_anneal - 16 kJ s1: `cnnx1/bs128/fp32/data1`
- carbon_opt_anneal - 32 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt_anneal - 32 kJ s1: `cnnx1/bs128/fp32/data1`
- carbon_opt_anneal - 64 kJ s0: `resnet8x1/bs128/fp32/data1`
- carbon_opt_anneal - 64 kJ s1: `cnnx1/bs128/fp32/data1`

- carbon_opt_lc - 8 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt_lc - 8 kJ s1: `cnnx1/bs128/fp32/data1`
- carbon_opt_lc - 16 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt_lc - 16 kJ s1: `cnnx1/bs128/fp32/data1`
- carbon_opt_lc - 32 kJ s0: `resnet8x1/bs128/fp32/data1`
- carbon_opt_lc - 32 kJ s1: `resnet8x1/bs128/fp32/data1`
- carbon_opt_lc - 64 kJ s0: `cnnx1/bs128/fp32/data1`
- carbon_opt_lc - 64 kJ s1: `cnnx1/bs128/fp32/data1`

## Figures

![accuracy_vs_budget](../figures/accuracy_vs_budget.png)
![accuracy_vs_energy](../figures/accuracy_vs_energy.png)
![budget_used](../figures/budget_used.png)
![config_energy_profile](../figures/config_energy_profile.png)
![learning_curves](../figures/learning_curves.png)
