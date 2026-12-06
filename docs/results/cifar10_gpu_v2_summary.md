# Results: cifar10_gpu_v2

Hardware: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` on `cuda`, torch 2.14.1+cu130

> **Energy sources:** GPU `nvml_power_integration`, all measured (GPU only; CPU, RAM and the rest of the machine are not counted).

GPU cross-check (energy counter / power sensor): median 2.07, range 2.00-2.30 over 64 runs.

> **Note:** the NVML energy counter disagrees with the power sensor by more than 25% (all 64 flagged runs). These runs budgeted on the **power sensor** (`gpu_method: power`), so their energy numbers are not affected; the counter on this GPU is unreliable.

## Accuracy and resources per budget

| strategy | budget | test acc | ± std | energy used | GPU / CPU | budget used | time s | GPU util % | GPU mem MB | RSS MB | gCO2e |
|---|---|---|---|---|---|---|---|---|---|---|---|
| budget_lr | 8.00 kJ | 76.70% | 0.35 | 7.98 kJ | GPU only | 100% | 132 | 95 | 998 | 230 | 1.05 |
| carbon_opt | 8.00 kJ | 78.81% | 0.13 | 8.00 kJ | GPU only | 100% | 135 | 95 | 1330 | 597 | 1.05 |
| carbon_opt_anneal | 8.00 kJ | 77.78% | 0.35 | 7.99 kJ | GPU only | 100% | 135 | 94 | 1710 | 1790 | 1.05 |
| carbon_opt_lc | 8.00 kJ | 78.70% | 0.35 | 7.99 kJ | GPU only | 100% | 142 | 89 | 1458 | 1952 | 1.05 |
| green_stop | 8.00 kJ | 77.64% | 0.55 | 7.98 kJ | GPU only | 100% | 131 | 96 | 1020 | 244 | 1.05 |
| progressive | 8.00 kJ | 82.86% | 0.62 | 7.96 kJ | GPU only | 100% | 152 | 75 | 1020 | 292 | 1.05 |
| static | 8.00 kJ | 71.69% | 0.08 | 7.98 kJ | GPU only | 100% | 132 | 95 | 998 | 364 | 1.05 |
| static_e20 | 8.00 kJ | 70.63% | 1.46 | 7.98 kJ | GPU only | 100% | 133 | 95 | 998 | 1625 | 1.05 |
| budget_lr | 16.00 kJ | 83.69% | 0.89 | 15.98 kJ | GPU only | 100% | 263 | 96 | 1330 | 272 | 2.11 |
| carbon_opt | 16.00 kJ | 83.03% | 0.55 | 15.99 kJ | GPU only | 100% | 278 | 92 | 1330 | 228 | 2.11 |
| carbon_opt_anneal | 16.00 kJ | 82.16% | 0.37 | 16.00 kJ | GPU only | 100% | 272 | 93 | 1710 | 362 | 2.11 |
| carbon_opt_lc | 16.00 kJ | 83.19% | 0.01 | 15.99 kJ | GPU only | 100% | 276 | 93 | 1458 | 340 | 2.11 |
| green_stop | 16.00 kJ | 83.38% | 0.49 | 15.98 kJ | GPU only | 100% | 255 | 96 | 1330 | 227 | 2.11 |
| progressive | 16.00 kJ | 87.58% | 0.07 | 15.97 kJ | GPU only | 100% | 273 | 90 | 1330 | 228 | 2.11 |
| static | 16.00 kJ | 76.61% | 2.09 | 15.98 kJ | GPU only | 100% | 263 | 96 | 1330 | 272 | 2.11 |
| static_e20 | 16.00 kJ | 78.75% | 0.59 | 15.98 kJ | GPU only | 100% | 263 | 96 | 1330 | 286 | 2.11 |
| budget_lr | 32.00 kJ | 87.62% | 0.34 | 31.98 kJ | GPU only | 100% | 530 | 96 | 1337 | 226 | 4.22 |
| carbon_opt | 32.00 kJ | 85.11% | 0.16 | 31.99 kJ | GPU only | 100% | 542 | 96 | 1330 | 237 | 4.22 |
| carbon_opt_anneal | 32.00 kJ | 84.59% | 0.04 | 31.99 kJ | GPU only | 100% | 544 | 93 | 1710 | 312 | 4.22 |
| carbon_opt_lc | 32.00 kJ | 86.08% | 0.08 | 31.99 kJ | GPU only | 100% | 549 | 93 | 1455 | 313 | 4.22 |
| green_stop | 32.00 kJ | 87.17% | 0.73 | 28.35 kJ | GPU only | 89% | 470 | 96 | 1330 | 235 | 3.74 |
| progressive | 32.00 kJ | 90.08% | 0.12 | 31.97 kJ | GPU only | 100% | 564 | 87 | 1333 | 233 | 4.22 |
| static | 32.00 kJ | 82.28% | 2.14 | 31.98 kJ | GPU only | 100% | 533 | 96 | 1330 | 219 | 4.22 |
| static_e20 | 32.00 kJ | 85.78% | 0.18 | 31.98 kJ | GPU only | 100% | 534 | 95 | 1330 | 228 | 4.22 |
| budget_lr | 64.00 kJ | 90.05% | 0.02 | 63.98 kJ | GPU only | 100% | 1072 | 95 | 1330 | 227 | 8.44 |
| carbon_opt | 64.00 kJ | 86.36% | 0.13 | 63.99 kJ | GPU only | 100% | 1085 | 96 | 1833 | 248 | 8.44 |
| carbon_opt_anneal | 64.00 kJ | 86.72% | 0.88 | 63.99 kJ | GPU only | 100% | 1110 | 94 | 2210 | 386 | 8.44 |
| carbon_opt_lc | 64.00 kJ | 86.45% | 0.16 | 64.00 kJ | GPU only | 100% | 1103 | 94 | 1452 | 390 | 8.44 |
| green_stop | 64.00 kJ | 89.68% | 0.34 | 59.01 kJ | GPU only | 92% | 991 | 95 | 1330 | 236 | 7.79 |
| progressive | 64.00 kJ | 91.60% | 0.07 | 63.97 kJ | GPU only | 100% | 1238 | 73 | 1330 | 233 | 8.44 |
| static | 64.00 kJ | 89.85% | 0.09 | 63.98 kJ | GPU only | 100% | 1072 | 95 | 1330 | 214 | 8.44 |
| static_e20 | 64.00 kJ | 89.06% | 0.12 | 49.31 kJ | GPU only | 77% | 820 | 96 | 1330 | 296 | 6.51 |

## Energy to match `static_e20` (within 0.5 pp of its best accuracy)

| strategy | target acc | energy to target | saving vs reference |
|---|---|---|---|
| budget_lr | 88.56% | 63.98 kJ | -30% |
| carbon_opt | 88.56% | not reached | - |
| carbon_opt_anneal | 88.56% | not reached | - |
| carbon_opt_lc | 88.56% | not reached | - |
| green_stop | 88.56% | 59.01 kJ | -20% |
| progressive | 88.56% | 31.97 kJ | 35% |
| static | 88.56% | 63.98 kJ | -30% |
| static_e20 | 88.56% | 49.31 kJ | 0% |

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
