# CELL_mpc_gp — Kernelized Context Ensemble Local Learning (`kCELL`, `mpCELL`, `gpCELL`)

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Funding: ANR-JCJC MIMICO](https://img.shields.io/badge/ANR-24--CE23--0380_MIMICO-green.svg)](https://anr.fr/)

Official companion code and reproducibility archive for the manuscript:

> **Kernelized Context Ensemble Local Learning: Decentralized Local Expert Agents for Online Modeling and Predictive Control**  
> Clément Blanco-Volle, Paul Saves, Nicolas Verstaevel, Stéphanie Combettes, and Michel Povlovitsch Seixas  
> *IRIT (UMR 5505 CNRS, Université de Toulouse / Université Toulouse Capitole) · AUMOVIO · UMMISCO (IRD, Sorbonne Université)*  
> *Manuscript in preparation for Engineering Applications of Artificial Intelligence (Elsevier).*

This archive consolidates the core PyTorch/SMT implementations from Clément Blanco-Volle's doctoral dissertation (*Adaptive control through socially emergent learning of an ensemble of local expert agents*, Université de Toulouse, 2026, NNT: `2026UTLSS077`, [`tel-05882018`](https://theses.hal.science/tel-05882018/)) together with the full reproducible benchmark suites and the supplementary ablation, neural-baseline, noisy-sensor MPC, and Pendulum exploration scripts (`E1`, `E2`, `E3`, `E4`).

---

## Overview

The **Context Ensemble Local Learning (CELL)** framework is a parametrically decentralized Adaptive Multi-Agent System (AMAS) for continuous online modeling, predictive control, and uncertainty quantification:

- **`cell/` (`kCELL`)**: Gaussian RBF Mahalanobis spatialization, incremental Welford shape updates, forgetting-factor Recursive Least Squares (RLS), and Leave-One-Out (LOO) social feedback rules (*Incompetence*, *Specialization*, *Inaccuracy*, *Uselessness*).
- **`mpcell/` (`mpCELL` / MPC integration)**: Batched dense tensor-algebra inference (`LinearBatchPredictorWrapper`), frozen-weight local affine linearizations for CasADi/OSQP quasi-LPV sequential quadratic programming (QP), Cross-Entropy Method (CEM) and MPPI controllers, and intrinsic introspection costs ($p_{\text{dist}}$, $p_{\text{disagree}}$, and convex quadratic $q_{\text{dist}}$) for online exploration and single-shot conservative trajectory optimization.
- **`sgp_cell/` (`gpCELL`)**: Model-agnostic extension embedding heterogeneous local Gaussian Processes (Ordinary Kriging via SMT GPX/KRG, GPyTorch/BoTorch, or scikit-learn) regulated by an AIC-inspired penalized marginal-likelihood heuristic, minimum-precision swapping (`inv_influence`), and Winner-Take-All (WTA) minimum-variance inference.

---

## SARCOS Data Overlap (read before using the SARCOS results)

All 4,449 samples of the standard `sarcos_inv_test.mat` file also occur in `sarcos_inv.mat`. Test scores obtained by training on the original files are therefore **not errors on unseen data**. `notebooks/final_experiments/sarcos_data.py` provides three protocols:

- `duplicate_free` (**default**): matching rows removed from training (40,035 train / 4,449 test). It measures accuracy on visited regions.
- `blocks_A`, `blocks_B`, `blocks_C`: ten held-out contiguous trajectory blocks (39,034 train / 4,450 test).
- `original`: unmodified files, kept only to reproduce the earlier results.

| Test MAE | Original (test in train) | Duplicate-free | Held-out blocks A / B / C |
| :--- | :---: | :---: | :---: |
| Linear Regression (Adam) | 4.46 | 4.17 | 4.14 / 4.57 / 4.42 |
| Adaptive Hoeffding Tree | 5.78 | 5.46 | 6.31 / 5.56 / 5.79 |
| Sequential MLP | 4.04 | 3.97 | 4.46 / 3.89 / 4.24 |
| Sequential 5× MLP Ensemble | 3.93 | 3.54 | 4.04 / 3.76 / 4.02 |
| LWPR | 2.77 | 2.89 | 2.81 / 3.41 / 3.16 |
| Mondrian Forest | 1.88 | 2.18 | 2.39 / 2.52 / 2.38 |
| **kCELL** | 0.91 | 1.28 | 2.82 / 2.85 / 2.90 |
| **gpCELL** | 0.38 | **1.03** | 4.58 / 4.50 / 4.35 |
| *Global RLS* | – | 1.90 | 1.95 / 1.90 / 1.96 |
| *3-NN, standardized inputs (offline)* | – | 0.66 | 1.43 / 1.63 / 1.45 |

On the duplicate-free split, gpCELL's mean ±2σ coverage is 0.636 (nominal 0.9545), so its intervals are overconfident. Most cells are single runs; AHT, Mondrian Forest, and MLP values on blocks A average 3 seeds. Full values: `eaai_experiments/results_sarcos_clean_summary.json` and `results_E5_sarcos_references.json`. **The outputs saved in the SARCOS notebooks, and the `results_E1_*` / `results_E3_*` files without a split suffix, come from the original split.**

---

## Paper-to-Repository Correspondence

| Manuscript Element | Description | Code / Notebook / Verified Data |
| :--- | :--- | :--- |
| **Sec. 3.2, Alg. 1, Table 3** | `kCELL` formalism, RLS, Welford, LOO social rules | `cell/trainers/online_trainer.py`, `cell/agents/linear_agent.py`, `cell/common/rls.py`, `cell/common/welford.py` |
| **Sec. 3.3, Alg. 2, Table 3** | `gpCELL` local GPs (SMT GPX), `inv_influence`, WTA | `sgp_cell/trainers/online_trainer.py`, `sgp_cell/agents/multioutput_smt_agent.py` |
| **Sec. 3.4.1, Tables 4–5, Fig. 4, Fig. D.1** | SARCOS 21D → 7D stationary benchmark (`kCELL`, `gpCELL`, classical baselines, PICP & Spearman $\rho$) | `notebooks/final_experiments/online_stationary_modeling/online_stationary_modeling.ipynb`, `notebooks/final_experiments/online_stationary_modeling_gp_cell/online_stationary_modeling.ipynb` |
| **Sec. 3.4.1, Tables 4–5 (E3)** | Sequential batch-1 MSE MLP & 5× MLP Ensemble on SARCOS | `notebooks/final_experiments/eaai_experiments/exp_E3_sarcos_deep_ensemble.py`, `results_E3_deep_ensemble.json` |
| **Sec. 3.4.1, Table 4, App. D.1 (E5)** | SARCOS split protocols, global RLS and k-NN references, clean-rerun summary | `notebooks/final_experiments/sarcos_data.py`, `eaai_experiments/exp_E5_sarcos_references.py`, `eaai_experiments/results_sarcos_clean_summary.json` |
| **Sec. 3.4.1, App. D.2–D.3, Tables D.2–D.5 (E1)** | Per-rule ablation of `kCELL` on SARCOS (`float64`) | `notebooks/final_experiments/eaai_experiments/exp_E1_kcell_ablation_sarcos.py`, `results_E1_kcell_ablation.json` |
| **Sec. 3.4.2, App. D.5, Table D.7 (E6)** | Hopper gravity controls: own policy per gravity, shared policy, identical inputs | `notebooks/final_experiments/eaai_experiments/exp_E6_hopper_gravity_controls.py`, `results_E6_hopper_gravity_controls.json` |
| **App. D.4, Table D.6 (E1, `--order`)** | SARCOS with permuted blocks or fully shuffled stream; default pruning needs temporally coherent data | `notebooks/final_experiments/eaai_experiments/exp_E1_kcell_ablation_sarcos.py`, `results_sarcos_stream_orders.json` |
| **Sec. 3.4.2, Fig. 5, Fig. D.2** | Non-stationary MuJoCo gravity shifts: Hopper (23,614 steps total) & Inverted Pendulum (10,000 steps/regime) | `notebooks/final_experiments/online_nonstationary_modeling/multidynamics_training_comparison_hopper.ipynb`, `multidynamics_training_comparison_invertedpendulum.ipynb` |
| **Sec. 4.1–4.2, App. A** | Dense tensor-algebra inference, quasi-LPV OSQP sequential QP, CEM/MPPI, introspective costs | `mpcell/controllers/sqp_controller.py`, `mpcell/controllers/cem_controller.py`, `mpcell/wrappers/batch_prediction_wrapper.py` |
| *(not used in the paper)* | Indicative GPU brute-force vs. Python R-Tree micro-benchmark | `notebooks/final_experiments/gpu_vs_trees/benchmark_gpu_rtree.ipynb`, `benchmark_gpu_rtree_uniform.ipynb` |
| **Sec. 4.3.1, Table 6, Fig. 6 (E8)** | Local kCELL coefficients vs. exact Pendulum sensitivities, one-step and 20-step prediction vs. global RLS | `notebooks/final_experiments/eaai_experiments/exp_E8_pendulum_explainability.py`, `plot_E8_pendulum_explainability.py`, `results_E8_pendulum_explainability.json` |
| **Sec. 4.3.2, Table 7, Fig. 7, Fig. E.1 (E4)** | Online Exploration MPC (CEM) on Pendulum (5,000 steps, 5 seeds, exact $\theta \bmod 2\pi$ coverage) | `notebooks/final_experiments/exploration/state_coverage_pendulum_with_predictive_comparison.ipynb`, `notebooks/final_experiments/eaai_experiments/exp_E4_pendulum_exploration_fixed.py`, `results_E4_pendulum_exploration.json` |
| **App. E.1, Table E.1 (E7)** | Temporally correlated random exploration on Pendulum (covers up to 88.8% vs. 69.6% for Disagreement; lowest test MAE equal) | `notebooks/final_experiments/eaai_experiments/exp_E7_pendulum_correlated_noise.py`, `results_E7_pendulum_correlated_noise.json` |
| **Sec. 4.3.3, Fig. 8, Fig. E.2** | Conservative single-shot 20-step SQP-OSQP on frozen 533-agent Pendulum model ($\ell_2$ trajectory error plots) | `notebooks/final_experiments/exploitation/train_model_state_spatialized.ipynb`, `conservative_control_exhaustive.ipynb`, `model_state_spatialized.th` |
| **Not in the article (E2)** | First version with one model, superseded by E17. Initial-state sensor-noise robustness ($\sigma \in \{0, 0.02, 0.05, 0.10\}$, per-coordinate $\ell_1$ MAE, 36,000 rollouts) | `notebooks/final_experiments/eaai_experiments/exp_E2_conservative_mpc_noise.py`, `results_E2_mpc_noise.json` |
| **Sec. 4.3.3, Fig. 8, App. E (E17)** | Conservative planning with five independently trained `kCELL` models: 10 weights, regularizer controls, sensor noise | `notebooks/final_experiments/eaai_experiments/exp_E17_planning_five_models.py`, `plot_E17_planning.py`, `results_E17_planning_five_models.json` |
| **Not in the article (E16)** | Sensor noise on the pendulum angle and velocity, 5 noise seeds, one trained model; superseded by E17 | `notebooks/final_experiments/eaai_experiments/exp_E16_angle_noise.py`, `results_E16_angle_noise.json` |
| **App. D.2, Sec. 3.4.1 (E9)** | Per-rule `kCELL` ablation under Pendulum gravity shifts (5 seeds) and frequency of multi-neighbor feedback | `notebooks/final_experiments/eaai_experiments/exp_E9_pendulum_nonstationary_ablation.py`, `exp_E9_pendulum_diagnostics.py`, `results_E9_*.json` |
| **Sec. 4.3.4, App. C (E10)** | Closed-loop constrained ISA simulation with live learning (5 seeds; global RLS with forgetting has the lowest cost of the learned models) | `notebooks/final_experiments/eaai_experiments/exp_E10_closed_loop_isa.py`, `results_E10_closed_loop_isa.json`; times with one run at a time: `exp_E10_isa_timing.py`, `results_E10_isa_timing.json` |
| **Sec. 3.4.1, App. D.1 (E11)** | Online LGP and batch rBCM on SARCOS, cached-precision `kCELL` timing | `notebooks/final_experiments/eaai_experiments/exp_E11_sarcos_local_gp.py`, `exp_E11_sarcos_local_gp_fine.py`, `results_E11_*.json` |
| **Tables 4–5 (E11, timing and scores)** | SARCOS runtimes measured one after the other; interval width, CRPS and NLPD | `notebooks/final_experiments/eaai_experiments/exp_E11_sarcos_timing.py`, `exp_E11_sarcos_interval_scores.py`, `results_E11_sarcos_*.json` |
| **App. D.5, D.6 (E12)** | Multi-step rollouts and per-rule ablation on Hopper and Inverted Pendulum (3 seeds; requires MuJoCo and Stable-Baselines3) | `notebooks/final_experiments/eaai_experiments/exp_E12_hopper_invpend_rollouts.py`, `results_E12_hopper_invpend_rollouts.json` |
| **Not in the article (E13)** | First version with one model, superseded by E17. Planning regularizers compared with proximal and torque penalties (225 states, tight tolerances) | `notebooks/final_experiments/eaai_experiments/exp_E13_sqp_tight_tolerance.py`, `exp_E13_sqp_controls.py`, `results_E13_*.json` |
| **Table 4, App. D.1 (E15)** | SARCOS neural baselines with other learning rates and with full replay; `kCELL` variant whose sole covering expert always updates its linear model | `notebooks/final_experiments/eaai_experiments/exp_E15_sarcos_mlp_tuning_and_specialization.py`, `results_E15_*.json` |
| **Sec. 4.3.4 (E14)** | Closed-loop Pendulum swing-up with models learned online (linear, MLP, MLP with replay, kCELL) | `notebooks/final_experiments/eaai_experiments/exp_E14_closed_loop_pendulum.py`, `exp_E14_planner_timing.py`, `results_E14_*.json` |
| **App. B (Tables B.1–B.2)** | Exact hyperparameters & code-level implementation notes | Extracted directly from the notebooks and `E1`–`E4` scripts above |

---

## Repository Structure

```text
CELL_mpc_gp/
├── cell/                          # kCELL core (LinearAgent, RLS, Welford, OnlineTrainer, PCA)
├── mpcell/                        # MPC integration (quasi-LPV SQP-OSQP, CEM, MPPI, introspection wrappers)
├── sgp_cell/                      # gpCELL core (local SMT/GPX, GPyTorch & sklearn GP experts, AIC)
├── notebooks/
│   └── final_experiments/
│       ├── custom_regressor_chain.py
│       ├── sarcos_data.py         # SARCOS protocols (duplicate-free, held-out blocks, original)
│       ├── eaai_experiments/      # EAAI scripts & JSON results (E1 ablation, E2 MPC noise, E3 MLP, E4 exploration, E5 references)
│       ├── online_stationary_modeling/          # SARCOS 21D->7D stationary kCELL & baselines + datasets
│       ├── online_stationary_modeling_gp_cell/  # SARCOS 21D->7D gpCELL + PICP calibration + datasets
│       ├── online_nonstationary_modeling/       # MuJoCo Hopper (14D) & Inverted Pendulum (5D) gravity/mass shifts
│       ├── gpu_vs_trees/                        # GPU memory pool vs R-Tree scalability heatmaps
│       ├── exploration/                         # Introspective CEM active exploration on Pendulum
│       └── exploitation/                        # Conservative SQP-OSQP MPC on Pendulum + trained model
├── requirements.txt
├── LICENSE                        # BSD 3-Clause (ANR-JCJC MIMICO)
└── README.md
```

---

## Installation

Tested with **Python 3.10–3.12** (CPU or CUDA-enabled PyTorch):

```bash
git clone https://github.com/ANR-MIMICO/CELL_mpc_gp.git
cd CELL_mpc_gp
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note on the optional LWPR baseline:** The third-party C/Python **LWPR** package (Klanke & Vijayakumar, LGPL) is not redistributed in this BSD-3-Clause repository. All `kCELL`, `gpCELL`, `mpCELL`, `Online MLP`, `Online Deep Ensemble`, `River` (`AHT`, `Mondrian Forest`), and `E1`–`E4` scripts run out of the box without LWPR. To re-execute the LWPR comparison cells in the SARCOS notebooks, install LWPR from [`lhlmgr/lwpr`](https://github.com/lhlmgr/lwpr).

---

## Reproducing the EAAI Benchmark Scripts (`E1`, `E2`, `E3`, `E4`)

The standalone scripts in `notebooks/final_experiments/eaai_experiments/` use relative paths and write JSON summaries directly alongside the scripts. `E1` and `E3` use the duplicate-free SARCOS split by default; `exp_E5_sarcos_references.py` computes the global RLS and nearest-neighbour references. The `E1` and `E3` tables below report the **original split** (`--split original`).

### 1. `E3` — Sequential Batch-1 MSE MLP & 5× MLP Ensemble on SARCOS (Tables 3 & 4)
Evaluates PyTorch `Sequential MLP (2×128, batch-1 MSE)` and `Sequential 5× MLP Ensemble (batch-1 MSE, epistemic disagreement only, without replay or Gaussian NLL heads)` with online Welford input/output standardization on the exact 44,484-step single-pass SARCOS stream and 4,449-sample test set:

```bash
python notebooks/final_experiments/eaai_experiments/exp_E3_sarcos_deep_ensemble.py --split original
```

| Model | Signed-Mean Preq. Err. (Exact Preq. MAE) | Test MAE | Test RMSE | Mean $\pm 2\sigma$ Marginal PICP | Per-Sample Mean Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sequential MLP (2×128, batch-1 MSE) | 1.26 (2.48) | 4.04 | 5.44 | — | — |
| Sequential 5× MLP Ensemble (batch-1 MSE) | 0.98 (1.95) | 3.93 | 5.45 | 0.583 | +0.58 |
| **kCELL** *(notebook, step 44k / E1 step 44.5k)* | 1.72 (3.39) | 0.91 (0.90) | **1.94** (1.91) | — | — |
| **gpCELL** *(notebook, step 44k)* | 2.96 | **0.38** | 2.08 | **0.955** *(0.951–0.959)* | **+0.94** |

### 2. `E1` — Per-Rule Ablation of `kCELL` on SARCOS in Native `float64` (Table 5)
Isolates each social and geometric mechanism (*gain guard*, RLS forgetting $\gamma$, Welford covariance update, *Uselessness* pruning) over the full 44,484-step SARCOS stream (3-thread CPU, Intel Core Ultra 9 185H):

```bash
python notebooks/final_experiments/eaai_experiments/exp_E1_kcell_ablation_sarcos.py --threads 3 --split original
```

The `past_only_baseline` variant (`--only past_only_baseline`) fits the short-term Ridge baseline without the current sample. With unchanged thresholds, duplicate-free test MAE rises from 1.28 to 2.07, and held-out block MAE from 2.82–2.90 to 5.12–6.39 (single runs). `past_only_baseline_retuned` uses the settings selected on the prequential error of 5,000 training samples: prequential MAE improves (2.22 vs. 3.43), but test MAE rises to 4.47 and 7.03–8.02.

| Variant | Preq. Err. | Exact Preq. MAE | Test MAE | Test RMSE | Active Agents |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `full_kcell` *(reference)* | 1.72 | 3.39 | 0.896 | 1.908 | 1,323 |
| `no_gain_guard` ($\tau_{\text{gain}} = -10^9$) | 1.67 | 3.30 | 0.963 (+7.5%) | 2.012 (+5.4%) | 1,288 |
| `no_rls_forgetting` ($\gamma = 1.0$) | 1.68 | 3.42 | 0.928 (+3.5%) | 2.069 (+8.4%) | 1,332 |
| `no_welford_shape` (frozen $\Sigma_i$) | 1.64 | 3.22 | 0.630 (−29.8%) | 1.471 (−22.9%) | 1,568 (+18.5%) |
| `no_pruning` ($\tau_{\text{conf}} = -10^9$) | 1.91 | 4.03 | 0.541 (−39.6%) | 1.252 (−34.4%) | 1,677 (+26.8%) |

*(Numerical precision note: keep native `float64` precision for SARCOS inputs to avoid 22 × 22 RLS inverse-correlation drift.)*

### 3. `E2` — Initial-State Sensor-Noise Robustness of Conservative Single-Shot Quasi-LPV OSQP Trajectory Optimization (Table 7)
Evaluates the frozen 533-agent kCELL model inside single-shot 20-step open-loop quasi-LPV OSQP trajectory planning (`k_reg=1`, `line_search=False`, `error_on_fail=False`, 5 QP iters; 67.9–87.6 ms/plan on 2-thread CPU) across the exact $30 \times 30$ Pendulum initial-state grid $\times 10\ \lambda$ weights $\times 4$ initial-state Gaussian noise levels $\sigma \in \{0.00, 0.02, 0.05, 0.10\}$ (**36,000 open-loop rollouts**):

```bash
python notebooks/final_experiments/eaai_experiments/exp_E2_conservative_mpc_noise.py
```

| Noise $\sigma$ | $\lambda = 0$ Step-19 MAE (Cost) | $\lambda = 0.05$ Step-19 MAE (Cost) | $\lambda = 1.0$ Step-19 MAE (Cost) |
| :---: | :---: | :---: | :---: |
| `0.00` | 0.2431 (102.60) | 0.1020 **−58.0%** (115.44) | 0.0896 **−63.1%** (118.28) |
| `0.02` | 0.3001 (102.70) | 0.1579 **−47.4%** (115.09) | 0.1381 **−54.0%** (118.26) |
| `0.05` | 0.4372 (103.86) | 0.2771 **−36.6%** (114.93) | 0.2488 **−43.1%** (118.17) |
| `0.10` | 0.6287 (106.87) | 0.4917 **−21.8%** (114.91) | 0.4555 **−27.5%** (117.80) |

### 4. `E4` — Online Exploration MPC (CEM) on Pendulum (Table 7, Fig. 7, Fig. E.1)
Reproduces all 4 exploration strategies × 5 seeds (`42..46`, 5,000 steps each) with exact angle wrapping $\tilde{\theta}_t = \theta_t \bmod 2\pi \in [0, 2\pi)$ (`state[0] % (2*np.pi)`) binned onto $30 \times 30$ uniform histogram edges over $[0, 2\pi) \times [-8, 8]$ and corrected heatmap orientation (`X = dtheta` in `[-8, 8]`, `Y = theta` in `[0, 2*pi]`), regenerating all 5 PDFs in `notebooks/final_experiments/exploration/figures/`:

```bash
python notebooks/final_experiments/eaai_experiments/exp_E4_pendulum_exploration_fixed.py
```

| Strategy | Coverage (%) | Per-Seed Coverage (Seeds 42–46) | Held-out Test MAE (27k states) | Final Agents |
| :--- | :---: | :---: | :---: | :---: |
| Full Exploitation | 6.8 ± 4.6 | `1.1, 6.6, 8.2, 13.6, 4.8` | 0.172 ± 0.099 | 106 ± 50 |
| Random Uniform | 37.4 ± 17.0 | `61.9, 25.4, 47.7, 30.8, 21.1` | 0.077 ± 0.034 | 210 ± 42 |
| **Distance (ours)** | **62.2 ± 10.3** | `77.8, 59.6, 60.0, 49.2, 64.4` *(5/5 wins vs. Uniform: +12.3 to +43.3 pts)* | **0.035 ± 0.014** | 343 ± 59 |
| **Disagreement (ours)** | **69.6 ± 10.8** | `77.3, 75.9, 57.1, 58.7, 79.1` *(5/5 wins vs. Uniform: +9.4 to +58.0 pts)* | **0.026 ± 0.009** | 372 ± 44 |

---

## Reproducing the Core Benchmark Notebooks

- **Stationary SARCOS (`kCELL` & `gpCELL`)**: run `notebooks/final_experiments/online_stationary_modeling/online_stationary_modeling.ipynb` and `notebooks/final_experiments/online_stationary_modeling_gp_cell/online_stationary_modeling.ipynb`.
- **Non-stationary MuJoCo (`Hopper` & `InvertedPendulum`)**: run the dataset generators in `notebooks/final_experiments/online_nonstationary_modeling/datasets/` (`generate_variable_datasets_hopper.py`, `generate_variable_datasets_invertedpendulum.py` — pre-trained SAC policies trained for 50k/30k steps are included, producing 23,614 open-loop stream steps on Hopper and 10,000 steps/regime on Inverted Pendulum), then run the corresponding `multidynamics_training_comparison_*.ipynb` notebooks.
- **GPU vs. R-Trees Scalability**: run the notebooks in `notebooks/final_experiments/gpu_vs_trees/` (indicative Euclidean $\ell_2$ single-query micro-benchmark; uniform run stops at $N \approx 14{,}500$).
- **Active Exploration MPC (CEM)**: run `notebooks/final_experiments/exploration/state_coverage_pendulum_with_predictive_comparison.ipynb` (or the parallel standalone script `exp_E4_pendulum_exploration_fixed.py` above).
- **Conservative Exploitation MPC (SQP-OSQP)**: `notebooks/final_experiments/exploitation/model_state_spatialized.th` is included (or regenerate it via `train_model_state_spatialized.ipynb`), then run `conservative_control_exhaustive.ipynb` *(plots ℓ₂ state error; `exp_E2_conservative_mpc_noise.py` reports per-coordinate ℓ₁ MAE in Table 7)*.

---

## Citation

If you use this code or experimental benchmarks in your research, please cite:

```bibtex
@article{blancovolle2026cell,
  title   = {Kernelized Context Ensemble Local Learning: Decentralized Local Expert Agents for Online Modeling and Predictive Control},
  author  = {Blanco-Volle, Cl{\'e}ment and Saves, Paul and Verstaevel, Nicolas and Combettes, St{\'e}phanie and Povlovitsch Seixas, Michel},
  journal = {Engineering Applications of Artificial Intelligence (in preparation)},
  year    = {2026},
  url     = {https://github.com/ANR-MIMICO/CELL_mpc_gp}
}

@phdthesis{blanco2026phd,
  title  = {Adaptive Control through Socially Emergent Learning of an Ensemble of Local Expert Agents},
  author = {{Blanco-Volle}, Cl{\'e}ment},
  school = {Universit{\'e} de Toulouse},
  type   = {Doctoral dissertation},
  year   = {2026},
  number = {2026UTLSS077},
  url    = {https://theses.hal.science/tel-05882018/},
  note   = {NNT: 2026UTLSS077; HAL: tel-05882018}
}
```

---

## Acknowledgments & License

This work was supported by the French National Association for Research and Technology (ANRT) under CIFRE grant No. `2022/1328` in collaboration with **AUMOVIO** (formerly Continental Digital Services France), and by the French National Research Agency (ANR) under grant `ANR-24-CE23-0380` (**MIMICO**).

Released under the **BSD 3-Clause License** — see [LICENSE](LICENSE).
