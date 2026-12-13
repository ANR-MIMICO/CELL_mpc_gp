# CELL_mcp_gp — Kernelized Context Ensemble Local Learning (`kCELL`, `mpCELL`, `gpCELL`)

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Funding: ANR-JCJC MIMICO](https://img.shields.io/badge/ANR-24--CE23--0380_MIMICO-green.svg)](https://anr.fr/)

Official companion code and reproducibility archive for the manuscript:

> **Kernelized Context Ensemble Local Learning: Decentralized Local Expert Agents for Adaptive Control and Uncertainty-Aware Online Modeling**  
> Clément Blanco-Volle, Paul Saves, Nicolas Verstaevel, Stéphanie Combettes, and Michel Povlovitsch Seixas  
> *IRIT (UMR 5505 CNRS, Université de Toulouse / Université Toulouse Capitole) · AUMOVIO · UMMISCO (IRD, Sorbonne Université)*  
> *Submitted to Engineering Applications of Artificial Intelligence (Elsevier).*

This archive consolidates the core PyTorch/SMT implementations from Clément Blanco-Volle's doctoral dissertation (*Adaptive control through socially emergent learning of an ensemble of local expert agents*, Université de Toulouse, 2026, NNT: `2026UTLSS077`, [`tel-05882018`](https://theses.hal.science/tel-05882018/)) together with the full reproducible benchmark suites and the supplementary ablation, neural-baseline, and noisy-sensor MPC evaluation scripts (`E1`, `E2`, `E3`).

---

## Overview

The **Context Ensemble Local Learning (CELL)** framework is an architecturally decentralized Adaptive Multi-Agent System (AMAS) for continuous online modeling, real-time control, and uncertainty quantification:

- **`cell/` (`kCELL`)**: Gaussian RBF Mahalanobis spatialization, incremental Welford shape adaptation, forgetting-factor Recursive Least Squares (RLS), and Leave-One-Out (LOO) social feedback rules (*Incompetence*, *Inaccuracy*, *Uselessness*).
- **`mpcell/` (`mpCELL` / MPC integration)**: GPU memory-pool batch spatialization, frozen-weight local affine linearizations for CasADi/OSQP Sequential Quadratic Programming (SQP), Cross-Entropy Method (CEM) and MPPI controllers, and intrinsic introspection costs ($p_{\text{dist}}$, $p_{\text{disagree}}$, and conditionally convex $q_{\text{dist}}$) for active exploration and conservative exploitation.
- **`sgp_cell/` (`gpCELL`)**: Model-agnostic extension embedding heterogeneous local Gaussian Processes (Ordinary Kriging via SMT GPX/KRG, GPyTorch/BoTorch, or scikit-learn) regulated by an AIC-inspired marginal-likelihood criterion, minimum-precision swapping (`inv_influence`), and Winner-Take-All (WTA) minimum-variance inference.

---

## Repository Structure

```text
CELL_mcp_gp/
├── cell/                          # kCELL core (LinearAgent, RLS, Welford, OnlineTrainer, PCA)
├── mpcell/                        # Real-time MPC integration (SQP-OSQP, CEM, MPPI, introspection wrappers)
├── sgp_cell/                      # gpCELL core (local SMT/GPX, GPyTorch & sklearn GP experts, AIC)
├── notebooks/
│   └── final_experiments/
│       ├── custom_regressor_chain.py
│       ├── eaai_experiments/      # Verified EAAI scripts & JSON results (E1 ablation, E2 MPC noise, E3 Deep Ensemble)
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
git clone https://github.com/ANR-MIMICO/CELL_mcp_gp.git
cd CELL_mcp_gp
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note on the optional LWPR baseline:** The third-party C/Python **LWPR** package (Klanke & Vijayakumar, LGPL) is not redistributed in this BSD-3-Clause repository. All `kCELL`, `gpCELL`, `mpCELL`, `Online MLP`, `Online Deep Ensemble`, `River` (`AHT`, `Mondrian Forest`), and `E1`–`E3` scripts run out of the box without LWPR. To re-execute the LWPR comparison cells in the SARCOS notebooks, install LWPR from [`lhlmgr/lwpr`](https://github.com/lhlmgr/lwpr).

---

## Reproducing the EAAI Supplementary Experiments (`E1`, `E2`, `E3`)

All three standalone scripts in `notebooks/final_experiments/eaai_experiments/` use relative paths and write verified JSON summaries directly alongside the scripts.

### 1. `E3` — Sequential Batch-1 MSE MLP & 5× MLP Ensemble on SARCOS (Tables 3 & 4)
Evaluates PyTorch `Sequential MLP (2×128, batch-1 MSE)` and `Sequential 5× MLP Ensemble (batch-1 MSE, epistemic disagreement only, without replay or Gaussian NLL heads)` with online Welford input/output standardization on the exact 44,484-step single-pass SARCOS stream and 4,449-sample test set:

```bash
python notebooks/final_experiments/eaai_experiments/exp_E3_sarcos_deep_ensemble.py
```

| Model | Signed-Mean Preq. Err. (Exact Preq. MAE) | Test MAE | Test RMSE | Mean $\pm 2\sigma$ Marginal PICP | Pooled Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sequential MLP (2×128, batch-1 MSE) | 1.26 (2.48) | 4.04 | 5.44 | — | — |
| Sequential 5× MLP Ensemble (batch-1 MSE) | 0.98 (1.95) | 3.93 | 5.45 | 0.583 | +0.58 |
| **kCELL** *(notebook, step 44k / E1 step 44.5k)* | 1.72 (3.39) | 0.91 (0.90) | **1.94** (1.91) | — | — |
| **gpCELL** *(notebook, step 44k)* | 2.96 | **0.38** | 2.08 | **0.955** *(0.951–0.959)* | **+0.94** |

### 2. `E1` — Per-Rule Ablation of `kCELL` on SARCOS in Native `float64` (Table 5)
Isolates each social and geometric mechanism (*gain guard*, RLS forgetting $\gamma$, Welford covariance update, *Uselessness* pruning) over the full 44,484-step SARCOS stream (3-thread CPU, Intel Core Ultra 9 185H):

```bash
python notebooks/final_experiments/eaai_experiments/exp_E1_kcell_ablation_sarcos.py --threads 3
```

| Variant | Preq. Err. | Exact Preq. MAE | Test MAE | Test RMSE | Active Agents |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `full_kcell` *(reference)* | 1.72 | 3.39 | 0.896 | 1.908 | 1,323 |
| `no_gain_guard` ($\tau_{\text{gain}} = -10^9$) | 1.67 | 3.30 | 0.963 (+7.5%) | 2.012 (+5.4%) | 1,288 |
| `no_rls_forgetting` ($\gamma = 1.0$) | 1.68 | 3.42 | 0.928 (+3.5%) | 2.069 (+8.4%) | 1,332 |
| `no_welford_shape` (frozen $\Sigma_i$) | 1.64 | 3.22 | 0.630 (−29.8%) | 1.471 (−22.9%) | 1,568 (+18.5%) |
| `no_pruning` ($\tau_{\text{conf}} = -10^9$) | 1.91 | 4.03 | 0.541 (−39.6%) | 1.252 (−34.4%) | 1,677 (+26.8%) |

*(Numerical precision note: keep native `float64` precision for SARCOS inputs to avoid $22 \times 22$ RLS inverse-correlation drift.)*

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

---

## Reproducing the Core Benchmark Notebooks

- **Stationary SARCOS (`kCELL` & `gpCELL`)**: run `notebooks/final_experiments/online_stationary_modeling/online_stationary_modeling.ipynb` and `notebooks/final_experiments/online_stationary_modeling_gp_cell/online_stationary_modeling.ipynb`.
- **Non-stationary MuJoCo (`Hopper` & `InvertedPendulum`)**: run the dataset generators in `notebooks/final_experiments/online_nonstationary_modeling/datasets/` (`generate_variable_datasets_hopper.py`, `generate_variable_datasets_invertedpendulum.py` — pre-trained SAC policies are included), then run the corresponding `multidynamics_training_comparison_*.ipynb` notebooks.
- **GPU vs. R-Trees Scalability**: run the notebooks in `notebooks/final_experiments/gpu_vs_trees/`.
- **Active Exploration MPC (CEM)**: run `notebooks/final_experiments/exploration/state_coverage_pendulum_with_predictive_comparison.ipynb`.
- **Conservative Exploitation MPC (SQP-OSQP)**: `notebooks/final_experiments/exploitation/model_state_spatialized.th` is included (or regenerate it via `train_model_state_spatialized.ipynb`), then run `conservative_control_exhaustive.ipynb`.

---

## Citation

If you use this code or experimental benchmarks in your research, please cite:

```bibtex
@article{blancovolle2026cell,
  title   = {Kernelized Context Ensemble Local Learning: Decentralized Local Expert Agents for Adaptive Control and Uncertainty-Aware Online Modeling},
  author  = {Blanco-Volle, Cl{\'e}ment and Saves, Paul and Verstaevel, Nicolas and Combettes, St{\'e}phanie and Povlovitsch Seixas, Michel},
  journal = {Engineering Applications of Artificial Intelligence (submitted)},
  year    = {2026},
  url     = {https://github.com/ANR-MIMICO/CELL_mcp_gp}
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
