"""
Reproducible Pendulum Exploration MPC script (E4) with fixed angle wrapping
(`state[0] % (2*np.pi)`) and corrected heatmap axis orientation (no `.T`
transposition so X = dtheta in [-8, 8] and Y = theta in [0, 2*pi]).

Reproduces `notebooks/final_experiments/exploration/state_coverage_pendulum_with_predictive_comparison.ipynb`
across all 4 strategies x 5 seeds (42..46, 5,000 steps each) and regenerates:
  - coverage_evolution.pdf
  - mean_coverage_heatmap.pdf
  - test_prediction_mae.pdf
  - nb_agent_evolution.pdf
  - action_density.pdf
plus `results_E4_pendulum_exploration.json`.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import mean_absolute_error, median_absolute_error, root_mean_squared_error
import torch

import mpcell.envs  # registers NeutralPendulum-v0
from cell.agents.linear_agent import LinearAgent
from cell.trainers.online_trainer import OnlineTrainer
from mpcell.common.utils import quad_form
from mpcell.controllers.cem_controller import CEMController
from mpcell.wrappers.batch_prediction_wrapper import LinearBatchPredictorWrapper


def reset_to_state(env: gym.Env, state):
    env_c = deepcopy(env)
    env_c.reset()
    env_c.unwrapped.state = np.array(state, dtype=np.float64)
    return env_c, env_c.unwrapped._get_obs()


def build_test_grid():
    env = gym.make("Pendulum-v1")
    grid_resolution = 30
    theta_grid = np.linspace(0, 2 * np.pi, grid_resolution)
    thetadot_grid = np.linspace(-8, 8, grid_resolution)
    action_grid = np.linspace(-2, 2, grid_resolution)
    X, Y = np.meshgrid(theta_grid, thetadot_grid)
    ref_states = np.column_stack([X.ravel(), Y.ravel()])

    X_test, y_test = [], []
    for s in ref_states:
        for a in action_grid:
            e, obs = reset_to_state(env, s)
            next_obs, _, _, _, _ = e.step([a])
            X_test.append(np.concatenate((obs, [a])))
            y_test.append(next_obs - obs)
    return np.stack(X_test, axis=0), np.stack(y_test, axis=0)


def vec_quad_cost(x, u, x_target, Q, R):
    state_objective = torch.vmap(quad_form, in_dims=(0, None))(x[1:] - x_target, Q).sum()
    state_objective += quad_form((x[-1:] - x_target).T, Q).sum()
    action_objective = torch.vmap(quad_form, in_dims=(0, None))(u, R).sum()
    return state_objective + action_objective


def space_coverage_exact(states: np.ndarray, n_bins=(30, 30)):
    edges = [
        np.linspace(0.0, 2.0 * np.pi, n_bins[0] + 1),
        np.linspace(-8.0, 8.0, n_bins[1] + 1),
    ]
    H, _, _ = np.histogram2d(states[:, 0], states[:, 1], bins=edges)
    cov = np.count_nonzero(H) / float(n_bins[0] * n_bins[1])
    return cov, H


def cumulative_coverage_curve(states: np.ndarray, n_steps: int, n_bins=(30, 30)):
    """Exact match to [space_coverage(states[:i])[0] for i in range(n_steps)]."""
    edges0 = np.linspace(0.0, 2.0 * np.pi, n_bins[0] + 1)
    edges1 = np.linspace(-8.0, 8.0, n_bins[1] + 1)
    visited = np.zeros(n_bins, dtype=bool)
    curve = np.zeros(n_steps, dtype=np.float64)
    total = float(n_bins[0] * n_bins[1])
    count = 0
    for i in range(1, n_steps):
        th, dth = states[i - 1, 0], states[i - 1, 1]
        if 0.0 <= th <= 2.0 * np.pi and -8.0 <= dth <= 8.0:
            b0 = int(np.searchsorted(edges0, th, side="right")) - 1
            b1 = int(np.searchsorted(edges1, dth, side="right")) - 1
            if b0 == n_bins[0]:
                b0 = n_bins[0] - 1
            if b1 == n_bins[1]:
                b1 = n_bins[1] - 1
            if not visited[b0, b1]:
                visited[b0, b1] = True
                count += 1
        curve[i] = count / total
    _, H_final = space_coverage_exact(states[: n_steps - 1], n_bins=n_bins)
    return curve, H_final


def run_single(args):
    strategy, seed, X_test, y_test, n_exploration_steps, max_episode_steps, threads = args
    torch.set_num_threads(threads)

    env_tmp = gym.make("Pendulum-v1")
    state_dim = env_tmp.observation_space.shape[0]
    action_dim = env_tmp.action_space.shape[0]
    state_low, state_high = env_tmp.observation_space.low, env_tmp.observation_space.high
    action_low, action_high = env_tmp.action_space.low, env_tmp.action_space.high

    cost_kwargs = {
        "x_target": torch.as_tensor([[1, 0, 0]]),
        "Q": torch.as_tensor([[1, 0, 0], [0, 1, 0], [0, 0, 0.1]]),
        "R": torch.as_tensor([[0.001]]),
    }

    trainer_params = dict(
        in_dim=state_dim + action_dim,
        out_dim=state_dim,
        agent_cls=LinearAgent,
        neighbor_confidence=0.95,
        min_points=state_dim + action_dim + 1,
        confidence_forget=0.1,
        confidence_norm_steepness=3.0,
        confidence_destroy_th=0.3,
        gain_th=0.0,
        kernel_lengthscale=1.0,
        k_closest=5,
        jitter=1e-8,
        agent_kwargs=dict(),
    )

    controller_params = dict(
        state_dim=state_dim,
        action_dim=action_dim,
        horizon=15,
        cost_fn=torch.vmap(vec_quad_cost),
        cost_kwargs=cost_kwargs,
        state_constraints=(torch.as_tensor(state_high), torch.as_tensor(state_low)),
        action_constraints=(action_high[0], action_low[0]),
        population_size=100,
        conservatism_coef=-1,
        task_coef=0,
        initial_std=1.0,
        jitter=1e-3,
        predict_deltas=True,
        warmstart_with_previous=False,
        introspection_cost="disagreement",
    )

    warmstart_steps = 50
    if strategy == "Disagreement Exploration":
        controller_params["introspection_cost"] = "disagreement"
    elif strategy == "Distance Exploration":
        controller_params["introspection_cost"] = "distance"
    elif strategy == "Full Exploitation":
        controller_params["conservatism_coef"] = 0
        controller_params["task_coef"] = 1.0
        controller_params["introspection_cost"] = "disagreement"
    elif strategy == "Uniform Exploration":
        controller_params["conservatism_coef"] = 0
        controller_params["task_coef"] = 1.0
        controller_params["introspection_cost"] = "disagreement"
        warmstart_steps = n_exploration_steps
    else:
        raise ValueError(strategy)

    trainer = OnlineTrainer(**trainer_params)
    controller = CEMController(model=trainer, **controller_params)

    env = gym.make("NeutralPendulum-v0", max_episode_steps=max_episode_steps)
    a_low, a_high = env.action_space.low, env.action_space.high

    torch.manual_seed(seed)
    np.random.seed(seed)
    env.action_space.seed(seed)

    trainer.reset()
    controller.reset()
    obs, _ = env.reset(seed=seed)

    def get_fixed(e):
        st = e.unwrapped.state
        return np.array([st[0] % (2.0 * np.pi), st[1]], dtype=np.float64)

    def get_legacy(e):
        st = e.unwrapped.state
        return np.array([(st[0] % 2) * np.pi, st[1]], dtype=np.float64)

    states_fixed = [get_fixed(env)]
    states_legacy = [get_legacy(env)]
    actions_taken = []
    n_agents_log = [trainer.n_agents]

    t0 = time.perf_counter()
    for i in range(n_exploration_steps):
        if i < warmstart_steps:
            action = env.action_space.sample()
        else:
            traj_actions, _ = controller(obs.reshape(-1))
            action = traj_actions[0].clip(a_low, a_high)

        next_obs, _, done, truncated, _ = env.step(action)
        x_new = torch.as_tensor(np.hstack([obs, action]), dtype=torch.float32).view(1, -1)
        y_new = torch.as_tensor(next_obs - obs, dtype=torch.float32).view(1, -1)
        trainer.learn_one(x_new, y_new)

        obs = next_obs
        states_fixed.append(get_fixed(env))
        states_legacy.append(get_legacy(env))
        actions_taken.append(float(np.asarray(action).reshape(-1)[0]))
        n_agents_log.append(int(trainer.n_agents))

        if done or truncated:
            obs, _ = env.reset()
            controller.reset()
            trainer.reset()

    elapsed = time.perf_counter() - t0

    # Evaluate held-out dynamics error on 27,000-point grid
    X_tensor = torch.as_tensor(X_test, dtype=torch.float32)
    y_pred = LinearBatchPredictorWrapper(trainer).predict_batch(X_tensor).detach().numpy()
    test_err = {
        "rmse": float(root_mean_squared_error(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "median_ae": float(median_absolute_error(y_test, y_pred)),
    }

    states_fixed_arr = np.vstack(states_fixed)
    states_legacy_arr = np.vstack(states_legacy)
    n_steps = len(n_agents_log)

    cov_curve_fixed, H_fixed = cumulative_coverage_curve(states_fixed_arr, n_steps)
    cov_curve_legacy, _ = cumulative_coverage_curve(states_legacy_arr, n_steps)

    return {
        "strategy": strategy,
        "seed": seed,
        "elapsed_s": float(elapsed),
        "it_per_s": float(n_exploration_steps / elapsed),
        "n_agents": n_agents_log,
        "actions": actions_taken,
        "cov_curve_fixed": cov_curve_fixed,
        "cov_curve_legacy": cov_curve_legacy,
        "H_fixed": H_fixed,
        "test_error": test_err,
    }


def main():
    t_all = time.perf_counter()
    print("[E4] Building 27,000-point Pendulum held-out dynamics test grid...", flush=True)
    X_test, y_test = build_test_grid()
    print(f"[E4] Test grid ready: X={X_test.shape}, y={y_test.shape}", flush=True)

    strategies = [
        "Disagreement Exploration",
        "Distance Exploration",
        "Uniform Exploration",
        "Full Exploitation",
    ]
    seeds = [42, 43, 44, 45, 46]
    n_exploration_steps = 5_000
    max_episode_steps = 500

    tasks = [
        (strat, seed, X_test, y_test, n_exploration_steps, max_episode_steps, 2)
        for strat in strategies
        for seed in seeds
    ]

    raw_results = {s: {} for s in strategies}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run_single, t): (t[0], t[1]) for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            raw_results[res["strategy"]][res["seed"]] = res
            print(
                f"  DONE {res['strategy']:25s} seed={res['seed']} | "
                f"cov_fixed={res['cov_curve_fixed'][-1]*100:5.1f}% "
                f"(legacy={res['cov_curve_legacy'][-1]*100:5.1f}%) | "
                f"MAE={res['test_error']['mae']:.4f} | "
                f"agents={res['n_agents'][-1]} | {res['elapsed_s']:.1f}s ({res['it_per_s']:.1f} it/s)",
                flush=True,
            )

    # Aggregate & verify exact match
    processed = {}
    summary = {"seeds": seeds, "n_steps": n_exploration_steps, "strategies": {}}
    for strat in strategies:
        runs = [raw_results[strat][s] for s in seeds]
        n_agents = np.stack([r["n_agents"] for r in runs])
        cov_fixed = np.stack([r["cov_curve_fixed"] for r in runs])
        cov_legacy = np.stack([r["cov_curve_legacy"] for r in runs])
        H_stack = np.stack([r["H_fixed"] for r in runs])
        maes = np.array([r["test_error"]["mae"] for r in runs])
        rmses = np.array([r["test_error"]["rmse"] for r in runs])
        meds = np.array([r["test_error"]["median_ae"] for r in runs])
        its = np.array([r["it_per_s"] for r in runs])
        actions_all = np.concatenate([np.array(r["actions"]) for r in runs])

        processed[strat] = {
            "mean_n_agents": n_agents.mean(axis=0),
            "std_n_agents": n_agents.std(axis=0),
            "mean_cov": cov_fixed.mean(axis=0),
            "std_cov": cov_fixed.std(axis=0),
            "mean_H": H_stack.mean(axis=0),
            "mean_mae": float(maes.mean()),
            "std_mae": float(maes.std()),
            "mean_rmse": float(rmses.mean()),
            "std_rmse": float(rmses.std()),
            "actions_all": actions_all,
        }
        summary["strategies"][strat] = {
            "coverage_fixed_pct_mean": float(cov_fixed[:, -1].mean() * 100.0),
            "coverage_fixed_pct_std": float(cov_fixed[:, -1].std() * 100.0),
            "coverage_legacy_pct_mean": float(cov_legacy[:, -1].mean() * 100.0),
            "coverage_legacy_pct_std": float(cov_legacy[:, -1].std() * 100.0),
            "test_mae_mean": float(maes.mean()),
            "test_mae_std": float(maes.std()),
            "test_rmse_mean": float(rmses.mean()),
            "test_rmse_std": float(rmses.std()),
            "test_median_ae_mean": float(meds.mean()),
            "final_agents_mean": float(n_agents[:, -1].mean()),
            "final_agents_std": float(n_agents[:, -1].std()),
            "throughput_it_s_mean": float(its.mean()),
            "per_seed": {
                str(r["seed"]): {
                    "cov_fixed_pct": float(r["cov_curve_fixed"][-1] * 100.0),
                    "cov_legacy_pct": float(r["cov_curve_legacy"][-1] * 100.0),
                    "test_mae": r["test_error"]["mae"],
                    "test_rmse": r["test_error"]["rmse"],
                    "final_agents": r["n_agents"][-1],
                    "elapsed_s": r["elapsed_s"],
                }
                for r in runs
            },
        }

    # Save JSON (UTF-8 without BOM)
    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_E4_pendulum_exploration.json"
    summary["total_wall_s"] = float(time.perf_counter() - t_all)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E4] Saved JSON summary -> {json_path}", flush=True)

    # Regenerate all 5 PDF figures cleanly (matching thesis plot styling)
    fig_dir = REPO_ROOT / "notebooks" / "final_experiments" / "exploration" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rc("font", size=14)
    plt.rc("axes", titlesize=16)
    plt.rc("axes", labelsize=15)
    plt.rc("xtick", labelsize=13)
    plt.rc("ytick", labelsize=13)
    plt.rc("legend", fontsize=13)

    # 1. coverage_evolution.pdf
    fig, ax = plt.subplots(figsize=(10, 7))
    std_factor = 2
    for k in strategies:
        steps = np.arange(processed[k]["mean_cov"].shape[0])
        m = processed[k]["mean_cov"]
        s = processed[k]["std_cov"]
        ax.plot(steps, m, label=f"{k} ± {std_factor}σ")
        ax.fill_between(steps, np.clip(m - std_factor * s, 0.0, 1.0), np.clip(m + std_factor * s, 0.0, 1.0), alpha=0.2)
    ax.set_ylabel("Coverage Proportion")
    ax.set_xlabel("Step")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "coverage_evolution.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. mean_coverage_heatmap.pdf (FIXED: no .T so row/Y = theta in [0, 2pi], col/X = dtheta in [-8, 8]!)
    fig, axes = plt.subplots(len(strategies), 1, figsize=(12, 4 * len(strategies)))
    for ax, k in zip(axes, strategies):
        im = ax.imshow(
            processed[k]["mean_H"] + 1e-12,
            origin="lower",
            extent=[-8, 8, 0, 2 * np.pi],
            aspect="auto",
            cmap="plasma",
            norm=LogNorm(0.1),
        )
        ax.set_xlabel(r"$\dot{\theta}$")
        ax.set_ylabel(r"$\theta$")
        ax.set_title(f"{k}")
        fig.colorbar(im, ax=ax, label="Visited Count")
    plt.tight_layout()
    fig.savefig(fig_dir / "mean_coverage_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)

    # 3. test_prediction_mae.pdf
    labels = [
        "Disagreement\nExploration",
        "Distance\nExploration",
        "Uniform\nExploration",
        "Full\nExploitation",
    ]
    means = [processed[k]["mean_mae"] for k in strategies]
    stds = [processed[k]["std_mae"] for k in strategies]
    x_pos = np.arange(len(strategies))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(x_pos, means, yerr=stds, capsize=10, alpha=0.7, ecolor="black", width=0.6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MAE")
    ax.set_title("Test MAE ± σ")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "test_prediction_mae.pdf", bbox_inches="tight")
    plt.close(fig)

    # 4. nb_agent_evolution.pdf
    fig, ax = plt.subplots(figsize=(10, 7))
    for k in strategies:
        steps = np.arange(processed[k]["mean_n_agents"].shape[0])
        m = processed[k]["mean_n_agents"]
        s = processed[k]["std_n_agents"]
        ax.plot(steps, m, label=f"{k} ± 2σ")
        ax.fill_between(steps, m - 2 * s, m + 2 * s, alpha=0.2)
    ax.set_ylabel("Nb Agents")
    ax.set_xlabel("Step")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "nb_agent_evolution.pdf", bbox_inches="tight")
    plt.close(fig)

    # 5. action_density.pdf
    fig, ax = plt.subplots(figsize=(10, 7))
    for k in strategies:
        acts = processed[k]["actions_all"]
        kde = gaussian_kde(acts)
        x_smooth = np.linspace(acts.min(), acts.max(), 200)
        ax.plot(x_smooth, kde(x_smooth), linewidth=2, label=k)
    ax.set_ylabel("KDE Density")
    ax.set_xlabel("Action")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "action_density.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"[E4] Regenerated all 5 PDFs in {fig_dir} in {summary['total_wall_s']:.1f}s total!", flush=True)
    for k in strategies:
        s = summary["strategies"][k]
        print(
            f"  SUMMARY {k:25s}: cov_fixed={s['coverage_fixed_pct_mean']:.1f}±{s['coverage_fixed_pct_std']:.1f}% "
            f"(legacy={s['coverage_legacy_pct_mean']:.1f}±{s['coverage_legacy_pct_std']:.1f}%) | "
            f"MAE={s['test_mae_mean']:.4f}±{s['test_mae_std']:.4f} | agents={s['final_agents_mean']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
