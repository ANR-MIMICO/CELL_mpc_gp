"""
Experiment E16 (EAAI): initial-state sensor noise applied to the pendulum angle, over several noise seeds.
E2 adds noise to (cos theta, sin theta, theta_dot), which leaves the unit circle, with one noise seed. Here the noise is
added to theta and theta_dot, and (cos theta, sin theta) are recomputed. Model, planner and metrics are those of E2.
Noise draws are paired across the weights lambda. +/- is the sample standard deviation over noise seeds.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from exp_E2_conservative_mpc_noise import LinearConstraint, QuietSQPController, ground_truth_trajectory, quad_cost

LAMBDAS = (0.0, 0.05, 1.0)


def run(job):
    sigma, seed, n = job
    torch.set_num_threads(1)
    path = Path(__file__).resolve().parents[1] / "exploitation" / "model_state_spatialized.th"
    model = torch.load(path, weights_only=False, map_location="cpu")
    env = gym.make("Pendulum-v1")
    A, B = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(-8, 8, n))
    states = np.column_stack([A.ravel(), B.ravel()])
    noisy = states + sigma * np.random.default_rng(seed).standard_normal(states.shape)
    out = {}
    for lam in LAMBDAS:
        one = np.array([[1]])
        c = QuietSQPController(model=model, state_dim=3, action_dim=1, horizon=20, state_constraints=[],
                               action_constraints=[LinearConstraint(one, np.array([[2]]), sense="leq"), LinearConstraint(one, np.array([[-2]]), sense="geq")],
                               conservatism_coef=lam, task_coef=1.0, solver="osqp", error_on_fail=False, lin_error_tol=0.1,
                               max_sqp_iters=5, line_search=False, predict_deltas=True)
        c.build_problem(quad_cost, cost_kwargs=dict(x_target=np.array([[1.0, 0, 0]]), Q=np.diag([1.0, 1.0, 0.1]), R=np.array([[0.001]])))
        err, cost = [], []
        for s, (th, w) in zip(states, noisy):
            c.reset()
            u, info = c(np.array([np.cos(th), np.sin(th), w]))
            true, rew = ground_truth_trajectory(env, s, u)
            err.append(np.abs(np.asarray(info["state_trajectory"][-1]) - true[-1]).mean())
            cost.append(-rew.sum())
        out[str(lam)] = dict(step19_mae=float(np.mean(err)), mean_cost=float(np.mean(cost)))
    return dict(sigma=sigma, seed=seed, grid_states=len(states), results=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--grid-n", type=int, default=15)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(Path(__file__).with_name("results_E16_angle_noise.json")))
    a = p.parse_args()
    jobs = [(0.0, 0, a.grid_n)] + [(s, k, a.grid_n) for s in a.sigmas for k in a.seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, jobs))
    table = {}
    for s in [0.0, *a.sigmas]:
        R = [r["results"] for r in rows if r["sigma"] == s]
        e = {l: np.array([r[str(l)]["step19_mae"] for r in R]) for l in LAMBDAS}
        dd = 1 if len(R) > 1 else 0
        table[str(s)] = {str(l): dict(mae=e[l].mean(), mae_sd=e[l].std(ddof=dd), reduction=(1 - e[l] / e[0.0]).mean(), reduction_sd=(1 - e[l] / e[0.0]).std(ddof=dd),
                                      cost=float(np.mean([r[str(l)]["mean_cost"] for r in R]))) for l in LAMBDAS}
        for l in LAMBDAS:
            print(s, l, {k: round(float(v), 4) for k, v in table[str(s)][str(l)].items()}, flush=True)
    Path(a.out).write_text(json.dumps(dict(summary=table, runs=rows), indent=1))
