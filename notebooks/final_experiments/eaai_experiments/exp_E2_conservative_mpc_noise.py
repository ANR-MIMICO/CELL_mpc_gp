"""
Experiment E2 (EAAI): Sensor Noise Robustness in Conservative SQP-OSQP MPC (Pendulum)
Reproduces the exact thesis Conservative SQP-OSQP protocol (`exploitation/conservative_control_exhaustive.ipynb`)
on the saved 30k-step state-spatialized kCELL model (`exploitation/model_state_spatialized.th`)
and evaluates Gaussian observation noise sigma in {0.0, 0.02, 0.05, 0.10} across conservatism weights lambda.
"""
import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

CELL_ROOT = Path(__file__).resolve().parents[3]
if str(CELL_ROOT) not in sys.path:
    sys.path.insert(0, str(CELL_ROOT))

from mpcell.common.constraints import LinearConstraint
from mpcell.common.utils import quad_form
from mpcell.controllers.sqp_controller import SQPController


class QuietSQPController(SQPController):
    """Exact SQPController with OSQP/CasADi console printing silenced for clean batch sweeps."""
    def build_problem(self, cost_fn, cost_kwargs):
        super().build_problem(cost_fn, cost_kwargs)
        # Re-configure solver quietly with identical parameters
        self.opti.solver(
            "osqp",
            {
                "error_on_fail": self.error_on_fail,
                "print_time": False,
                "osqp.verbose": False,
            },
        )
        # Rebuild compiled CasADi function with quiet solver
        horizon = self.horizon
        state_dim = self.state_dim
        action_dim = self.action_dim
        from casadi import Opti, horzcat
        opti = Opti("conic")
        opti.solver("osqp", {"error_on_fail": self.error_on_fail, "print_time": False, "osqp.verbose": False})
        x_prev = opti.parameter(horizon + 1, state_dim)
        x0 = opti.parameter(state_dim)
        A = opti.parameter(horizon, state_dim * state_dim)
        B = opti.parameter(horizon, action_dim * state_dim)
        c = opti.parameter(horizon, state_dim)
        mean = opti.parameter(horizon, self.model.n_spatial)
        precision = opti.parameter(horizon, self.model.n_spatial * self.model.n_spatial)
        x = opti.variable(horizon + 1, state_dim)
        u = opti.variable(horizon, action_dim)
        opti.subject_to(x[0, :].T == x0)
        for t in range(horizon):
            xt = x[t, :].T
            ut = u[t, :].T
            At = A[t, :].reshape((state_dim, state_dim)).T
            Bt = B[t, :].reshape((action_dim, state_dim)).T
            ct = c[t, :].reshape((1, state_dim)).T
            next_state = (xt + At @ xt + Bt @ ut + ct) if self.predict_deltas else (At @ xt + Bt @ ut + ct)
            opti.subject_to(x[t + 1, :] == next_state.T)
            for ac in self.action_constraints:
                opti.subject_to(ac(u[t, :]) <= 0)
            for sc in self.state_constraints:
                opti.subject_to(sc(x[t, :]) <= 0)
        conservative_obj = 0
        for t in range(horizon):
            mu = mean[t, :]
            sigma = precision[t, :].reshape((self.model.n_spatial, self.model.n_spatial))
            conservative_obj = conservative_obj + quad_form(
                (horzcat(x[t, :], u[t, :])[:, np.array(self.model.spatial_dims)] - mu).T,
                sigma,
            )
        task_objective = cost_fn(x, u, **cost_kwargs)
        objective = self.task_coef * task_objective + self.conservatism_coef * conservative_obj
        opti.minimize(objective)
        self.problem = opti.to_function("F", [x0, x_prev, u, A, B, c, mean, precision], [x, u, objective])
        self.opti = opti


def quad_cost(x, u, x_target, Q, R):
    objective = 0
    for t in range(u.shape[0]):
        objective += quad_form((x[t + 1, :] - x_target).T, Q) + quad_form(u[t, :], R)
    objective += quad_form((x[t + 1, :] - x_target).T, Q)
    return objective


def reset_to_state(env, state):
    env_c = deepcopy(env)
    env_c.reset()
    env_c.unwrapped.state = np.array(state, dtype=np.float64)
    return env_c, env_c.unwrapped._get_obs()


def ground_truth_trajectory(env, ini_state, actions):
    env_c, ini_obs = reset_to_state(env, ini_state)
    obss = [ini_obs]
    rewards = []
    for a in actions:
        obs, reward, _, _, _ = env_c.step(a)
        obss.append(obs)
        rewards.append(reward)
    return np.vstack(obss), np.array(rewards, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-n", type=int, default=30, help="30x30=900 matches exact thesis grid")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--sigmas", type=str, default="0.0,0.02,0.05,0.10")
    parser.add_argument("--lambdas", type=str, default="0.0,0.0001,0.0005,0.001,0.005,0.01,0.05,0.1,0.5,1.0")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    torch.set_num_threads(2)
    here = Path(__file__).resolve().parent
    model_path = here.parent / "exploitation" / "model_state_spatialized.th"
    with open(model_path, "rb") as f:
        model = torch.load(f, weights_only=False, map_location="cpu")

    env = gym.make("Pendulum-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    Q = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.1]])
    R = np.array([[0.001]])
    x_target = np.array([[1.0, 0.0, 0.0]])
    cost_kwargs = {"x_target": x_target, "Q": Q, "R": R}

    theta_grid = np.linspace(0.0, 2.0 * np.pi, args.grid_n)
    thetadot_grid = np.linspace(-8.0, 8.0, args.grid_n)
    X, Y = np.meshgrid(theta_grid, thetadot_grid)
    ref_states = np.column_stack([X.ravel(), Y.ravel()])

    sigmas = [float(v) for v in args.sigmas.split(",") if v.strip()]
    lambdas = [float(v) for v in args.lambdas.split(",") if v.strip()]

    out_path = Path(args.out) if args.out else here / "results_E2_mpc_noise.json"
    all_results = {}

    for sigma in sigmas:
        sigma_key = f"sigma_{sigma:.2f}"
        all_results[sigma_key] = {}
        # Fixed noise realization per (sigma, state) across all lambdas for paired comparison
        rng = np.random.default_rng(42)
        noise_table = rng.normal(0.0, sigma, size=(len(ref_states), state_dim)) if sigma > 0 else np.zeros((len(ref_states), state_dim))

        for lam in lambdas:
            controller = QuietSQPController(
                model=model,
                state_dim=state_dim,
                action_dim=action_dim,
                horizon=args.horizon,
                state_constraints=[],
                action_constraints=[
                    LinearConstraint(np.array([[1]]), np.array([[2]]), sense="leq"),
                    LinearConstraint(np.array([[1]]), np.array([[-2]]), sense="geq"),
                ],
                conservatism_coef=lam,
                task_coef=1.0,
                solver="osqp",
                error_on_fail=False,
                lin_error_tol=0.1,
                max_sqp_iters=5,
                line_search=False,
                predict_deltas=True,
            )
            controller.build_problem(quad_cost, cost_kwargs=cost_kwargs)

            pred_trajs, true_trajs, cum_costs = [], [], []
            t0 = time.perf_counter()
            for idx, s in enumerate(tqdm(ref_states, desc=f"sigma={sigma:.2f} lam={lam}", leave=False)):
                controller.reset()
                _, obs_true = reset_to_state(env, s)
                obs_in = obs_true + noise_table[idx]
                u_traj, solve_infos = controller(obs_in.reshape(-1))
                pred_traj = np.asarray(solve_infos["state_trajectory"][1:])
                true_traj, rewards = ground_truth_trajectory(env, s, u_traj)
                pred_trajs.append(pred_traj)
                true_trajs.append(true_traj[1:])
                cum_costs.append(float(-np.sum(rewards)))

            pred_trajs = np.stack(pred_trajs, axis=0)
            true_trajs = np.stack(true_trajs, axis=0)
            ae = np.abs(pred_trajs - true_trajs)
            res = {
                "grid_states": len(ref_states),
                "mean_mae": round(float(ae.mean()), 4),
                "step19_mae": round(float(ae[:, -1].mean()), 4),
                "mean_cost": round(float(np.mean(cum_costs)), 2),
                "median_cost": round(float(np.median(cum_costs)), 2),
                "runtime_sec": round(time.perf_counter() - t0, 2),
            }
            all_results[sigma_key][str(lam)] = res
            out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
            print(f"[sigma={sigma:.2f} | lam={lam}] mean_MAE={res['mean_mae']} | step19_MAE={res['step19_mae']} | cost={res['mean_cost']} | time={res['runtime_sec']}s")

    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
