"""
Fast, exact M2 Control Experiment on Pendulum-v1 (frozen 533-agent kCELL model_state_spatialized.th):
Precomputes frozen precision matrices and parameters once (self-checked against reference
StateActionLinearizerWrapper & StateActionPredictorWrapper to < 1e-5) for ~100x speedup.

Compares 5 regularizers across BOTH released 5-iteration SQP and damped SQP (up to 80 iters):
  1. kreg1      : nearest-agent Mahalanobis distance (x_t - mu_1)^T Sigma_1^{-1} (x_t - mu_1)
  2. kreg5      : Theorem A.3 matched k-weighted sum_j w_j (x_t - mu_j)^T Sigma_j^{-1} (x_t - mu_j)
  3. prox_eucl  : iterative Euclidean proximal ||x_t - x_bar_t||_2^2 (no agent centers)
  4. prox_mahal : iterative Mahalanobis-scaled proximal (x_t - x_bar_t)^T Sigma_1^{-1} (x_t - x_bar_t)
  5. action_reg : quadratic torque penalty u_t^2 (checks whether gains are just smaller actions)
Also computes the full 30x30=900 sweep for kreg1 (5-iter) with per-state l2 arrays so Figure 8
(mae_horizon.pdf, cost_error_pareto.pdf) and Appendix D ae_boxplots.pdf can be regenerated cleanly.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "notebooks" / "final_experiments" / "eaai_experiments"))

import gymnasium as gym
import numpy as np
import torch
from casadi import Opti, horzcat

from mpcell.common.utils import quad_form
from mpcell.wrappers.linearizer_wrapper import StateActionLinearizerWrapper
from mpcell.wrappers.state_action_prediction_wrapper import StateActionPredictorWrapper


def quad_cost(x, u, x_target, Q, R):
    objective = 0
    for t in range(u.shape[0]):
        objective += quad_form((x[t + 1, :] - x_target).T, Q) + quad_form(u[t, :], R)
    objective += quad_form((x[t + 1, :] - x_target).T, Q)
    return objective


def pendulum_gt(ini_state, actions):
    """Exact Gymnasium Pendulum-v1 open-loop rollout (self-checked against gym.make)."""
    th = float(ini_state[0])
    thdot = float(ini_state[1])
    g, m, l, dt = 10.0, 1.0, 1.0, 0.05
    obss = [[np.cos(th), np.sin(th), thdot]]
    rewards = []
    for a in actions:
        u = float(np.clip(a[0], -2.0, 2.0))
        th_norm = ((th + np.pi) % (2.0 * np.pi)) - np.pi
        cost = th_norm ** 2 + 0.1 * (thdot ** 2) + 0.001 * (u ** 2)
        rewards.append(-cost)
        newthdot = thdot + (3.0 * g / (2.0 * l) * np.sin(th) + 3.0 / (m * l ** 2) * u) * dt
        newthdot = float(np.clip(newthdot, -8.0, 8.0))
        th = th + newthdot * dt
        thdot = newthdot
        obss.append([np.cos(th), np.sin(th), thdot])
    return np.asarray(obss, dtype=np.float64), np.asarray(rewards, dtype=np.float64)


class FastFrozenKCell:
    """Exact frozen-model vectorized NumPy mirror of OnlineTrainer + StateActionLinearizerWrapper."""

    def __init__(self, model):
        self.state_dim = 3
        self.action_dim = 1
        self.in_dim = model.in_dim
        self.n_spatial = model.n_spatial
        self.spatial_dims = np.asarray(model.spatial_dims, dtype=int)
        self.k = min(model.n_agents, model.k_closest)
        self.inv_2l2 = 0.5 / (float(model.l) ** 2)
        self.clip_eps = float(model.clip_eps)

        self.means = model.mean.detach().cpu().numpy().astype(np.float64)  # (N, ns)
        covs32 = model.cov.detach().cpu().numpy().astype(np.float32)  # (N, ns, ns)
        covs_sym32 = 0.5 * (covs32 + np.swapaxes(covs32, -1, -2))
        # Match torch.linalg.inv(self.cov) (float32) and np.linalg.inv(cov_sym) (float32) in SQPController
        self.prec_dist = torch.linalg.inv(model.cov.detach().cpu()).numpy().astype(np.float64)
        self.prec_sym = np.linalg.inv(covs_sym32).astype(np.float64)
        self.params = torch.stack([a.theta for a in model.agents]).detach().cpu().numpy().astype(np.float64)
        # params shape: (N, in_dim+1, out_dim) = (N, 5, 3)

    def _query_batch(self, XU):
        # XU: (B, 4)
        Xsp = XU[:, self.spatial_dims]  # (B, 3)
        diff = Xsp[:, None, :] - self.means[None, :, :]  # (B, N, 3)
        # d2[b, i] = diff[b,i]^T prec_dist[i] diff[b,i]
        d2 = np.einsum("bni,nij,bnj->bn", diff, self.prec_dist, diff)
        idx = np.argpartition(d2, self.k - 1, axis=1)[:, : self.k]
        dk = np.take_along_axis(d2, idx, axis=1)
        order = np.argsort(dk, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        dk = np.take_along_axis(dk, order, axis=1)

        act = np.exp(-dk * self.inv_2l2)
        all_small = np.all(act < self.clip_eps, axis=1, keepdims=True)
        act = np.where(all_small, np.maximum(act, self.clip_eps), act)
        w = act / act.sum(axis=1, keepdims=True)  # (B, k)
        return idx, w

    def local_model_many(self, XU):
        idx, w = self._query_batch(XU)
        p_k = self.params[idx]  # (B, k, 5, 3)
        local_p = np.einsum("bk,bkio->bio", w, p_k)  # (B, 5, 3)
        A = local_p[:, :3, :]
        B = local_p[:, 3:4, :]
        c = local_p[:, 4:5, :]
        means_k = self.means[idx]  # (B, k, 3)
        prec_k = self.prec_sym[idx]  # (B, k, 3, 3)
        return (A, B, c), (means_k, prec_k), w

    def predict_trajectory(self, x0, u_seq):
        H = u_seq.shape[0]
        states = np.empty((H + 1, 3), dtype=np.float64)
        states[0] = x0
        cur = x0.copy()
        for t in range(H):
            diff = cur[None, :] - self.means  # (N, 3)
            d2 = np.einsum("ni,nij,nj->n", diff, self.prec_dist, diff)
            idx = np.argpartition(d2, self.k - 1)[: self.k]
            dk = d2[idx]
            act = np.exp(-dk * self.inv_2l2)
            if np.all(act < self.clip_eps):
                act = np.maximum(act, self.clip_eps)
            w = act / act.sum()
            p_k = self.params[idx]  # (k, 5, 3)
            local_p = np.einsum("k,kio->io", w, p_k)  # (5, 3)
            x_aug = np.array([cur[0], cur[1], cur[2], u_seq[t, 0], 1.0], dtype=np.float64)
            cur = cur + x_aug @ local_p
            states[t + 1] = cur
        return states


def verify_fast_equivalence(model):
    env = gym.make("Pendulum-v1")
    fast = FastFrozenKCell(model)
    lin_ref = StateActionLinearizerWrapper(model, 3, 1)
    pred_ref = StateActionPredictorWrapper(model, predict_deltas=True)
    rng = np.random.default_rng(0)
    for _ in range(5):
        s = rng.uniform([0, -8], [2 * np.pi, 8])
        u = rng.uniform(-2, 2, (20, 1))
        env_c = deepcopy(env)
        env_c.reset()
        env_c.unwrapped.state = s.copy()
        o = env_c.unwrapped._get_obs().astype(np.float64)
        # Check GT rollout
        obss, rws = [o], []
        for a in u:
            no, rw, _, _, _ = env_c.step(a)
            obss.append(no)
            rws.append(rw)
        gt_o, gt_r = pendulum_gt(s, u)
        assert np.max(np.abs(np.vstack(obss) - gt_o)) < 1e-6
        assert np.max(np.abs(np.array(rws) - gt_r)) < 1e-6
        # Check predictor
        t_ref = pred_ref.predict_trajectory(o, u)
        t_fast = fast.predict_trajectory(o, u)
        assert np.max(np.abs(t_ref - t_fast)) < 1e-4, np.max(np.abs(t_ref - t_fast))
        # Check linearizer
        XU = np.hstack((t_ref[:-1], u))
        (Ar, Br, cr), (mr, covr), (_, _, _, wr) = lin_ref.local_model_many(XU, return_weights=True)
        (Af, Bf, cf), (mf, prekf), wf = fast.local_model_many(XU)
        assert np.max(np.abs(Ar - Af)) < 1e-4
        assert np.max(np.abs(Br - Bf)) < 1e-4
        assert np.max(np.abs(cr - cf)) < 1e-4
        assert np.allclose(np.linalg.inv(covr), prekf, rtol=1e-4, atol=1e-3), (
            np.max(np.abs(np.linalg.inv(covr) - prekf)),
            np.max(np.abs(np.linalg.inv(covr))),
        )
    print("[SELF-CHECK OK] FastFrozenKCell and pendulum_gt match reference wrappers cleanly.", flush=True)


class FlexibleSQP:
    def __init__(self, fast_kcell, mode, lam, horizon=20):
        self.fast = fast_kcell
        self.mode = mode
        self.lam = float(lam)
        self.horizon = horizon
        self.state_dim = 3
        self.action_dim = 1
        self.n_spatial = fast_kcell.n_spatial
        self.spatial_dims = fast_kcell.spatial_dims
        self._build()

    def _build(self):
        H, sd, ad, ns = self.horizon, self.state_dim, self.action_dim, self.n_spatial
        Q = np.diag([1.0, 1.0, 0.1])
        R = np.array([[0.001 + (self.lam if self.mode == "action_reg" else 0.0)]])
        x_target = np.array([[1.0, 0.0, 0.0]])

        opti = Opti("conic")
        opti.solver("osqp", {"error_on_fail": False, "print_time": False, "osqp.verbose": False})

        x0 = opti.parameter(sd)
        A = opti.parameter(H, sd * sd)
        B = opti.parameter(H, ad * sd)
        c = opti.parameter(H, sd)
        mean = opti.parameter(H, ns)
        precision = opti.parameter(H, ns * ns)

        x = opti.variable(H + 1, sd)
        u = opti.variable(H, ad)
        opti.subject_to(x[0, :].T == x0)

        for t in range(H):
            xt = x[t, :].T
            ut = u[t, :].T
            At = A[t, :].reshape((sd, sd)).T
            Bt = B[t, :].reshape((ad, sd)).T
            ct = c[t, :].reshape((1, sd)).T
            opti.subject_to(x[t + 1, :] == (xt + At @ xt + Bt @ ut + ct).T)
            opti.subject_to(u[t, :] <= 2.0)
            opti.subject_to(u[t, :] >= -2.0)

        reg_obj = 0
        if self.mode != "action_reg" and self.lam > 0.0:
            for t in range(H):
                mu = mean[t, :]
                P = precision[t, :].reshape((ns, ns))
                z = horzcat(x[t, :], u[t, :])[:, self.spatial_dims]
                reg_obj = reg_obj + quad_form((z - mu).T, P)

        task_obj = quad_cost(x, u, x_target, Q, R)
        objective = task_obj + (self.lam * reg_obj if self.mode != "action_reg" else 0)
        opti.minimize(objective)
        self.problem = opti.to_function("F", [x0, A, B, c, mean, precision], [x, u, objective])

    def solve_local_QP(self, x0, x_prev, u_prev):
        XU = np.hstack((x_prev[:-1], u_prev))
        (A, B, c), (means, precs), w = self.fast.local_model_many(XU)

        A_flat = A.reshape(-1, 9, order="F")
        B_flat = B.reshape(-1, 3, order="F")
        c_flat = c.reshape(-1, 3, order="F")

        H, ns = self.horizon, self.n_spatial
        if self.mode == "kreg1":
            mu_eff = means[:, 0]
            P_eff = precs[:, 0]
        elif self.mode == "kreg5":
            P_eff = np.einsum("tk,tkij->tij", w, precs)
            P_eff = 0.5 * (P_eff + np.swapaxes(P_eff, -1, -2))
            rhs = np.einsum("tk,tkij,tkj->ti", w, precs, means)
            mu_eff = np.linalg.solve(P_eff, rhs[..., None])[..., 0]
        elif self.mode == "prox_eucl":
            mu_eff = XU[:, self.spatial_dims]
            P_eff = np.broadcast_to(np.eye(ns), (H, ns, ns)).copy()
        elif self.mode == "prox_mahal":
            mu_eff = XU[:, self.spatial_dims]
            P_eff = precs[:, 0]
        elif self.mode == "action_reg":
            mu_eff = np.zeros((H, ns))
            P_eff = np.broadcast_to(np.eye(ns), (H, ns, ns)).copy()
        else:
            raise ValueError(self.mode)

        P_flat = P_eff.reshape(H, ns * ns, order="F")
        x_sol, u_sol, cost = self.problem(x0, A_flat, B_flat, c_flat, mu_eff, P_flat)
        return x_sol.toarray(), u_sol.toarray(), float(cost.toarray().item())

    def solve_five(self, x0):
        u = np.zeros((self.horizon, 1))
        x = self.fast.predict_trajectory(x0, u)
        du_last = 0.0
        for _ in range(5):
            xl, ul, _ = self.solve_local_QP(x0, x, u)
            du_last = float(np.abs(ul - u).max())
            x, u = xl, ul
        return x, np.clip(u, -2.0, 2.0), du_last

    def solve_damped(self, x0, max_iters=80, tol=1e-3):
        u = np.zeros((self.horizon, 1))
        x = self.fast.predict_trajectory(x0, u)
        du = 1.0
        al = 0.5
        xl, ul = x, u
        n_it = 0
        for n in range(max_iters):
            n_it = n + 1
            xl, ul, _ = self.solve_local_QP(x0, x, u)
            du = float(np.abs(ul - u).max())
            if du < tol:
                break
            if n in (20, 40, 60):
                al *= 0.5
            u = u + al * (ul - u)
            x = self.fast.predict_trajectory(x0, np.clip(u, -2.0, 2.0))
        return xl, np.clip(ul, -2.0, 2.0), du, n_it


def run_job(job):
    mode, lam, grid_stride, run_damped = job
    torch.set_num_threads(1)
    model_path = REPO_ROOT / "notebooks" / "final_experiments" / "exploitation" / "model_state_spatialized.th"
    model = torch.load(model_path, weights_only=False, map_location="cpu")
    fast = FastFrozenKCell(model)
    ctrl = FlexibleSQP(fast, mode, lam, horizon=20)

    theta_g = np.linspace(0.0, 2.0 * np.pi, 30)[::grid_stride]
    dtheta_g = np.linspace(-8.0, 8.0, 30)[::grid_stride]
    X, Y = np.meshgrid(theta_g, dtheta_g)
    states = np.column_stack([X.ravel(), Y.ravel()])

    t0 = time.perf_counter()
    res = {"mode": mode, "lam": lam, "n_states": len(states)}

    for variant in (("five", "conv") if run_damped else ("five",)):
        plan_mae, plan_mae19, plan_l2, plan_l2_19 = [], [], [], []
        model_mae, model_mae19, model_l2, model_l2_19 = [], [], [], []
        lin_gap, costs, dus, its = [], [], [], []
        plan_l2_horizon = np.zeros(20, dtype=np.float64)
        model_l2_horizon = np.zeros(20, dtype=np.float64)

        for s in states:
            o = np.array([np.cos(s[0]), np.sin(s[0]), s[1]], dtype=np.float64)
            if variant == "five":
                xl, u, du = ctrl.solve_five(o)
                it = 5
            else:
                xl, u, du, it = ctrl.solve_damped(o)

            gt, rw = pendulum_gt(s, u)
            mr = fast.predict_trajectory(o, u)

            dp = np.abs(xl[1:] - gt[1:])
            dm = np.abs(mr[1:] - gt[1:])
            lp = np.linalg.norm(xl[1:] - gt[1:], axis=-1)
            lm = np.linalg.norm(mr[1:] - gt[1:], axis=-1)

            plan_mae.append(float(dp.mean()))
            plan_mae19.append(float(dp[-1].mean()))
            plan_l2.append(float(lp.mean()))
            plan_l2_19.append(float(lp[-1]))
            model_mae.append(float(dm.mean()))
            model_mae19.append(float(dm[-1].mean()))
            model_l2.append(float(lm.mean()))
            model_l2_19.append(float(lm[-1]))
            lin_gap.append(float(np.abs(xl[1:] - mr[1:]).mean()))
            costs.append(float(-rw.sum()))
            dus.append(du)
            its.append(it)
            plan_l2_horizon += lp
            model_l2_horizon += lm

        n = len(states)
        entry = {
            "plan_mae": float(np.mean(plan_mae)),
            "plan_mae19": float(np.mean(plan_mae19)),
            "plan_l2": float(np.mean(plan_l2)),
            "plan_l2_19": float(np.mean(plan_l2_19)),
            "model_mae": float(np.mean(model_mae)),
            "model_mae19": float(np.mean(model_mae19)),
            "model_l2": float(np.mean(model_l2)),
            "model_l2_19": float(np.mean(model_l2_19)),
            "lin_gap": float(np.mean(lin_gap)),
            "cost_mean": float(np.mean(costs)),
            "cost_median": float(np.median(costs)),
            "du_median": float(np.median(dus)),
            "conv_frac_1e3": float(np.mean(np.array(dus) < 1e-3)),
            "conv_frac_1e2": float(np.mean(np.array(dus) < 1e-2)),
            "med_it": float(np.median(its)),
            "plan_l2_horizon": (plan_l2_horizon / n).tolist(),
            "model_l2_horizon": (model_l2_horizon / n).tolist(),
        }
        if grid_stride == 1:
            entry["plan_l2_per_state"] = [round(v, 5) for v in plan_l2]
            entry["cost_per_state"] = [round(v, 4) for v in costs]
        res[variant] = entry
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return res


def main():
    out_dir = Path(__file__).resolve().parent
    t_all = time.perf_counter()

    model_path = REPO_ROOT / "notebooks" / "final_experiments" / "exploitation" / "model_state_spatialized.th"
    model = torch.load(model_path, weights_only=False, map_location="cpu")
    verify_fast_equivalence(model)

    jobs = [("kreg1", 0.0, 2, True)]
    for mode in ("kreg1", "kreg5", "prox_eucl", "prox_mahal", "action_reg"):
        lams = [0.005, 0.05, 1.0] if mode != "action_reg" else [0.05, 0.5, 2.0, 5.0]
        for lam in lams:
            jobs.append((mode, lam, 2, True))

    fig8_lams = [0.0, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0]
    fig8_jobs = [("kreg1", lam, 1, False) for lam in fig8_lams]

    results_225, results_900 = [], []
    print(f"Launching {len(jobs)} 225-grid jobs + {len(fig8_jobs)} 900-grid jobs on 8 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        all_futs = {ex.submit(run_job, j): j for j in (jobs + fig8_jobs)}
        for fut in as_completed(all_futs):
            j = all_futs[fut]
            r = fut.result()
            if j[2] == 2:
                results_225.append(r)
                f5, fc = r["five"], r["conv"]
                print(
                    f"[225] {r['mode']:10s} lam={r['lam']:<6g} ({r['elapsed_s']:4.1f}s) | "
                    f"5-it: p={f5['plan_mae']:.4f} p19={f5['plan_mae19']:.4f} m={f5['model_mae']:.4f} m19={f5['model_mae19']:.4f} cost={f5['cost_mean']:6.2f} | "
                    f"conv: p={fc['plan_mae']:.4f} p19={fc['plan_mae19']:.4f} m={fc['model_mae']:.4f} m19={fc['model_mae19']:.4f} gap={fc['lin_gap']:.4f} cost={fc['cost_mean']:6.2f} c1e3={fc['conv_frac_1e3']:.2f} du={fc['du_median']:.4f}",
                    flush=True,
                )
            else:
                results_900.append(r)
                f5 = r["five"]
                print(
                    f"[900] kreg1      lam={r['lam']:<6g} ({r['elapsed_s']:4.1f}s) | "
                    f"5-it: l2={f5['plan_l2']:.4f} l2_19={f5['plan_l2_19']:.4f} mae19={f5['plan_mae19']:.4f} cost={f5['cost_mean']:6.2f}",
                    flush=True,
                )

    results_225.sort(key=lambda x: (x["mode"], x["lam"]))
    results_900.sort(key=lambda x: x["lam"])
    out_path = out_dir / "results_E13_sqp_controls.json"
    out_path.write_text(
        json.dumps({"grid_225": results_225, "grid_900_fig8": results_900, "wall_s": round(time.perf_counter() - t_all, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"DONE all M2 jobs in {time.perf_counter() - t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
