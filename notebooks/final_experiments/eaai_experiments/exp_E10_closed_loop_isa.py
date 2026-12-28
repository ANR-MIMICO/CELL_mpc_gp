"""
Experiment E10 (EAAI - Item 4): Closed-Loop Constrained Receding-Horizon Adaptive MPC
for Longitudinal Vehicle Intelligent Speed Assistance (ISA).

Directly validates Appendix E in Software-in-the-Loop (SIL) simulation:
  - Nonlinear longitudinal vehicle-driver-environment plant (dt = 0.2s, 5 Hz):
      state s_t = [v_t, a_t], known map-preview context alpha_t (road grade),
      recommended speed setpoint u_t = v_t* in [4, v_max(t)].
  - Nonlinearities: quadratic aerodynamic drag, hyperbolic-tangent human throttle/braking
    compliance with actuator lag, asymmetric braking saturation.
  - 3-stage non-stationary driving mission (600 steps = 120s):
      Stage 1 (t=0..199):   Urban (v_max 14 -> 10 -> 14 m/s, nominal mass 1500 kg, responsive driver)
      Stage 2 (t=200..399): Hilly Highway + Shift (v_max 28 -> 18 m/s, heavy load 2200 kg,
                            2x aero drag headwind, +-5% grades, sluggish driver)
      Stage 3 (t=400..599): Return to Urban (v_max 14 -> 9 -> 14 m/s, Stage-1 physics -> tests retention!)
  - Receding-horizon constrained quasi-LPV OSQP MPC (T = 15 steps = 3s lookahead, re-solved every step)
    with ACTIVE speed-limit state constraint v_tau <= v_max(t+tau) + xi_tau and comfort accel bounds.
  - Compares across 5 seeds:
      1. Oracle MPC (exact local Jacobian of true current-regime dynamics)
      2. Global RLS (gamma = 1.0) + MPC
      3. Global RLS (gamma = 0.99) + MPC
      4. kCELL (cached Sigma_i^{-1}, live online updates) + Nominal MPC (lambda = 0)
      5. kCELL + Conservative MPC (k_reg = 1, lambda = 0.01)
      6. kCELL + Conservative MPC (k_reg = 5, Theorem A.3 matched, lambda = 0.01)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from casadi import Opti, horzcat

from cell.agents.linear_agent import LinearAgent
from cell.trainers.online_trainer import OnlineTrainer
from mpcell.common.utils import quad_form

DT = 0.2
G_ACC = 9.81


class CachedKCellISA(OnlineTrainer):
    """Exact mirror of OnlineTrainer with cached precision matrices and einsum distances."""

    _c = None
    _p = None

    def destroy_agent(self, agent_idxs):
        k = ~torch.isin(torch.arange(self.n_agents), agent_idxs)
        if self._c is not None:
            self._c, self._p = self._c[k], self._p[k]
        super().destroy_agent(agent_idxs)

    def _sync_cache(self):
        C = self.cov
        if self._c is None:
            self._c, self._p = C.clone(), torch.linalg.inv(C)
        else:
            m = len(self._c)
            if m > 0:
                ch = torch.where((C[:m] != self._c).flatten(1).any(1))[0]
                if len(ch):
                    self._c[ch] = C[ch]
                    self._p[ch] = torch.linalg.inv(C[ch])
            if len(C) > m:
                self._c = torch.cat([self._c, C[m:]])
                self._p = torch.cat([self._p, torch.linalg.inv(C[m:])])

    def distances(self, x_new, agents_idxs=slice(None)):
        self._sync_cache()
        diff = x_new[self.spatial_dims].view(1, -1) - self.mean[agents_idxs]
        return torch.einsum("ni,nij,nj->n", diff, self._p[agents_idxs], diff).unsqueeze(-1)

    def local_linear_batch(self, XU_np):
        """Returns (A_sa, B_u, E_alpha, c), (means_k, precs_k), weights for XU shape (H, 4)."""
        self._sync_cache()
        means = self.mean.detach().numpy().astype(np.float64)  # (N, 4)
        precs = self._p.detach().numpy().astype(np.float64)    # (N, 4, 4)
        precs = 0.5 * (precs + np.swapaxes(precs, -1, -2))
        params = torch.stack([a.theta for a in self.agents]).detach().numpy().astype(np.float64)  # (N, 5, 2)

        H = XU_np.shape[0]
        k = min(self.n_agents, self.k_closest)
        diff = XU_np[:, None, :] - means[None, :, :]  # (H, N, 4)
        d2 = np.einsum("hni,nij,hnj->hn", diff, precs, diff)
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        dk = np.take_along_axis(d2, idx, axis=1)
        order = np.argsort(dk, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        dk = np.take_along_axis(dk, order, axis=1)

        act = np.exp(-0.5 * dk / (float(self.l) ** 2))
        all_small = np.all(act < float(self.clip_eps), axis=1, keepdims=True)
        act = np.where(all_small, np.maximum(act, float(self.clip_eps)), act)
        w = act / act.sum(axis=1, keepdims=True)  # (H, k)

        local_p = np.einsum("hk,hkio->hio", w, params[idx])  # (H, 5, 2)
        # x = [v, a, alpha, u, 1], output = [dv, da]
        A_va = local_p[:, 0:2, :]  # (H, 2, 2)
        E_al = local_p[:, 2:3, :]  # (H, 1, 2)
        B_u = local_p[:, 3:4, :]   # (H, 1, 2)
        c = local_p[:, 4:5, :]     # (H, 1, 2)
        return (A_va, B_u, E_al, c), (means[idx], precs[idx]), w

    def predict_delta_fast(self, xu):
        (A_va, B_u, E_al, c), _, _ = self.local_linear_batch(xu[None, :])
        return (
            xu[0:2] @ A_va[0] + xu[3:4] @ B_u[0] + xu[2:3] @ E_al[0] + c[0, 0]
        )


class GlobalRLSISA:
    def __init__(self, forgetting=1.0):
        self.g = float(forgetting)
        self.P = np.eye(5) * 1e3
        self.W = np.zeros((5, 2))
        self.n_agents = 1

    def learn_one(self, xu, dy):
        a = np.r_[xu, 1.0]
        k = self.P @ a
        k /= self.g + a @ k
        self.W = self.W + np.outer(k, dy - a @ self.W)
        P = (self.P - np.outer(k, a @ self.P)) / self.g
        self.P = 0.5 * (P + P.T)

    def predict_delta_fast(self, xu):
        return np.r_[xu, 1.0] @ self.W

    def local_linear_batch(self, XU_np):
        H = XU_np.shape[0]
        A_va = np.broadcast_to(self.W[0:2, :], (H, 2, 2)).copy()
        E_al = np.broadcast_to(self.W[2:3, :], (H, 1, 2)).copy()
        B_u = np.broadcast_to(self.W[3:4, :], (H, 1, 2)).copy()
        c = np.broadcast_to(self.W[4:5, :], (H, 1, 2)).copy()
        means = np.zeros((H, 1, 4))
        precs = np.broadcast_to(np.eye(4), (H, 1, 4, 4)).copy()
        w = np.ones((H, 1))
        return (A_va, B_u, E_al, c), (means, precs), w


def build_mission(n_steps=600, horizon=20):
    """3-stage ISA speed-limit & road-grade mission with physically feasible decelerations for Oracle."""
    N = n_steps + horizon + 2
    v_max = np.empty(N, dtype=np.float64)
    grade = np.empty(N, dtype=np.float64)
    regime = np.empty(N, dtype=int)

    for k in range(N):
        if k < 200:
            regime[k] = 0  # Urban Stage 1
            if 95 <= k < 150:
                v_max[k] = 10.0  # 36 km/h urban zone (-4 m/s drop: feasible in 4s preview!)
            else:
                v_max[k] = 14.0  # 50 km/h urban
            grade[k] = 0.015 * np.sin(2.0 * np.pi * k / 100.0)
        elif k < 400:
            regime[k] = 1  # Hilly Highway + Heavy Payload / Headwind / Sluggish Driver Shift
            if k < 305:
                v_max[k] = 24.0  # 86 km/h highway
            else:
                v_max[k] = 18.0  # 65 km/h curve zone (-6 m/s drop: feasible in 4s preview!)
            grade[k] = 0.045 * np.sin(2.0 * np.pi * (k - 200) / 80.0) - 0.015
        else:
            regime[k] = 2  # Return to Urban (Stage-1 physics -> tests retention!)
            if 485 <= k < 545:
                v_max[k] = 10.0  # 36 km/h urban zone
            else:
                v_max[k] = 14.0  # 50 km/h urban
            grade[k] = 0.015 * np.sin(2.0 * np.pi * (k - 400) / 100.0)
    return v_max, grade, regime


def regime_params(reg):
    if reg in (0, 2):
        # Urban nominal vehicle + responsive driver
        return dict(mass=1500.0, c_aero=0.404, c_roll=0.012, kp=0.65, tau=0.60, a_scale=2.5, a_min=-4.0, a_max=2.8)
    else:
        # Highway heavy payload + headwind/roof-rack + sluggish driver
        return dict(mass=2200.0, c_aero=0.85, c_roll=0.016, kp=0.38, tau=1.00, a_scale=2.0, a_min=-3.2, a_max=2.0)


def plant_step_det(v, a, alpha, u, reg):
    p = regime_params(reg)
    a_resist = (p["c_aero"] / p["mass"]) * (v ** 2) + p["c_roll"] * G_ACC + G_ACC * alpha
    a_drv = p["a_scale"] * np.tanh(p["kp"] * (u - v) / p["a_scale"])
    a_cmd = np.clip(a_drv - a_resist, p["a_min"], p["a_max"])
    a_next = a + (DT / p["tau"]) * (a_cmd - a)
    v_next = max(0.0, v + DT * 0.5 * (a + a_next))
    return np.array([v_next - v, a_next - a], dtype=np.float64)


def oracle_linear_batch(XU_np, regs):
    """Exact finite-difference Jacobian of the true current-regime plant along the horizon."""
    H = XU_np.shape[0]
    A_va = np.zeros((H, 2, 2))
    B_u = np.zeros((H, 1, 2))
    E_al = np.zeros((H, 1, 2))
    c = np.zeros((H, 1, 2))
    eps = 1e-5
    for t in range(H):
        v, a, al, u = XU_np[t]
        r = int(regs[t])
        f0 = plant_step_det(v, a, al, u, r)
        J = np.zeros((4, 2))
        for j in range(4):
            xp = XU_np[t].copy(); xp[j] += eps
            xm = XU_np[t].copy(); xm[j] -= eps
            J[j] = (plant_step_det(*xp, r) - plant_step_det(*xm, r)) / (2 * eps)
        A_va[t] = J[0:2]
        E_al[t] = J[2:3]
        B_u[t] = J[3:4]
        c[t, 0] = f0 - XU_np[t] @ J
    return (A_va, B_u, E_al, c)


class ConstrainedISAMPC:
    """Receding-horizon constrained quasi-LPV OSQP MPC for ISA speed recommendation."""

    def __init__(self, horizon=15, lam=0.0, k_reg=1):
        self.H = horizon
        self.lam = float(lam)
        self.k_reg = int(k_reg)
        self._build()

    def _build(self):
        H = self.H
        opti = Opti("conic")
        opti.solver("osqp", {
            "error_on_fail": False, "print_time": False, "osqp.verbose": False,
            "osqp.eps_abs": 1e-5, "osqp.eps_rel": 1e-5, "osqp.max_iter": 4000,
        })

        x0 = opti.parameter(2)         # [v0, a0]
        u_prev0 = opti.parameter(1)    # previous applied setpoint
        v_max_p = opti.parameter(H)    # legal speed limit preview (tau = 1..H)
        v_ref_p = opti.parameter(H)    # eco-cruise target preview
        alpha_p = opti.parameter(H)    # known road grade preview (tau = 0..H-1)

        A_p = opti.parameter(H, 4)     # (2x2) flattened Fortran
        B_p = opti.parameter(H, 2)     # (1x2)
        E_p = opti.parameter(H, 2)     # (1x2)
        c_p = opti.parameter(H, 2)     # (1x2)
        mu_p = opti.parameter(H, 4)    # conservative center in (v, a, alpha, u)
        P_p = opti.parameter(H, 16)    # conservative precision (4x4)

        x = opti.variable(H + 1, 2)    # [v, a]
        u = opti.variable(H, 1)        # recommended speed v*
        xi_v = opti.variable(H, 1)     # speed-limit soft-constraint slack >= 0
        xi_a = opti.variable(H, 1)     # comfort acceleration slack >= 0

        opti.subject_to(x[0, :].T == x0)
        obj = 0
        for t in range(H):
            xt = x[t, :].T
            ut = u[t, :]
            At = A_p[t, :].reshape((2, 2)).T
            Bt = B_p[t, :].reshape((1, 2)).T
            Et = E_p[t, :].reshape((1, 2)).T
            ct = c_p[t, :].reshape((1, 2)).T
            opti.subject_to(x[t + 1, :] == (xt + At @ xt + Bt @ ut + Et * alpha_p[t] + ct).T)

            # Input constraints (recommended speed within [4, v_max])
            opti.subject_to(ut >= 4.0)
            opti.subject_to(ut <= v_max_p[t])

            # ACTIVE STATE CONSTRAINTS (legal speed limit + comfort acceleration)
            opti.subject_to(xi_v[t] >= 0)
            opti.subject_to(xi_a[t] >= 0)
            opti.subject_to(x[t + 1, 0] <= v_max_p[t] + xi_v[t])
            opti.subject_to(x[t + 1, 1] <= 2.2 + xi_a[t])
            opti.subject_to(x[t + 1, 1] >= -2.8 - xi_a[t])

            # Stage objective: eco-cruise speed tracking + accel/energy + smoothness + violation penalty
            dv = x[t + 1, 0] - v_ref_p[t]
            du = (ut - u_prev0) if t == 0 else (ut - u[t - 1, :])
            obj = obj + 1.0 * (dv ** 2) + 0.8 * (x[t + 1, 1] ** 2) + 0.15 * (du ** 2)
            obj = obj + 250.0 * (xi_v[t] ** 2) + 120.0 * xi_v[t] + 80.0 * (xi_a[t] ** 2)

            if self.lam > 0.0:
                z = horzcat(x[t, 0], x[t, 1], alpha_p[t], ut)
                P_mat = P_p[t, :].reshape((4, 4))
                obj = obj + self.lam * quad_form((z - mu_p[t, :]).T, P_mat)

        opti.minimize(obj)
        self.fn = opti.to_function(
            "F_isa",
            [x0, u_prev0, v_max_p, v_ref_p, alpha_p, A_p, B_p, E_p, c_p, mu_p, P_p],
            [x, u, xi_v],
        )

    def plan(self, x0, u_prev0, u_warm, v_max_h, v_ref_h, alpha_h, model, oracle_regs=None, sqp_iters=3):
        H = self.H
        u_cur = np.clip(u_warm.copy(), 4.0, v_max_h[:, None])
        for _ in range(sqp_iters):
            # Rollout nominal state trajectory under model (or oracle)
            x_nom = np.empty((H + 1, 2), dtype=np.float64)
            x_nom[0] = x0
            for t in range(H):
                if oracle_regs is not None:
                    dy = plant_step_det(x_nom[t, 0], x_nom[t, 1], alpha_h[t], u_cur[t, 0], int(oracle_regs[t]))
                else:
                    dy = model.predict_delta_fast(np.array([x_nom[t, 0], x_nom[t, 1], alpha_h[t], u_cur[t, 0]]))
                x_nom[t + 1] = x_nom[t] + dy
                x_nom[t + 1, 0] = max(0.0, x_nom[t + 1, 0])

            XU = np.column_stack([x_nom[:-1, 0], x_nom[:-1, 1], alpha_h, u_cur[:, 0]])
            if oracle_regs is not None:
                (A_va, B_u, E_al, c) = oracle_linear_batch(XU, oracle_regs)
                mu_eff = np.zeros((H, 4))
                P_eff = np.broadcast_to(np.eye(4), (H, 4, 4)).copy()
            else:
                (A_va, B_u, E_al, c), (means, precs), w = model.local_linear_batch(XU)
                if self.lam > 0.0 and self.k_reg > 1 and means.shape[1] > 1:
                    P_eff = np.einsum("hk,hkij->hij", w, precs)
                    P_eff = 0.5 * (P_eff + np.swapaxes(P_eff, -1, -2))
                    rhs = np.einsum("hk,hkij,hkj->hi", w, precs, means)
                    mu_eff = np.linalg.solve(P_eff, rhs[..., None])[..., 0]
                else:
                    mu_eff = means[:, 0]
                    P_eff = precs[:, 0]

            A_flat = A_va.reshape(H, 4, order="F")
            B_flat = B_u.reshape(H, 2, order="F")
            E_flat = E_al.reshape(H, 2, order="F")
            c_flat = c.reshape(H, 2, order="F")
            P_flat = P_eff.reshape(H, 16, order="F")

            x_sol, u_sol, _ = self.fn(
                x0, float(u_prev0), v_max_h, v_ref_h, alpha_h,
                A_flat, B_flat, E_flat, c_flat, mu_eff, P_flat,
            )
            u_new = np.clip(u_sol.toarray(), 4.0, v_max_h[:, None])
            if np.max(np.abs(u_new - u_cur)) < 1e-2:
                u_cur = u_new
                break
            u_cur = 0.5 * u_cur + 0.5 * u_new
        return x_sol.toarray(), u_cur


def run_episode(job):
    method, seed, n_steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    H = 20
    warmup = 40
    v_max, grade, regime = build_mission(n_steps=n_steps, horizon=H)
    # Target speed = 0.4 m/s below legal limit -> keeps speed-limit constraint tightly active!
    v_ref = v_max - 0.4

    lam, k_reg = 0.0, 1
    if method == "kcell_kreg1":
        lam, k_reg = 0.002, 1
    elif method == "kcell_kreg5":
        lam, k_reg = 0.002, 5
    elif method == "kcell_kreg1_hi":
        lam, k_reg = 0.01, 1
    elif method == "kcell_kreg5_hi":
        lam, k_reg = 0.01, 5

    mpc = ConstrainedISAMPC(horizon=H, lam=lam, k_reg=k_reg)

    if method == "oracle":
        model = None
    elif method == "rls_1.0":
        model = GlobalRLSISA(forgetting=1.0)
    elif method == "rls_0.99":
        model = GlobalRLSISA(forgetting=0.99)
    else:
        model = CachedKCellISA(
            in_dim=4, out_dim=2, agent_cls=LinearAgent,
            neighbor_confidence=0.95, min_points=6,
            confidence_forget=0.1, confidence_norm_steepness=3.0,
            confidence_destroy_th=0.3, gain_th=0.0,
            kernel_lengthscale=1.5, k_closest=5, jitter=1e-6,
            agent_kwargs=dict(forgetting=0.99),
        )

    v, a = 10.0, 0.0
    u_prev = 10.0
    u_warm = np.full((H, 1), 12.0)

    v_hist, a_hist, u_hist = [v], [a], []
    overshoot_hist, cost_hist, pred1_err, pred15_err = [], [], [], []
    step_ms, agents_hist = [], []
    nc = [0, 0, 0]

    for t in range(n_steps):
        reg = int(regime[t])
        t0 = time.perf_counter()

        if t < warmup:
            # Safe urban excitation to initialize local experts / RLS before closing the loop
            u = float(np.clip(10.5 + 2.5 * np.sin(2.0 * np.pi * t / 18.0) + rng.normal(0, 0.4), 5.0, v_max[t] - 0.5))
            u_warm = np.full((H, 1), u)
            plan_ms = 0.0
            x_plan = None
        else:
            x0 = np.array([v, a], dtype=np.float64)
            v_max_h = v_max[t + 1 : t + 1 + H]
            v_ref_h = v_ref[t + 1 : t + 1 + H]
            alpha_h = grade[t : t + H]
            oracle_regs = regime[t : t + H] if method == "oracle" else None
            x_plan, u_seq = mpc.plan(x0, u_prev, u_warm, v_max_h, v_ref_h, alpha_h, model, oracle_regs=oracle_regs)
            u = float(np.clip(u_seq[0, 0], 4.0, v_max[t + 1]))
            u_warm = np.vstack([u_seq[1:], u_seq[-1:]])
            plan_ms = (time.perf_counter() - t0) * 1000.0

        # True noisy plant step
        xu = np.array([v, a, grade[t], u], dtype=np.float64)
        dy_det = plant_step_det(v, a, grade[t], u, reg)
        noise = np.array([0.0, rng.normal(0.0, 0.03)], dtype=np.float64)
        dy = dy_det + noise

        # Log 1-step & 15-step prediction error (after warmup, before learning on current sample)
        if t >= warmup:
            if model is not None:
                pred1 = model.predict_delta_fast(xu)
                pred1_err.append((reg, float(np.abs(pred1 - dy_det).mean())))
                # True open-loop 15-step rollout under planned u_seq
                vt, at = v, a
                gt_h = np.empty((H, 2))
                for h in range(H):
                    d_h = plant_step_det(vt, at, grade[t + h], u_seq[h, 0], int(regime[t + h]))
                    vt, at = max(0.0, vt + d_h[0]), at + d_h[1]
                    gt_h[h] = [vt, at]
                pred15_err.append((reg, float(np.abs(x_plan[1:] - gt_h).mean())))
            else:
                pred1_err.append((reg, 0.0))
                pred15_err.append((reg, 0.0))

        # Live online learning update
        t_learn0 = time.perf_counter()
        if isinstance(model, CachedKCellISA):
            info = model.learn_one(
                torch.as_tensor(xu, dtype=torch.float32).view(1, -1),
                torch.as_tensor(dy, dtype=torch.float32).view(1, -1),
            )
            nc[min(int(info["n_neighbors"]), 2)] += 1
        elif isinstance(model, GlobalRLSISA):
            model.learn_one(xu, dy)
        learn_ms = (time.perf_counter() - t_learn0) * 1000.0

        v = max(0.0, v + dy[0])
        a = a + dy[1]
        u_prev = u

        v_hist.append(v)
        a_hist.append(a)
        u_hist.append(u)
        if t >= warmup:
            over = max(0.0, v - v_max[t + 1])
            overshoot_hist.append(over)
            du_step = u - (u_hist[-2] if len(u_hist) >= 2 else u)
            # True closed-loop composite cost (tracking + accel/energy + smoothness + limit penalty)
            c_step = (v - v_ref[t + 1]) ** 2 + 0.8 * (a ** 2) + 0.15 * (du_step ** 2) + 250.0 * (over ** 2)
            cost_hist.append(c_step)
            step_ms.append(plan_ms + learn_ms)
            agents_hist.append(model.n_agents if model is not None else 0)

    over_arr = np.array(overshoot_hist)
    # Per-stage 1-step & 15-step MAE
    stage_p1 = {r: float(np.mean([e for rg, e in pred1_err if rg == r])) for r in (0, 1, 2)}
    stage_p15 = {r: float(np.mean([e for rg, e in pred15_err if rg == r])) for r in (0, 1, 2)}
    # Also first 30 steps after returning to Urban (t=400..429) -> direct retention test!
    ret_slice = [e for (rg, e) in pred1_err[400 - warmup : 430 - warmup]]
    ret_p1 = float(np.mean(ret_slice)) if ret_slice else 0.0

    out = {
        "method": method,
        "seed": seed,
        "viol_rate_pct": float(100.0 * np.mean(over_arr > 0.05)),
        "mean_overshoot": float(over_arr.mean()),
        "max_overshoot": float(over_arr.max()),
        "cl_cost_mean": float(np.mean(cost_hist)),
        "track_rmse": float(np.sqrt(np.mean((np.array(v_hist[warmup + 1 :]) - v_ref[warmup + 1 : n_steps + 1]) ** 2))),
        "pred1_all": float(np.mean([e for _, e in pred1_err])),
        "pred1_stages": stage_p1,
        "pred1_urban_return_30": ret_p1,
        "pred15_all": float(np.mean([e for _, e in pred15_err])),
        "pred15_stages": stage_p15,
        "ms_mean": float(np.mean(step_ms)),
        "ms_p95": float(np.percentile(step_ms, 95)),
        "final_agents": int(agents_hist[-1]) if agents_hist else 0,
        "loo_pct": float(100.0 * nc[2] / max(1, sum(nc))),
    }
    if seed == 42:
        out["trace"] = {
            "v": [round(x, 3) for x in v_hist],
            "a": [round(x, 3) for x in a_hist],
            "u": [round(x, 3) for x in u_hist],
            "agents": agents_hist,
            "v_max": [round(x, 3) for x in v_max[: n_steps + 1]],
            "grade": [round(x, 4) for x in grade[: n_steps + 1]],
        }
    return out


def make_figure(all_rows):
    traces = {r["method"]: r["trace"] for r in all_rows if r["seed"] == 42 and "trace" in r}
    if not traces:
        return
    t_sec = np.arange(len(traces["oracle"]["v"])) * DT

    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#666666", "pdf.fonttype": 42, "axes.grid": True,
        "grid.color": "#e5e5e5", "grid.linewidth": 0.5,
    })
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]})

    # Panel (a): Closed-loop speed trajectory vs legal speed limit
    ax = axes[0]
    ax.step(t_sec, traces["oracle"]["v_max"], where="post", color="#111111", lw=1.4, ls="--", label=r"Legal limit $v_{\max}(t)$")
    ax.plot(t_sec, traces["oracle"]["v"], color="#666666", lw=1.2, ls=":", label="Oracle MPC")
    ax.plot(t_sec, traces["rls_0.99"]["v"], color="#e67e22", lw=1.3, alpha=0.85, label=r"Global RLS ($\gamma=0.99$)")
    ax.plot(t_sec, traces["kcell_nom"]["v"], color="#257de0", lw=1.5, label=r"kCELL MPC ($\lambda=0$)")
    if "kcell_kreg5" in traces:
        ax.plot(t_sec, traces["kcell_kreg5"]["v"], color="#1b9e77", lw=1.4, label=r"kCELL MPC ($k_{\mathrm{reg}}=5$)")

    ax.axvspan(0, 40 * DT, color="#eeeeee", alpha=0.7)
    ax.axvline(200 * DT, color="#c0392b", ls="-.", lw=1.0, alpha=0.8)
    ax.axvline(400 * DT, color="#27ae60", ls="-.", lw=1.0, alpha=0.8)
    ax.text(20, 26.2, "Stage 1: Urban", fontsize=8, ha="center", color="#333333", fontweight="bold")
    ax.text(60, 26.2, "Stage 2: Hilly Highway (+payload/wind shift)", fontsize=8, ha="center", color="#c0392b", fontweight="bold")
    ax.text(100, 26.2, "Stage 3: Urban return", fontsize=8, ha="center", color="#1e8449", fontweight="bold")
    ax.set_ylabel("Vehicle speed (m/s)")
    ax.set_ylim(5, 28.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=5, fontsize=7.5, frameon=False)

    # Panel (b): Speed-limit overshoot (active constraint violations) + active kCELL agents
    ax2 = axes[1]
    vmax = np.array(traces["oracle"]["v_max"])
    for key, col, lbl in (
        ("rls_0.99", "#e67e22", r"Global RLS ($\gamma=0.99$)"),
        ("kcell_nom", "#257de0", r"kCELL ($\lambda=0$)"),
        ("kcell_kreg5", "#1b9e77", r"kCELL ($k_{\mathrm{reg}}=5$)"),
    ):
        if key in traces:
            ov = np.maximum(0.0, np.array(traces[key]["v"]) - vmax)
            ax2.plot(t_sec, ov, color=col, lw=1.3, label=lbl)
    ax2.axvline(200 * DT, color="#c0392b", ls="-.", lw=1.0, alpha=0.8)
    ax2.axvline(400 * DT, color="#27ae60", ls="-.", lw=1.0, alpha=0.8)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Speed-limit overshoot (m/s)")
    ax2.set_xlim(0, 120)
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.9)

    fig.tight_layout(pad=0.5)
    fig.savefig(FIG_OUT / "isa_closed_loop.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_OUT / 'isa_closed_loop.pdf'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--steps", type=int, default=600)
    args = p.parse_args()

    out_dir = Path(__file__).resolve().parent
    methods = ["oracle", "rls_1.0", "rls_0.99", "kcell_nom", "kcell_kreg1", "kcell_kreg5", "kcell_kreg1_hi", "kcell_kreg5_hi"]
    jobs = [(m, s, args.steps) for m in methods for s in args.seeds]
    t0 = time.perf_counter()

    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run_episode, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(
                f"[{r['method']:14s} s={r['seed']}] viol={r['viol_rate_pct']:5.1f}% "
                f"maxOv={r['max_overshoot']:.3f} cost={r['cl_cost_mean']:6.2f} "
                f"p1={r['pred1_all']:.4f} ret30={r['pred1_urban_return_30']:.4f} "
                f"p15={r['pred15_all']:.4f} ms={r['ms_mean']:4.1f} (p95={r['ms_p95']:4.1f}) ag={r['final_agents']} LOO={r['loo_pct']:.1f}%",
                flush=True,
            )

    print("\n=== SUMMARY (5 seeds, mean +- sample std) ===")
    summary = {}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        def ms(k):
            vals = [r[k] for r in sub]
            return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[m] = {k: {"mean": ms(k)[0], "std": ms(k)[1]} for k in (
            "viol_rate_pct", "mean_overshoot", "max_overshoot", "cl_cost_mean",
            "track_rmse", "pred1_all", "pred1_urban_return_30", "pred15_all",
            "ms_mean", "ms_p95", "final_agents", "loo_pct",
        )}
        print(
            f"  {m:14s} | viol={ms('viol_rate_pct')[0]:5.1f}+-{ms('viol_rate_pct')[1]:4.1f}% | "
            f"maxOv={ms('max_overshoot')[0]:.3f}+-{ms('max_overshoot')[1]:.3f} | "
            f"cost={ms('cl_cost_mean')[0]:6.2f}+-{ms('cl_cost_mean')[1]:4.2f} | "
            f"p1={ms('pred1_all')[0]:.4f} | ret30={ms('pred1_urban_return_30')[0]:.4f} | "
            f"p15={ms('pred15_all')[0]:.4f}+-{ms('pred15_all')[1]:.4f} | "
            f"ms={ms('ms_mean')[0]:4.1f} (p95={ms('ms_p95')[0]:4.1f}) | ag={ms('final_agents')[0]:.0f} | LOO={ms('loo_pct')[0]:.1f}%"
        )

    make_figure(rows)
    (out_dir / "results_E10_closed_loop_isa.json").write_text(
        json.dumps({"summary": summary, "rows": [{k: v for k, v in r.items() if k != "trace"} for r in rows], "wall_s": round(time.perf_counter() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"DONE Item 4 in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
