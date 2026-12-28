"""
Tight-OSQP (eps_abs=1e-6, eps_rel=1e-6, max_iter=10000) verification of M2 damped SQP controls
on the 15x15=225 Pendulum grid (eliminating default OSQP 1e-3 early-stopping artifacts on
ill-conditioned precision matrices).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from casadi import Opti, horzcat

from mpcell.common.utils import quad_form
from exp_E13_sqp_controls import FastFrozenKCell, FlexibleSQP, pendulum_gt, quad_cost


class TightFlexibleSQP(FlexibleSQP):
    def _build(self):
        H, sd, ad, ns = self.horizon, self.state_dim, self.action_dim, self.n_spatial
        Q = np.diag([1.0, 1.0, 0.1])
        R = np.array([[0.001 + (self.lam if self.mode == "action_reg" else 0.0)]])
        x_target = np.array([[1.0, 0.0, 0.0]])

        opti = Opti("conic")
        opti.solver(
            "osqp",
            {
                "error_on_fail": False,
                "print_time": False,
                "osqp.verbose": False,
                "osqp.eps_abs": 1e-6,
                "osqp.eps_rel": 1e-6,
                "osqp.max_iter": 10000,
            },
        )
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
            xt, ut = x[t, :].T, u[t, :].T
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
        objective = quad_cost(x, u, x_target, Q, R) + (self.lam * reg_obj if self.mode != "action_reg" else 0)
        opti.minimize(objective)
        self.problem = opti.to_function("F", [x0, A, B, c, mean, precision], [x, u, objective])


def run_job(job):
    mode, lam = job
    torch.set_num_threads(1)
    model_path = REPO_ROOT / "notebooks" / "final_experiments" / "exploitation" / "model_state_spatialized.th"
    model = torch.load(model_path, weights_only=False, map_location="cpu")
    fast = FastFrozenKCell(model)
    ctrl = TightFlexibleSQP(fast, mode, lam, horizon=20)

    theta_g = np.linspace(0.0, 2.0 * np.pi, 30)[::2]
    dtheta_g = np.linspace(-8.0, 8.0, 30)[::2]
    X, Y = np.meshgrid(theta_g, dtheta_g)
    states = np.column_stack([X.ravel(), Y.ravel()])

    t0 = time.perf_counter()
    res = {"mode": mode, "lam": lam, "n_states": len(states)}
    for variant in ("five", "conv"):
        pm, pm19, mm, mm19, gap, costs, dus = [], [], [], [], [], [], []
        for s in states:
            o = np.array([np.cos(s[0]), np.sin(s[0]), s[1]], dtype=np.float64)
            if variant == "five":
                xl, u, du = ctrl.solve_five(o)
            else:
                xl, u, du, _ = ctrl.solve_damped(o, max_iters=80, tol=1e-3)
            gt, rw = pendulum_gt(s, u)
            mr = fast.predict_trajectory(o, u)
            dp = np.abs(xl[1:] - gt[1:])
            dm = np.abs(mr[1:] - gt[1:])
            pm.append(float(dp.mean()))
            pm19.append(float(dp[-1].mean()))
            mm.append(float(dm.mean()))
            mm19.append(float(dm[-1].mean()))
            gap.append(float(np.abs(xl[1:] - mr[1:]).mean()))
            costs.append(float(-rw.sum()))
            dus.append(du)
        res[variant] = {
            "plan_mae": float(np.mean(pm)),
            "plan_mae19": float(np.mean(pm19)),
            "model_mae": float(np.mean(mm)),
            "model_mae19": float(np.mean(mm19)),
            "lin_gap": float(np.mean(gap)),
            "cost_mean": float(np.mean(costs)),
            "conv_frac_1e3": float(np.mean(np.array(dus) < 1e-3)),
            "du_median": float(np.median(dus)),
        }
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return res


def main():
    out_dir = Path(__file__).resolve().parent
    t0 = time.perf_counter()
    jobs = [
        ("kreg1", 0.0),
        ("kreg1", 0.005), ("kreg1", 0.05), ("kreg1", 1.0),
        ("kreg5", 0.005), ("kreg5", 0.05), ("kreg5", 1.0),
        ("prox_eucl", 0.05), ("prox_eucl", 1.0),
        ("prox_mahal", 0.005), ("prox_mahal", 0.05), ("prox_mahal", 1.0),
        ("action_reg", 0.5), ("action_reg", 2.0), ("action_reg", 5.0),
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            f5, fc = r["five"], r["conv"]
            print(
                f"[TIGHT] {r['mode']:10s} lam={r['lam']:<5g} ({r['elapsed_s']:5.1f}s) | "
                f"5-it: p19={f5['plan_mae19']:.4f} m19={f5['model_mae19']:.4f} cost={f5['cost_mean']:6.2f} | "
                f"conv: p19={fc['plan_mae19']:.4f} m={fc['model_mae']:.4f} m19={fc['model_mae19']:.4f} gap={fc['lin_gap']:.4f} cost={fc['cost_mean']:6.2f} c1e3={fc['conv_frac_1e3']:.2f}",
                flush=True,
            )
    rows.sort(key=lambda x: (x["mode"], x["lam"]))
    (out_dir / "results_E13_sqp_tight_tolerance.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"DONE tight OSQP in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
