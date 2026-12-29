"""
Experiment E17 (EAAI): conservative planning on Pendulum repeated with five independently trained kCELL models.
E2, E13 and E16 use one frozen model, trained on the requested torque. Here each model learns from the torque actually
applied (clipped to [-2, 2]), as in E8 and E14, with training seeds 42-46.
  sweep  900 initial states, 10 weights, released planner (nearest expert, 5 iterations, default OSQP tolerances)
  tight  225 initial states, OSQP tolerances 1e-6, 5 iterations and up to 80 damped iterations, all regularizers of E13
  noise  225 initial states, released planner, Gaussian noise on the measured angle and velocity (one draw per model)
"plan": linearized trajectory of the planner vs. true trajectory. "model": nonlinear kCELL rollout vs. true trajectory.
All +/- are sample standard deviations over the five models.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from exp_E13_sqp_controls import FastFrozenKCell, FlexibleSQP, pendulum_gt
from exp_E13_sqp_tight_tolerance import TightFlexibleSQP
from exp_E14_closed_loop_pendulum import train

SEEDS = (42, 43, 44, 45, 46)
SWEEP = (0.0, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.5, 1.0)
TIGHT = [("kreg1", 0.0), ("kreg1", 0.005), ("kreg1", 0.05), ("kreg1", 1.0), ("kreg5", 0.005), ("kreg5", 0.05), ("kreg5", 1.0),
         ("prox_eucl", 0.05), ("prox_eucl", 1.0), ("prox_mahal", 0.05), ("prox_mahal", 1.0),
         ("action_reg", 0.5), ("action_reg", 2.0), ("action_reg", 5.0), ("passive", 0.0)]
NOISE = [(s, lam) for s in (0.0, 0.02, 0.05, 0.10) for lam in (0.0, 0.05, 1.0)]


def fit(job):
    seed, folder = job
    path = Path(folder) / f"kcell_{seed}.pkl"
    if not path.exists():
        torch.set_num_threads(1)
        path.write_bytes(pickle.dumps(FastFrozenKCell(train(seed, "kcell", 30000).t)))
    return seed, len(pickle.loads(path.read_bytes()).means)


def evaluate(job):
    seed, part, mode, value, lam, folder = job
    torch.set_num_threads(1)
    t0 = time.time()
    f = pickle.loads((Path(folder) / f"kcell_{seed}.pkl").read_bytes())
    step = 1 if part == "sweep" else 2
    X, Y = np.meshgrid(np.linspace(0, 2 * np.pi, 30)[::step], np.linspace(-8, 8, 30)[::step])
    states = np.column_stack([X.ravel(), Y.ravel()])
    seen = states + value * np.random.default_rng(seed).standard_normal(states.shape) if part == "noise" else states
    c = None if mode == "passive" else (TightFlexibleSQP if part == "tight" else FlexibleSQP)(f, mode, lam)
    out = dict(seed=seed, part=part, mode=mode, sigma=value, lam=lam)
    for variant in ("five", "damped") if part == "tight" else ("five",):
        P, M, T, R, D = [], [], [], [], []
        for s, z in zip(states, seen):
            o = np.array([np.cos(z[0]), np.sin(z[0]), z[1]])
            if c is None:
                u, du = np.zeros((20, 1)), 0.0
                x = f.predict_trajectory(o, u)
            else:
                x, u, du = (c.solve_five(o) if variant == "five" else c.solve_damped(o))[:3]
            true, r = pendulum_gt(s, u)
            P.append(x[1:]), M.append(f.predict_trajectory(o, u)[1:]), T.append(true[1:]), R.append(-r), D.append(du)
        P, M, T, R = map(np.array, (P, M, T, R))
        failed = np.abs(P).max((1, 2)) > 1e6  # OSQP returns a huge placeholder when it finds no solution
        P[failed] = np.nan  # counted, and left out of the plan errors only
        l2 = np.linalg.norm(P - T, axis=-1)
        out[variant] = dict(qp_failures=failed.sum(), plan_mae19=np.nanmean(np.abs(P - T)[:, -1]), model_mae19=np.abs(M - T)[:, -1].mean(), model_mae=np.abs(M - T).mean(),
                            lin_gap=np.nanmean(np.abs(P - M)), plan_l2=np.nanmean(l2), plan_l2_19=np.nanmean(l2[:, -1]), cost=R.sum(1).mean(),
                            cost_median=np.median(R.sum(1)), converged=np.mean(np.array(D) < 1e-3))
        if part == "sweep":  # mean activation of the k nearest experts along the planned states
            Z = P.reshape(-1, 3)[:, None] - f.means[None]
            d2 = np.partition(np.einsum("bni,nij,bnj->bn", Z, f.prec_dist, Z, optimize=True), f.k - 1, 1)[:, : f.k]
            act = np.exp(-d2 * f.inv_2l2).mean(1).reshape(len(states), 20).mean(1)
            out[variant]["activation"] = act.mean()
            np.savez_compressed(Path(folder) / f"sweep_{seed}_{lam:g}.npz", l2=l2, cost=R, act=act)
        out[variant] = {k: float(v) for k, v in out[variant].items()}
    out["elapsed_s"] = round(time.time() - t0)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True, help="folder for the trained models and the arrays used in the figures")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--parts", nargs="+", default=["sweep", "noise", "tight"])
    p.add_argument("--out", default=str(Path(__file__).with_name("results_E17_planning_five_models.json")))
    a = p.parse_args()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5) as ex:
        agents = dict(ex.map(fit, [(s, a.work) for s in SEEDS]))
    print("agents", agents, flush=True)
    jobs = []
    for s in SEEDS:
        jobs += [(s, "sweep", "kreg1", 0.0, lam, a.work) for lam in SWEEP] if "sweep" in a.parts else []
        jobs += [(s, "noise", "kreg1", sig, lam, a.work) for sig, lam in NOISE] if "noise" in a.parts else []
        jobs += [(s, "tight", m, 0.0, lam, a.work) for m, lam in TIGHT] if "tight" in a.parts else []
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(evaluate, j) for j in jobs]):
            rows.append(f.result())
            print(json.dumps(rows[-1]), flush=True)
    rows.sort(key=lambda r: (r["part"], r["mode"], r["sigma"], r["lam"], r["seed"]))
    Path(a.out).write_text(json.dumps(dict(agents=agents, rows=rows), indent=1))
