"""
Experiment E8 (EAAI): do the local coefficients of kCELL match the known Pendulum physics?
kCELL (settings of `exploitation/train_model_state_spatialized.ipynb`, 30,000 steps of Ornstein-Uhlenbeck torque)
and one global RLS model are trained on the same stream, for 5 seeds.
  fidelity     sensitivities d(delta s)/d(theta, omega, u) of the frozen-weight linearization vs. the exact ones
  reliability  rank correlation between the Mahalanobis distance to the nearest agent and these errors
  prediction   one-step and 20-step open-loop MAE
Sensitivities are taken along theta because cos(theta) and sin(theta) cannot vary independently. Queries are uniform
over theta in [0, 2 pi], omega in [-8, 8], u in [-2, 2]; those that hit the speed limit |omega| = 8 are excluded.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from scipy.stats import chi2, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from cell.agents.linear_agent import LinearAgent
from cell.trainers.online_trainer import OnlineTrainer
from mpcell.common.random_process import OrnsteinUhlenbeckProcess

DT, G = 0.05, 10.0  # gymnasium Pendulum-v1: d(omega)/dt = 1.5 g sin(theta) + 3 u


def physics(theta, omega, u):
    new_omega = np.clip(omega + DT * (1.5 * G * np.sin(theta) + 3 * u), -8, 8)
    return theta + DT * new_omega, new_omega


def observe(theta, omega):
    return np.stack([np.cos(theta), np.sin(theta), omega], -1)


def delta(q):
    return observe(*physics(*q.T)) - observe(q[:, 0], q[:, 1])


def exact_sensitivity(q, h=1e-5):
    return np.stack([(delta(q + h * e) - delta(q - h * e)) / (2 * h) for e in np.eye(3)], 1)  # (n, input, output)


def to_physical(coef, theta):
    """(n, 4, 3) coefficients on (cos, sin, omega, u) -> (n, 3, 3) sensitivities to (theta, omega, u)."""
    d_theta = -np.sin(theta)[:, None] * coef[:, 0] + np.cos(theta)[:, None] * coef[:, 1]
    return np.stack([d_theta, coef[:, 2], coef[:, 3]], 1)


class KCell:
    def __init__(self):
        self.t = OnlineTrainer(
            in_dim=4, out_dim=3, agent_cls=LinearAgent, neighbor_confidence=0.95, min_points=5, confidence_forget=0.1,
            confidence_norm_steepness=3.0, confidence_destroy_th=0.3, gain_th=0.0, kernel_lengthscale=2.0, k_closest=5,
            jitter=1e-8, agent_kwargs=dict(), spatial_dims=list(np.arange(3)),
        )

    def learn(self, x, y):
        self.t.learn_one(*(torch.as_tensor(v, dtype=torch.float32).view(1, -1) for v in (x, y)))

    def freeze(self):
        t = self.t
        basis = torch.vstack([torch.zeros(4), torch.eye(4)])
        p = torch.stack([a.predict(basis) for a in t.agents]).double().numpy()  # (agents, 5, outputs)
        self.bias, self.coef = p[:, 0], p[:, 1:] - p[:, :1]
        self.mean, self.prec = t.mean.double().numpy(), np.linalg.inv(t.cov.double().numpy())

    def local(self, x):
        d = x[:, None, :3] - self.mean[None]
        m = np.einsum("nai,aij,naj->na", d, self.prec, d)
        k = np.argsort(m, 1)[:, :5]
        mk = np.take_along_axis(m, k, 1)
        w = np.maximum(np.exp(-0.5 * mk / 4.0), 1e-8)  # lengthscale 2
        w /= w.sum(1, keepdims=True)
        return np.einsum("nk,nkij->nij", w, self.coef[k]), np.einsum("nk,nkj->nj", w, self.bias[k]), mk[:, 0]


class GlobalRLS:
    def __init__(self):
        self.P, self.W = np.eye(5) * 1e3, np.zeros((5, 3))

    def learn(self, x, y):
        a = np.r_[x, 1.0]
        k = self.P @ a
        k /= 1 + a @ k
        self.W += np.outer(k, y - a @ self.W)
        self.P -= np.outer(k, a @ self.P)

    def freeze(self):
        pass

    def local(self, x):
        n = len(x)
        return np.repeat(self.W[None, :4], n, 0), np.repeat(self.W[None, 4], n, 0), np.zeros(n)


def predict(model, x):
    coef, bias, _ = model.local(x)
    return np.einsum("ni,nij->nj", x, coef) + bias


def run(job):
    seed, n_steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = gym.make("Pendulum-v1", max_episode_steps=200)
    process = OrnsteinUhlenbeckProcess(theta=10, sigma=4, mu=0)
    models = dict(kcell=KCell(), global_rls=GlobalRLS())
    obs, _ = env.reset(seed=seed)
    for _ in range(n_steps):
        action = np.clip(process.sample(), -2, 2)  # torque actually applied by the environment
        nxt, _, done, truncated, _ = env.step(action)
        x = np.hstack([obs, action])
        for m in models.values():
            m.learn(x, nxt - obs)
        obs = nxt
        if done or truncated:
            obs, _ = env.reset()
            models["kcell"].t.reset()
    rng = np.random.default_rng(0)  # same queries for all seeds
    q = rng.uniform([0, -8, -2], [2 * np.pi, 8, 2], (6000, 3))
    q = q[np.abs(q[:, 1] + DT * (1.5 * G * np.sin(q[:, 0]) + 3 * q[:, 2])) < 8 - 1e-3]
    J, Y = exact_sensitivity(q), delta(q)
    X = np.c_[observe(q[:, 0], q[:, 1]), q[:, 2]]
    s0, U = rng.uniform([0, -8], [2 * np.pi, 8], (1000, 2)), rng.uniform(-2, 2, (1000, 20))
    out, raw = dict(seed=seed, agents=models["kcell"].t.n_agents, n_queries=len(q)), dict(q=q, J=J)
    for name, m in models.items():
        m.freeze()
        coef, _, dist = m.local(X)
        Jm = to_physical(coef, q[:, 0])
        err, perr = np.abs(Jm - J), np.abs(predict(m, X) - Y).mean(1)
        r = dict(one_step_mae=float(perr.mean()), one_step_median=float(np.median(perr)), mae_all=float(err.mean()), median_all=float(np.median(err)))
        # gravity: d(d omega)/d theta; torque: d(d omega)/d u; velocity: d(d cos, d sin)/d omega
        for effect, (inp, outs) in dict(gravity=(0, [2]), torque=(2, [2]), velocity=(1, [0, 1])).items():
            e, ref = err[:, inp][:, outs], J[:, inp][:, outs]
            r[effect] = dict(mae=float(e.mean()), median_ae=float(np.median(e)), rms_exact=float(np.sqrt((ref**2).mean())),
                             within_10pct=float((e < 0.1 * np.sqrt((ref**2).mean())).mean()))
        th, om = s0.T
        obs_hat, e = observe(th, om), []
        for u in U.T:
            obs_hat = obs_hat + predict(m, np.c_[obs_hat, u])
            th, om = physics(th, om, u)
            e.append(np.abs(obs_hat - observe(th, om)).mean(1))
        r.update(rollout20_mean_mae=float(np.mean(e)), rollout20_median_mae=float(np.median(np.mean(e, 0))), rollout20_final_mae=float(np.mean(e[-1])))
        if name == "kcell":
            inside = dist <= chi2.ppf(0.95, 4)
            near, far = dist <= np.quantile(dist, 0.5), dist > np.quantile(dist, 0.9)
            r.update(rho_distance_sensitivity=float(spearmanr(dist, err.mean((1, 2)))[0]), rho_distance_prediction=float(spearmanr(dist, perr)[0]),
                     covered_share=float((dist <= chi2.ppf(0.95, 4)).mean()),
                     nearest_half=dict(mae_all=float(err[near].mean()), one_step_mae=float(perr[near].mean())),
                     farthest_tenth=dict(mae_all=float(err[far].mean()), one_step_mae=float(perr[far].mean())))
            raw.update(mean=m.mean, prec=m.prec, coef=m.coef, dist=dist)
        out[name] = r
        raw["J_" + name] = Jm
    return out, raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--out", default=str(HERE / "results_E8_rerun.json"))
    p.add_argument("--raw", default="", help="optional folder for the arrays used in the figure")
    a = p.parse_args()
    with ProcessPoolExecutor(min(5, len(a.seeds))) as ex:
        rows = []
        for r, raw in ex.map(run, [(s, a.steps) for s in a.seeds]):
            rows.append(r)
            print(json.dumps(r), flush=True)
            if a.raw:
                np.savez_compressed(Path(a.raw) / f"e8_{r['seed']}.npz", **raw)
            Path(a.out).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
