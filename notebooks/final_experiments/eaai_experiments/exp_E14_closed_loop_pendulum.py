"""
Experiment E14 (EAAI): closed-loop swing-up of Pendulum with models learned online.
All models learn from the same single-pass stream (30,000 steps of Ornstein-Uhlenbeck torque, as in E8; 5 seeds) and
are then used by the same receding-horizon CEM planner from the same 12 random start states with the same planner
noise. Only the model differs:
  exact           true dynamics (reference)
  kcell           frozen kCELL, without (lam=0) or with (lam=0.005) a penalty on the distance to the nearest expert
  global_rls      one frozen global linear model
  adaptive_rls    the same linear model, updated at every control step (forgetting factor 0.99)
  mlp             sequential MLP (2x128 ReLU, Adam, batch size 1, online standardization, learning rate 1e-3)
  mlp_lr*         the same MLP with another learning rate
  mlp_replay      the same MLP that stores the whole stream and trains on 32 random past samples per step
Success: |theta| < 0.2 rad during the last 2 s of the 7.5 s episode. Cost: Gymnasium Pendulum cost.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from exp_E8_pendulum_explainability import GlobalRLS, KCell, OrnsteinUhlenbeckProcess, observe, physics

H, SAMPLES, ITERS, ELITES, STEPS = 20, 96, 3, 12, 150


class MLP:
    def __init__(self, lr=1e-3, batch=1):
        self.batch, self.X, self.Y = batch, np.empty((60000, 4)), np.empty((60000, 3))
        self.net = torch.nn.Sequential(torch.nn.Linear(4, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128),
                                       torch.nn.ReLU(), torch.nn.Linear(128, 3))
        self.opt = torch.optim.Adam(self.net.parameters(), lr)
        self.n, self.stats = 0, [np.zeros(4), np.zeros(4), np.zeros(3), np.zeros(3)]

    def scale(self):
        mx, sx, my, sy = self.stats
        n = max(self.n - 1, 1)
        return mx, np.sqrt(sx / n) + 1e-6, my, np.sqrt(sy / n) + 1e-6

    def learn(self, x, y):
        self.X[self.n], self.Y[self.n] = x, y
        self.n += 1
        for i, v in ((0, x), (2, y)):
            d = v - self.stats[i]
            self.stats[i] = self.stats[i] + d / self.n
            self.stats[i + 1] = self.stats[i + 1] + d * (v - self.stats[i])
        if self.n < 10:
            return
        mx, sx, my, sy = self.scale()
        if self.batch > 1:
            i = np.random.default_rng(self.n).integers(0, self.n, self.batch)
            x, y = self.X[i], self.Y[i]
        loss = ((self.net(torch.tensor((x - mx) / sx, dtype=torch.float32))
                 - torch.tensor((y - my) / sy, dtype=torch.float32)) ** 2).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def predict(self, x):
        mx, sx, my, sy = self.scale()
        with torch.no_grad():
            return self.net(torch.tensor((x - mx) / sx, dtype=torch.float32)).double().numpy() * sy + my


def train(seed, name, n_steps):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = gym.make("Pendulum-v1", max_episode_steps=200)
    process = OrnsteinUhlenbeckProcess(theta=10, sigma=4, mu=0)
    model = dict(kcell=KCell, global_rls=GlobalRLS, adaptive_rls=GlobalRLS, mlp=MLP, mlp_lr1e4=lambda: MLP(1e-4), mlp_lr3e4=lambda: MLP(3e-4),
                 mlp_replay=lambda: MLP(batch=32))[name]()
    obs, _ = env.reset(seed=seed)
    for _ in range(n_steps):
        action = np.clip(process.sample(), -2, 2)  # torque actually applied by the environment
        nxt, _, done, truncated, _ = env.step(action)
        model.learn(np.hstack([obs, action]).astype(np.float64), (nxt - obs).astype(np.float64))
        obs = nxt
        if done or truncated:
            obs, _ = env.reset()
            if name == "kcell":
                model.t.reset()
    if not name.startswith("mlp"):
        model.freeze()
    return model


def true_step(X, u):
    return observe(*physics(np.arctan2(X[:, 1], X[:, 0]), X[:, 2], u))


def make_step(name, model):
    """step(X, u) -> next states, distance to the nearest expert."""
    if name == "exact":
        return lambda X, u: (true_step(X, u), 0.0)
    if name.startswith("mlp"):
        return lambda X, u: (X + model.predict(np.c_[X, u]), 0.0)
    if name != "kcell":
        return lambda X, u: (X + np.c_[X, u, np.ones(len(X))] @ model.W, 0.0)
    L = np.linalg.cholesky(0.5 * (model.prec + model.prec.swapaxes(1, 2))).swapaxes(1, 2)
    centers, flat, n = np.einsum("nij,nj->ni", L, model.mean), L.reshape(-1, 3), len(L)

    def step(X, u):
        Z = (X @ flat.T).reshape(len(X), n, 3) - centers
        d = (Z * Z).sum(-1)
        k = np.argpartition(d, 4, 1)[:, :5]
        dk = np.take_along_axis(d, k, 1)
        w = np.maximum(np.exp(-0.5 * dk / 4.0), 1e-8)
        w /= w.sum(1, keepdims=True)
        x = np.c_[X, u]
        return X + np.einsum("bk,bkio,bi->bo", w, model.coef[k], x, optimize=True) + np.einsum("bk,bko->bo", w, model.bias[k]), dk.min(1)

    return step


def run(job):
    seed, name, lams, n_steps = job
    torch.set_num_threads(1)
    t0 = time.time()
    model = None if name == "exact" else train(seed, name, n_steps)
    train_s = time.time() - t0
    rng = np.random.default_rng(1)
    theta0, omega0 = rng.uniform(0, 2 * np.pi, 12), rng.uniform(-4, 4, 12)
    M, out = 12, []
    for lam in lams:
        t0 = time.time()
        rng = np.random.default_rng(100 + seed)
        X, mu = observe(theta0, omega0), np.zeros((M, H))
        cost, upright, err = np.zeros(M), [], []
        step = make_step(name, model)
        if name == "adaptive_rls":
            Ws, Ps = np.repeat(model.W[None], M, 0), np.repeat(model.P[None], M, 0)
            step = lambda Z, u: (Z + np.einsum("bi,bio->bo", np.c_[Z, u, np.ones(len(Z))], np.repeat(Ws, len(Z) // M, 0)), 0.0)
        for _ in range(STEPS):
            sd = np.full((M, H), 1.5)
            for _ in range(ITERS):
                U = np.clip(mu[:, None] + sd[:, None] * rng.standard_normal((M, SAMPLES, H)), -2, 2)
                U[:, 0], U[:, 1], U[:, 2] = np.clip(mu, -2, 2), 2, -2
                Z, J = np.repeat(X, SAMPLES, 0), np.zeros(M * SAMPLES)
                for h in range(H):
                    u = U[:, :, h].ravel()
                    Z, dist = step(Z, u)
                    Z = np.clip(np.nan_to_num(Z), [-3, -3, -20], [3, 3, 20])
                    stage = (Z[:, 0] - 1) ** 2 + Z[:, 1] ** 2 + 0.1 * Z[:, 2] ** 2 + 0.001 * u**2
                    J += stage * (2 if h == H - 1 else 1) + lam * dist
                best = np.argsort(J.reshape(M, SAMPLES), 1)[:, :ELITES]
                E = np.take_along_axis(U, best[:, :, None], 1)
                mu, sd = E.mean(1), E.std(1) + 0.05
            u = np.clip(mu[:, 0], -2, 2)
            theta = np.arctan2(X[:, 1], X[:, 0])
            cost += theta**2 + 0.1 * X[:, 2] ** 2 + 0.001 * u**2
            pred, nxt = step(X, u)[0], true_step(X, u)
            err.append(np.abs(pred - nxt).mean())
            if name == "adaptive_rls":
                a = np.c_[X, u, np.ones(M)]
                for i in range(M):
                    k = Ps[i] @ a[i]
                    k /= 0.99 + a[i] @ k
                    Ws[i] += np.outer(k, nxt[i] - X[i] - a[i] @ Ws[i])
                    Ps[i] = (Ps[i] - np.outer(k, a[i] @ Ps[i])) / 0.99
                    Ps[i] = 0.5 * (Ps[i] + Ps[i].T)
            X, mu = nxt, np.c_[mu[:, 1:], np.zeros(M)]
            upright.append(np.abs(np.arctan2(X[:, 1], X[:, 0])) < 0.2)
        ok = np.array(upright)[-40:].all(0)
        out.append(dict(model=name, lam=lam, seed=seed, success=int(ok.sum()), n_starts=M, success_per_start=ok.astype(int).tolist(),
                        cost=float(cost.mean()), cost_per_start=cost.round(1).tolist(), one_step_mae=float(np.mean(err)),
                        agents=model.t.n_agents if name == "kcell" else None, train_s=round(train_s), control_s=round(time.time() - t0)))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--models", nargs="+", default=["exact", "global_rls", "adaptive_rls", "mlp", "mlp_lr3e4", "mlp_lr1e4",
                                                        "mlp_replay", "kcell"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(Path(__file__).with_name("results_E14_closed_loop_pendulum.json")))
    a = p.parse_args()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(run, (s, m, (0.0, 0.005) if m == "kcell" else (0.0,), a.steps)) for m in a.models for s in a.seeds]
        for f in as_completed(jobs):
            for r in f.result():
                rows.append(r)
                print({k: r[k] for k in ("model", "lam", "seed", "success", "cost", "one_step_mae", "agents", "train_s", "control_s")}, flush=True)
    rows.sort(key=lambda r: (r["model"], r["lam"], r["seed"]))
    Path(a.out).write_text(json.dumps(rows, indent=1))
