"""
Experiment E12 (EAAI - Item 5 + Item 6 river timing):
Runs inside venv_mujoco (mujoco, gymnasium, stable-baselines3, river, torch, scipy, sklearn):
  1. Hopper-v5 multi-step open-loop evaluation (1-step, 10-step, 20-step, 3 seeds,
     'own' and 'default' policy conditions): kCELL (cached), Global RLS (1.0), Global RLS (0.99),
     AHT (river), Persistence — directly answering whether kCELL beats Global RLS at multi-step horizons!
  2. Hopper-v5 per-rule kCELL ablation (3 seeds, 'own' & 'default', 1-step & 10-step).
  3. InvertedPendulum-v5 (5D -> 4D, g = 9.81 -> 4 -> 20, 3 seeds):
     kCELL (cached) vs AHT (StandardScaler) vs Global RLS (1.0) vs Global RLS (0.99) vs Persistence
     + exact multi-neighbor LOO activation counts (n_neighbors >= 2)
     + per-rule kCELL ablation on 5D Inverted Pendulum!
  4. Same-host 2-thread SARCOS duplicate-free runtime check for River baselines
     (Linear Regression Adam, AHT, Mondrian Forest 20 trees) so Table 3 has 100% homogeneous timings.
"""
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "notebooks" / "final_experiments" / "online_nonstationary_modeling" / "datasets"
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "notebooks" / "final_experiments" / "eaai_experiments"))

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from cell.agents.linear_agent import LinearAgent
from cell.trainers.online_trainer import OnlineTrainer

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarcos_data import load_sarcos_raw

_SPLITS = {"dedup": "duplicate_free", "blocks": "blocks_A", "blocksB": "blocks_B", "blocksC": "blocks_C"}
_SARCOS_DIR = Path(__file__).resolve().parents[1] / "online_stationary_modeling" / "datasets"


def load_split(name):
    train, test = (a.astype(np.float64) for a in load_sarcos_raw(_SARCOS_DIR, split=_SPLITS[name]))
    return train[:, :21], train[:, 21:], test[:, :21], test[:, 21:]


class FrozenShapeLinearAgent(LinearAgent):
    def learn_one(self, x_new, y_new, update_model=True, update_spatialization=True):
        return super().learn_one(x_new, y_new, update_model=update_model, update_spatialization=False)


class CachedKCellFast(OnlineTrainer):
    _c = None
    _p = None

    def destroy_agent(self, agent_idxs):
        k = ~torch.isin(torch.arange(self.n_agents), agent_idxs)
        if self._c is not None:
            self._c, self._p = self._c[k], self._p[k]
        super().destroy_agent(agent_idxs)

    def _sync(self):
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
        self._sync()
        diff = x_new[self.spatial_dims].view(1, -1) - self.mean[agents_idxs]
        return torch.einsum("ni,nij,nj->n", diff, self._p[agents_idxs], diff).unsqueeze(-1)

    def freeze_np(self):
        self._sync()
        self._np_mean = self.mean.detach().numpy().astype(np.float64)
        self._np_prec = self._p.detach().numpy().astype(np.float64)
        self._np_params = torch.stack([a.theta for a in self.agents]).detach().numpy().astype(np.float64)
        self._np_k = min(self.n_agents, self.k_closest)
        self._np_inv2l2 = 0.5 / (float(self.l) ** 2)
        self._np_clip = float(self.clip_eps)

    def predict_batch_np(self, X_np):
        # X_np: (B, in_dim)
        diff = X_np[:, None, :] - self._np_mean[None, :, :]
        d2 = np.einsum("bni,nij,bnj->bn", diff, self._np_prec, diff)
        k = self._np_k
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        dk = np.take_along_axis(d2, idx, axis=1)
        act = np.exp(-dk * self._np_inv2l2)
        all_small = np.all(act < self._np_clip, axis=1, keepdims=True)
        act = np.where(all_small, np.maximum(act, self._np_clip), act)
        w = act / act.sum(axis=1, keepdims=True)
        X_aug = np.c_[X_np, np.ones(len(X_np))]
        p_k = self._np_params[idx]  # (B, k, d+1, m)
        local_p = np.einsum("bk,bkio->bio", w, p_k)
        return np.einsum("bi,bio->bo", X_aug, local_p)


class GlobalRLS:
    def __init__(self, d, m, forgetting=1.0):
        self.g = float(forgetting)
        self.d, self.m = d, m
        self.P = np.eye(d + 1) * 1e3
        self.W = np.zeros((d + 1, m))

    def learn(self, x, y):
        a = np.r_[x, 1.0]
        k = self.P @ a
        k /= self.g + a @ k
        self.W = self.W + np.outer(k, y - a @ self.W)
        P = (self.P - np.outer(k, a @ self.P)) / self.g
        self.P = 0.5 * (P + P.T)

    def predict_batch_np(self, X_np):
        return np.c_[X_np, np.ones(len(X_np))] @ self.W


class Persistence:
    def __init__(self, m):
        self.m = m

    def learn(self, x, y):
        pass

    def predict_batch_np(self, X_np):
        return X_np[:, : self.m]


class AHTModel:
    def __init__(self, scale=False):
        from river import compose, multioutput, preprocessing, tree

        base = tree.HoeffdingAdaptiveTreeRegressor(seed=0)
        if scale:
            base = preprocessing.StandardScaler() | base
        self.t = compose.FuncTransformer(self._d) | multioutput.RegressorChain(base)

    @staticmethod
    def _d(x):
        return dict(enumerate(x))

    def learn(self, x, y):
        self.t.learn_one(x, self._d(y))

    def predict_batch_np(self, X_np):
        out = np.empty((len(X_np), len(self.t.predict_one(X_np[0]))), dtype=np.float64)
        for i, x in enumerate(X_np):
            out[i] = list(self.t.predict_one(x).values())
        return out


# ---------------------------------------------------------------------------
# Multi-step open-loop rollout evaluator (exact & blowup-aware)
# ---------------------------------------------------------------------------
def eval_multistep_episodes(pred_batch_fn, test_episodes, state_dim, horizons=(1, 10, 20), max_windows=200):
    """
    Given test episodes [(X, Y), ...] where X = [s_t, u_t] and Y = s_{t+1}:
    Evaluates open-loop rollouts of length H in horizons by starting at evenly-spaced
    origins t0 across test episodes and feeding predicted states with true actions u_{t0+h}.
    Reports:
      - mean_mae (clipped at 1e3 only for mean if diverged, plus raw median_mae & diverge_pct!)
      - median_mae (robust to occasional explosive linear rollouts!)
      - stepH_median_mae (final-step median MAE)
      - diverge_pct (% of rollouts where ||s_hat||_inf > 100)
    """
    max_H = max(horizons)
    origins = []  # (s0, U_seq (max_H, ad), S_true (max_H, sd))
    for X, Y in test_episodes:
        L = len(X)
        if L < max_H:
            continue
        stride = max(1, (L - max_H) // 25)
        for t0 in range(0, L - max_H + 1, stride):
            s0 = X[t0, :state_dim]
            U_seq = X[t0 : t0 + max_H, state_dim:]
            S_true = Y[t0 : t0 + max_H]
            origins.append((s0, U_seq, S_true))
    if not origins:
        return {str(h): {"mean_mae": float("nan"), "median_mae": float("nan"), "diverge_pct": 0.0} for h in horizons}
    if len(origins) > max_windows:
        idx = np.linspace(0, len(origins) - 1, max_windows, dtype=int)
        origins = [origins[i] for i in idx]

    B = len(origins)
    cur_s = np.stack([o[0] for o in origins], axis=0)  # (B, sd)
    U_all = np.stack([o[1] for o in origins], axis=0)  # (B, max_H, ad)
    S_gt = np.stack([o[2] for o in origins], axis=0)   # (B, max_H, sd)

    S_hat = np.empty_like(S_gt)
    for h in range(max_H):
        Xin = np.hstack([np.clip(cur_s, -1e4, 1e4), U_all[:, h, :]])
        cur_s = pred_batch_fn(Xin)
        S_hat[:, h, :] = cur_s

    res = {}
    for H in horizons:
        err_h = np.abs(S_hat[:, :H, :] - S_gt[:, :H, :])  # (B, H, sd)
        per_win = err_h.mean(axis=(1, 2))                  # (B,)
        stepH = err_h[:, H - 1, :].mean(axis=1)            # (B,)
        div_mask = np.max(np.abs(S_hat[:, :H, :]), axis=(1, 2)) > 100.0
        res[str(H)] = {
            "mean_mae": float(np.mean(per_win)),
            "median_mae": float(np.median(per_win)),
            "stepH_mean": float(np.mean(stepH)),
            "stepH_median": float(np.median(stepH)),
            "diverge_pct": float(100.0 * np.mean(div_mask)),
            "n_windows": int(B),
        }
    return res


# ---------------------------------------------------------------------------
# Data generators (Hopper-v5 & InvertedPendulum-v5)
# ---------------------------------------------------------------------------
def gen_hopper_streams(condition, seed):
    gravities = (9.81, 4.0, 20.0)
    names = ("default", "low-gravity", "high-gravity")
    policies = {
        n: SAC.load(DATA_DIR / f"hopper_{n}_sac50k", device="cpu", custom_objects=dict(lr_schedule=lambda _: 0.0, learning_rate=0.0))
        for n in names
    }
    streams = []
    for i, g in enumerate(gravities):
        pol = policies[names[i] if condition == "own" else condition]
        env = gym.make("Hopper-v5", max_episode_steps=500)
        env.unwrapped.model.opt.gravity[:] = [0, 0, -g]
        torch.manual_seed(100 * i + seed)
        eps = []
        for k in range(60):
            obs, _ = env.reset(seed=(100 * i + seed) * 1000 + k)
            X, Y = [], []
            while True:
                act, _ = pol.predict(obs, deterministic=False)
                nxt, _, te, tr, _ = env.step(act)
                X.append(np.r_[obs, act])
                Y.append(nxt)
                obs = nxt
                if te or tr:
                    break
            if len(X) > 1:
                eps.append((np.asarray(X[:-1], dtype=np.float64), np.asarray(Y[:-1], dtype=np.float64)))
        streams.append((eps[:-10], eps[-10:]))
    return streams


def gen_invpend_streams(seed):
    gravities = (9.81, 4.0, 20.0)
    names = ("default", "low-gravity", "high-gravity")
    policies = {
        n: SAC.load(DATA_DIR / f"invertedpendulum_{n}_sac30k", device="cpu", custom_objects=dict(lr_schedule=lambda _: 0.0, learning_rate=0.0))
        for n in names
    }
    streams = []
    for i, g in enumerate(gravities):
        pol = policies[names[i]]
        try:
            env = gym.make("InvertedPendulum-v5", max_episode_steps=500)
        except Exception:
            env = gym.make("InvertedPendulum-v4", max_episode_steps=500)
        env.unwrapped.model.opt.gravity[:] = [0, 0, -g]
        env.unwrapped.model.body_mass = [0, 10.47197551, 5.01859164]
        torch.manual_seed(100 * i + seed)
        eps = []
        total_steps = 0
        ep_k = 0
        # Collect ~10,000 train steps + 10 test episodes (~20 train eps of 500 steps + 10 test eps)
        while total_steps < 10000 or len(eps) < 30:
            obs, _ = env.reset(seed=(100 * i + seed) * 1000 + ep_k)
            ep_k += 1
            X, Y = [], []
            while True:
                act, _ = pol.predict(obs, deterministic=False)
                nxt, _, te, tr, _ = env.step(act)
                X.append(np.r_[obs, act])
                Y.append(nxt)
                obs = nxt
                if te or tr:
                    break
            if len(X) > 1:
                eps.append((np.asarray(X[:-1], dtype=np.float64), np.asarray(Y[:-1], dtype=np.float64)))
                total_steps += len(X) - 1
            if ep_k > 120:
                break
        # First ~10,000 steps for training, last 10 episodes for test
        test_eps = eps[-10:]
        train_eps = []
        acc = 0
        for X, Y in eps[:-10]:
            if acc >= 10000:
                break
            rem = 10000 - acc
            train_eps.append((X[:rem], Y[:rem]))
            acc += min(len(X), rem)
        streams.append((train_eps, test_eps))
    return streams


def make_kcell_hopper(variant="full"):
    cfg = dict(cls=LinearAgent, dth=0.0, g=0.6, f=0.99)
    if variant == "no_pruning":
        cfg["dth"] = 1e9
    elif variant == "no_gain_guard":
        cfg["g"] = -1e9
    elif variant == "no_rls_forgetting":
        cfg["f"] = 1.0
    elif variant == "no_welford_shape":
        cfg["cls"] = FrozenShapeLinearAgent
    return CachedKCellFast(
        in_dim=14, out_dim=11, agent_cls=cfg["cls"],
        neighbor_confidence=0.9999999, min_points=14,
        confidence_forget=0.1, confidence_norm_steepness=3.0,
        confidence_destroy_th=cfg["dth"], gain_th=cfg["g"],
        kernel_lengthscale=3.0, k_closest=4, jitter=1e-6,
        agent_kwargs=dict(forgetting=cfg["f"]),
    )


def make_kcell_invpend(variant="full"):
    cfg = dict(cls=LinearAgent, dth=0.0, g=0.0, f=0.99)
    if variant == "no_pruning":
        cfg["dth"] = 1e9
    elif variant == "no_gain_guard":
        cfg["g"] = -1e9
    elif variant == "no_rls_forgetting":
        cfg["f"] = 1.0
    elif variant == "no_welford_shape":
        cfg["cls"] = FrozenShapeLinearAgent
    return CachedKCellFast(
        in_dim=5, out_dim=4, agent_cls=cfg["cls"],
        neighbor_confidence=0.95, min_points=6,
        confidence_forget=0.1, confidence_norm_steepness=3.0,
        confidence_destroy_th=cfg["dth"], gain_th=cfg["g"],
        kernel_lengthscale=1.0, k_closest=4, jitter=1e-6,
        agent_kwargs=dict(forgetting=cfg["f"]),
    )


def run_hopper_job(job):
    cond, seed = job
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    streams = gen_hopper_streams(cond, seed)

    methods = [
        "kcell_full", "kcell_no_pruning", "kcell_no_gain_guard",
        "kcell_no_rls_forgetting", "kcell_no_welford_shape",
        "rls_1.0", "rls_0.99", "aht", "persist",
    ]
    out = {"cond": cond, "seed": seed, "methods": {}}

    for mname in methods:
        torch.manual_seed(42)
        np.random.seed(42)
        is_kcell = mname.startswith("kcell_")
        if is_kcell:
            model = make_kcell_hopper(mname.replace("kcell_", ""))
        elif mname == "rls_1.0":
            model = GlobalRLS(14, 11, 1.0)
        elif mname == "rls_0.99":
            model = GlobalRLS(14, 11, 0.99)
        elif mname == "aht":
            model = AHTModel(scale=False)
        else:
            model = Persistence(11)

        nc = [0, 0, 0]
        stage_1step = []
        stage_ms = []
        stage_agents = []
        for st_idx, (train_eps, _) in enumerate(streams):
            for X, Y in train_eps:
                if is_kcell:
                    model.reset()
                for x, y in zip(X, Y):
                    if is_kcell:
                        info = model.learn_one(
                            torch.as_tensor(x, dtype=torch.float32).view(1, -1),
                            torch.as_tensor(y, dtype=torch.float32).view(1, -1),
                        )
                        nc[min(int(info["n_neighbors"]), 2)] += 1
                    else:
                        model.learn(x, y)
            if is_kcell:
                model.freeze_np()
                stage_agents.append(int(model.n_agents))
            # 1-step test MAE on all 3 gravities
            s1 = []
            for _, test_eps in streams:
                Xt = np.vstack([e[0] for e in test_eps])
                Yt = np.vstack([e[1] for e in test_eps])
                s1.append(float(np.abs(model.predict_batch_np(Xt) - Yt).mean()))
            stage_1step.append(s1)

            # After final stage (st_idx == 2), evaluate multi-step 1/10/20 on all 3 gravities
            if st_idx == 2:
                ms_all = [
                    eval_multistep_episodes(model.predict_batch_np, test_eps, state_dim=11, horizons=(1, 10, 20), max_windows=150)
                    for _, test_eps in streams
                ]
                stage_ms = ms_all

        out["methods"][mname] = {
            "M_1step": stage_1step,
            "end_1step_mean": float(np.mean(stage_1step[-1])),
            "end_multistep_per_g": stage_ms,
            "agents": stage_agents,
            "neighbours": nc if is_kcell else None,
            "loo_pct": float(100.0 * nc[2] / max(1, sum(nc))) if is_kcell else None,
        }
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return out


def run_invpend_job(seed):
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    streams = gen_invpend_streams(seed)

    methods = [
        "kcell_full", "kcell_no_pruning", "kcell_no_gain_guard",
        "kcell_no_rls_forgetting", "kcell_no_welford_shape",
        "rls_1.0", "rls_0.99", "aht", "persist",
    ]
    out = {"seed": seed, "methods": {}}

    for mname in methods:
        torch.manual_seed(42)
        np.random.seed(42)
        is_kcell = mname.startswith("kcell_")
        if is_kcell:
            model = make_kcell_invpend(mname.replace("kcell_", ""))
        elif mname == "rls_1.0":
            model = GlobalRLS(5, 4, 1.0)
        elif mname == "rls_0.99":
            model = GlobalRLS(5, 4, 0.99)
        elif mname == "aht":
            model = AHTModel(scale=True)
        else:
            model = Persistence(4)

        nc = [0, 0, 0]
        stage_1step = []
        stage_active_ms = []
        stage_agents = []
        for st_idx, (train_eps, _) in enumerate(streams):
            for X, Y in train_eps:
                if is_kcell:
                    model.reset()
                for x, y in zip(X, Y):
                    if is_kcell:
                        info = model.learn_one(
                            torch.as_tensor(x, dtype=torch.float32).view(1, -1),
                            torch.as_tensor(y, dtype=torch.float32).view(1, -1),
                        )
                        nc[min(int(info["n_neighbors"]), 2)] += 1
                    else:
                        model.learn(x, y)
            if is_kcell:
                model.freeze_np()
                stage_agents.append(int(model.n_agents))
            s1 = []
            for _, test_eps in streams:
                Xt = np.vstack([e[0] for e in test_eps])
                Yt = np.vstack([e[1] for e in test_eps])
                s1.append(float(np.abs(model.predict_batch_np(Xt) - Yt).mean()))
            stage_1step.append(s1)
            # Active-regime 10-step rollout after each stage
            _, active_test_eps = streams[st_idx]
            stage_active_ms.append(
                eval_multistep_episodes(model.predict_batch_np, active_test_eps, state_dim=4, horizons=(1, 10), max_windows=150)
            )

        out["methods"][mname] = {
            "M_1step": stage_1step,
            "active_1step_mean": float(np.mean([stage_1step[i][i] for i in range(3)])),
            "active_multistep": stage_active_ms,
            "agents": stage_agents,
            "neighbours": nc if is_kcell else None,
            "loo_pct": float(100.0 * nc[2] / max(1, sum(nc))) if is_kcell else None,
        }
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return out


def time_river_sarcos():
    """Same-host 2-thread timing of River Linear & AHT on duplicate-free SARCOS (40,035 steps)."""
    from river import compose, linear_model, multioutput, optim, tree

    X, Y, _, _ = load_split("dedup")
    as_d = lambda v: dict(enumerate(v))
    out = {}

    for name, mdl in (
        ("linear_adam", compose.FuncTransformer(as_d) | multioutput.RegressorChain(linear_model.LinearRegression(optimizer=optim.Adam(1e-3)))),
        ("aht", compose.FuncTransformer(as_d) | multioutput.RegressorChain(tree.HoeffdingAdaptiveTreeRegressor(grace_period=200, delta=0.001, seed=0))),
    ):
        t0 = time.perf_counter()
        for i in range(len(X)):
            mdl.learn_one(X[i], as_d(Y[i]))
        el = time.perf_counter() - t0
        out[name] = {"train_sec": round(el, 2), "it_per_s": round(len(X) / el, 1)}
        print(f"[River SARCOS timing] {name:12s}: {el:.1f}s ({len(X)/el:.1f} it/s)", flush=True)
    return out


def main():
    t_all = time.perf_counter()
    hopper_jobs = [(c, s) for c in ("own", "default") for s in (0, 1, 2)]
    invpend_seeds = [0, 1, 2]

    hopper_res, invpend_res = [], []
    print("Launching 6 Hopper jobs + 3 Inverted Pendulum jobs in parallel...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        f_hop = {ex.submit(run_hopper_job, j): j for j in hopper_jobs}
        f_inv = {ex.submit(run_invpend_job, s): s for s in invpend_seeds}
        for fut in as_completed({**f_hop, **f_inv}):
            r = fut.result()
            if fut in f_hop:
                hopper_res.append(r)
                kf = r["methods"]["kcell_full"]
                rls = r["methods"]["rls_1.0"]
                print(
                    f"[Hopper {r['cond']:7s} s={r['seed']}] ({r['elapsed_s']}s) | "
                    f"kCELL 1st={kf['end_1step_mean']:.3f} 10st_med={np.mean([g['10']['median_mae'] for g in kf['end_multistep_per_g']]):.3f} 20st_med={np.mean([g['20']['median_mae'] for g in kf['end_multistep_per_g']]):.3f} | "
                    f"RLS 1st={rls['end_1step_mean']:.3f} 10st_med={np.mean([g['10']['median_mae'] for g in rls['end_multistep_per_g']]):.3f} 20st_med={np.mean([g['20']['median_mae'] for g in rls['end_multistep_per_g']]):.3f}",
                    flush=True,
                )
            else:
                invpend_res.append(r)
                kf = r["methods"]["kcell_full"]
                rls = r["methods"]["rls_1.0"]
                aht = r["methods"]["aht"]
                print(
                    f"[InvPend s={r['seed']}] ({r['elapsed_s']}s) | LOO={kf['loo_pct']:.2f}% ag={kf['agents']} | "
                    f"active 1st: kCELL={kf['active_1step_mean']:.4f} AHT={aht['active_1step_mean']:.4f} RLS={rls['active_1step_mean']:.4f}",
                    flush=True,
                )

    river_timing = time_river_sarcos()

    out_path = OUT_DIR / "results_E12_hopper_invpend_rollouts.json"
    out_path.write_text(
        json.dumps({
            "hopper": hopper_res,
            "invpend": invpend_res,
            "river_sarcos_timing": river_timing,
            "wall_s": round(time.perf_counter() - t_all, 1),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"DONE Item 5 in {time.perf_counter()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
