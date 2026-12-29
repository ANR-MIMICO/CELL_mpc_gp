"""
Fast M1 Diagnostics (Option A) using Cached(OnlineTrainer) for exact precision-matrix caching:
2. Measure exact LOO counts (n_neighbors >= 2) on Pendulum pre-training (30k steps, 5 seeds)
   and Pendulum Exploration MPC (5k steps, 4 strategies x 5 seeds).
3. Run per-rule kCELL ablation on overlapping-input non-stationary Pendulum gravity shifts
   (g = 10 -> 4 -> 20 m/s^2, 3 x 5,000 OU steps, 5 seeds).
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
sys.path.insert(0, str(REPO_ROOT / "notebooks" / "final_experiments" / "eaai_experiments"))

import gymnasium as gym
import numpy as np
import torch

import mpcell.envs
from cell.agents.linear_agent import LinearAgent
from cell.common.stats import mahalanobis2
from cell.trainers.online_trainer import OnlineTrainer
from exp_E1_kcell_ablation_sarcos import FrozenShapeLinearAgent
from mpcell.common.random_process import OrnsteinUhlenbeckProcess
from mpcell.common.utils import quad_form
from mpcell.controllers.cem_controller import CEMController
from mpcell.wrappers.batch_prediction_wrapper import LinearBatchPredictorWrapper


class CachedTrainer(OnlineTrainer):
    """Exact mirror of OnlineTrainer caching per-agent Sigma_i^{-1} across unchanged covariances."""
    _c = None
    _p = None

    def destroy_agent(self, agent_idxs):
        k = ~torch.isin(torch.arange(self.n_agents), agent_idxs)
        if self._c is not None:
            self._c, self._p = self._c[k], self._p[k]
        super().destroy_agent(agent_idxs)

    def distances(self, x_new, agents_idxs=slice(None)):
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
        diff = x_new[self.spatial_dims].view(1, -1) - self.mean[agents_idxs]
        return torch.einsum("ni,nij,nj->n", diff, self._p[agents_idxs], diff).unsqueeze(-1)


def run_pendulum_pretrain_loo(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = gym.make("Pendulum-v1", max_episode_steps=200)
    process = OrnsteinUhlenbeckProcess(theta=10, sigma=4, mu=0)
    t = CachedTrainer(
        in_dim=4, out_dim=3, agent_cls=LinearAgent, neighbor_confidence=0.95,
        min_points=5, confidence_forget=0.1, confidence_norm_steepness=3.0,
        confidence_destroy_th=0.3, gain_th=0.0, kernel_lengthscale=2.0,
        k_closest=5, jitter=1e-8, agent_kwargs=dict(), spatial_dims=[0, 1, 2],
    )
    obs, _ = env.reset(seed=seed)
    nc = [0, 0, 0]
    t0 = time.perf_counter()
    for _ in range(30000):
        action = np.clip(process.sample(), -2, 2)  # torque actually applied by the environment
        nxt, _, done, truncated, _ = env.step(action)
        x = torch.as_tensor(np.hstack([obs, action]), dtype=torch.float32).view(1, -1)
        y = torch.as_tensor(nxt - obs, dtype=torch.float32).view(1, -1)
        info = t.learn_one(x, y)
        nc[min(int(info["n_neighbors"]), 2)] += 1
        obs = nxt
        if done or truncated:
            obs, _ = env.reset()
            t.reset()
    tot = sum(nc)
    return {
        "seed": seed, "n0": nc[0], "n1": nc[1], "n2plus": nc[2], "total": tot,
        "loo_pct": 100.0 * nc[2] / tot, "agents": t.n_agents,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def vec_quad_cost(x, u, x_target, Q, R):
    state_objective = torch.vmap(quad_form, in_dims=(0, None))(x[1:] - x_target, Q).sum()
    state_objective += quad_form((x[-1:] - x_target).T, Q).sum()
    action_objective = torch.vmap(quad_form, in_dims=(0, None))(u, R).sum()
    return state_objective + action_objective


def run_pendulum_explore_loo(job):
    strategy, seed = job
    torch.set_num_threads(1)
    env_tmp = gym.make("Pendulum-v1")
    sd, ad = env_tmp.observation_space.shape[0], env_tmp.action_space.shape[0]
    s_lo, s_hi = env_tmp.observation_space.low, env_tmp.observation_space.high
    a_lo, a_hi = env_tmp.action_space.low, env_tmp.action_space.high
    cost_kwargs = {
        "x_target": torch.as_tensor([[1, 0, 0]]),
        "Q": torch.as_tensor([[1, 0, 0], [0, 1, 0], [0, 0, 0.1]]),
        "R": torch.as_tensor([[0.001]]),
    }
    trainer = CachedTrainer(
        in_dim=sd + ad, out_dim=sd, agent_cls=LinearAgent, neighbor_confidence=0.95,
        min_points=sd + ad + 1, confidence_forget=0.1, confidence_norm_steepness=3.0,
        confidence_destroy_th=0.3, gain_th=0.0, kernel_lengthscale=1.0,
        k_closest=5, jitter=1e-8, agent_kwargs=dict(),
    )
    cp = dict(
        state_dim=sd, action_dim=ad, horizon=15, cost_fn=torch.vmap(vec_quad_cost),
        cost_kwargs=cost_kwargs, state_constraints=(torch.as_tensor(s_hi), torch.as_tensor(s_lo)),
        action_constraints=(a_hi[0], a_lo[0]), population_size=100, conservatism_coef=-1,
        task_coef=0, initial_std=1.0, jitter=1e-3, predict_deltas=True,
        warmstart_with_previous=False, introspection_cost="disagreement",
    )
    warmstart = 50
    if strategy == "Disagreement":
        cp["introspection_cost"] = "disagreement"
    elif strategy == "Distance":
        cp["introspection_cost"] = "distance"
    elif strategy == "FullExploit":
        cp["conservatism_coef"] = 0
        cp["task_coef"] = 1.0
    elif strategy == "Uniform":
        cp["conservatism_coef"] = 0
        cp["task_coef"] = 1.0
        warmstart = 5000

    controller = CEMController(model=trainer, **cp)
    env = gym.make("NeutralPendulum-v0", max_episode_steps=500)
    torch.manual_seed(seed)
    np.random.seed(seed)
    env.action_space.seed(seed)
    trainer.reset()
    controller.reset()
    obs, _ = env.reset(seed=seed)

    nc = [0, 0, 0]
    t0 = time.perf_counter()
    for i in range(5000):
        if i < warmstart:
            action = env.action_space.sample()
        else:
            traj_actions, _ = controller(obs.reshape(-1))
            action = traj_actions[0].clip(env.action_space.low, env.action_space.high)
        nxt, _, done, truncated, _ = env.step(action)
        x = torch.as_tensor(np.hstack([obs, action]), dtype=torch.float32).view(1, -1)
        y = torch.as_tensor(nxt - obs, dtype=torch.float32).view(1, -1)
        info = trainer.learn_one(x, y)
        nc[min(int(info["n_neighbors"]), 2)] += 1
        obs = nxt
        if done or truncated:
            obs, _ = env.reset()
            controller.reset()
            trainer.reset()
    tot = sum(nc)
    return {
        "strategy": strategy, "seed": seed, "n0": nc[0], "n1": nc[1], "n2plus": nc[2],
        "total": tot, "loo_pct": 100.0 * nc[2] / tot, "agents": trainer.n_agents,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def make_pendulum_test_set(g_val, n_pts=3000):
    rng = np.random.default_rng(123)
    dt = 0.05
    th = rng.uniform(0, 2 * np.pi, n_pts)
    om = rng.uniform(-8, 8, n_pts)
    u = rng.uniform(-2, 2, n_pts)
    new_om = np.clip(om + dt * (1.5 * g_val * np.sin(th) + 3.0 * u), -8, 8)
    new_th = th + dt * new_om
    obs = np.stack([np.cos(th), np.sin(th), om], axis=-1)
    nxt = np.stack([np.cos(new_th), np.sin(new_th), new_om], axis=-1)
    X = np.c_[obs, u].astype(np.float32)
    Y = (nxt - obs).astype(np.float32)
    return X, Y


def eval_batch(trainer, X_np, Y_np):
    orig = trainer.agent_cls
    trainer.agent_cls = LinearAgent
    try:
        w = LinearBatchPredictorWrapper(trainer, predict_deltas=False)
        Xt = torch.as_tensor(X_np, dtype=torch.float32)
        with torch.no_grad():
            preds = torch.vstack([w.predict_batch(Xt[s : s + 512]) for s in range(0, len(Xt), 512)]).numpy()
    finally:
        trainer.agent_cls = orig
    return float(np.abs(preds - Y_np).mean())


def run_nonstat_pendulum_ablation(job):
    variant, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    gravities = (10.0, 4.0, 20.0)
    steps_per_stage = 5000

    cfg = dict(agent_cls=LinearAgent, confidence_destroy_th=0.0, gain_th=0.0, forgetting=0.99)
    if variant == "no_pruning":
        cfg["confidence_destroy_th"] = 1e9
    elif variant == "no_gain_guard":
        cfg["gain_th"] = -1e9
    elif variant == "no_rls_forgetting":
        cfg["forgetting"] = 1.0
    elif variant == "no_welford_shape":
        cfg["agent_cls"] = FrozenShapeLinearAgent
    elif variant != "full":
        raise ValueError(variant)

    t = CachedTrainer(
        in_dim=4, out_dim=3, agent_cls=cfg["agent_cls"],
        neighbor_confidence=0.95, min_points=5, confidence_forget=0.1,
        confidence_norm_steepness=3.0, confidence_destroy_th=cfg["confidence_destroy_th"],
        gain_th=cfg["gain_th"], kernel_lengthscale=1.0, k_closest=5,
        jitter=1e-8, agent_kwargs=dict(forgetting=cfg["forgetting"]),
    )

    test_sets = {g: make_pendulum_test_set(g) for g in gravities}
    stream_stages = []
    for st_idx, g in enumerate(gravities):
        env = gym.make("Pendulum-v1", max_episode_steps=200, g=g)
        process = OrnsteinUhlenbeckProcess(theta=10, sigma=4, mu=0)
        np.random.seed(100 * st_idx + seed)
        obs, _ = env.reset(seed=100 * st_idx + seed)
        xs, ys, resets = [], [], []
        for _ in range(steps_per_stage):
            a = np.clip(process.sample(), -2, 2)  # torque actually applied by the environment
            nxt, _, done, truncated, _ = env.step(a)
            xs.append(np.hstack([obs, a]).astype(np.float32))
            ys.append((nxt - obs).astype(np.float32))
            resets.append(bool(done or truncated))
            obs = nxt
            if done or truncated:
                obs, _ = env.reset()
        stream_stages.append((g, np.asarray(xs), np.asarray(ys), resets))

    nc, invalid = [0, 0, 0], 0
    stage_active_mae, stage_preq_mae, stage_post500_mae, stage_agents, stage_pruned = [], [], [], [], []
    t0 = time.perf_counter()

    for g, xs, ys, resets in stream_stages:
        preq_errs = []
        pruned_stage = 0
        t.reset()
        for i in range(steps_per_stage):
            x = torch.as_tensor(xs[i]).view(1, -1)
            y = torch.as_tensor(ys[i]).view(1, -1)
            if t.n_agents > 0:
                with torch.no_grad():
                    p = t.predict_one(x)
                preq_errs.append(float(torch.abs(p - y).mean().item()))
            info = t.learn_one(x, y)
            nc[min(int(info["n_neighbors"]), 2)] += 1
            pruned_stage += int(info.get("n_destroyed", 0))
            if resets[i]:
                t.reset()

        Xt, Yt = test_sets[g]
        stage_active_mae.append(eval_batch(t, Xt, Yt))
        stage_preq_mae.append(float(np.nanmean(preq_errs)))  # undefined predictions are counted, not averaged
        invalid += int(np.isnan(preq_errs).sum())
        stage_post500_mae.append(float(np.nanmean(preq_errs[:500])))
        stage_agents.append(int(t.n_agents))
        stage_pruned.append(pruned_stage)

    tot = sum(nc)
    return {
        "variant": variant, "seed": seed,
        "stage_active_mae": stage_active_mae,
        "mean_active_mae_postshift": float(np.mean(stage_active_mae[1:])),
        "stage_preq_mae": stage_preq_mae,
        "mean_preq_postshift": float(np.mean(stage_preq_mae[1:])),
        "post_shift_500_mae": stage_post500_mae,
        "mean_post_shift_500": float(np.mean(stage_post500_mae[1:])),
        "stage_agents": stage_agents,
        "stage_pruned": stage_pruned,
        "invalid_predictions": invalid,
        "n0": nc[0], "n1": nc[1], "n2plus": nc[2], "loo_pct": 100.0 * nc[2] / tot,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main():
    out_dir = Path(__file__).resolve().parent
    t_all = time.perf_counter()

    print("\n=== 2 & 3. PENDULUM LOO + NON-STATIONARY ABLATION (parallel, Cached) ===", flush=True)
    seeds = [42, 43, 44, 45, 46]
    strategies = ["Disagreement", "Distance", "Uniform", "FullExploit"]
    variants = ["full", "no_gain_guard", "no_rls_forgetting", "no_welford_shape", "no_pruning"]

    pretrain_res, explore_res, ablat_res = [], [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        f_pre = {ex.submit(run_pendulum_pretrain_loo, s): s for s in seeds}
        f_exp = {ex.submit(run_pendulum_explore_loo, (st, s)): (st, s) for st in strategies for s in seeds}
        f_abl = {ex.submit(run_nonstat_pendulum_ablation, (v, s)): (v, s) for v in variants for s in seeds}

        for fut in as_completed({**f_pre, **f_exp, **f_abl}):
            r = fut.result()
            if fut in f_pre:
                pretrain_res.append(r)
                print(f"  [Pretrain 30k] s={r['seed']} LOO={r['loo_pct']:.2f}% ({r['n2plus']}/{r['total']}) agents={r['agents']} ({r['elapsed_s']}s)", flush=True)
            elif fut in f_exp:
                explore_res.append(r)
                print(f"  [Explore  5k ] {r['strategy']:12s} s={r['seed']} LOO={r['loo_pct']:.2f}% ({r['n2plus']}/{r['total']}) agents={r['agents']} ({r['elapsed_s']}s)", flush=True)
            else:
                ablat_res.append(r)
                print(
                    f"  [NonStat Abl ] {r['variant']:18s} s={r['seed']} active_MAE={[round(x,4) for x in r['stage_active_mae']]} "
                    f"post500={r['mean_post_shift_500']:.4f} LOO={r['loo_pct']:.1f}% agents={r['stage_agents']} pruned={r['stage_pruned']} ({r['elapsed_s']}s)",
                    flush=True,
                )

    print("\n=== SUMMARY ===", flush=True)
    print(f"Pendulum Pretrain (30k, 5 seeds): LOO = {np.mean([r['loo_pct'] for r in pretrain_res]):.2f} +- {np.std([r['loo_pct'] for r in pretrain_res], ddof=1):.2f}%")
    for st in strategies:
        sub = [r for r in explore_res if r["strategy"] == st]
        print(f"Pendulum Explore {st:12s}: LOO = {np.mean([r['loo_pct'] for r in sub]):.2f} +- {np.std([r['loo_pct'] for r in sub], ddof=1):.2f}%")
    print("\nNon-stationary Pendulum Gravity-Shift Ablation (g=10->4->20, 5 seeds):")
    for v in variants:
        sub = [r for r in ablat_res if r["variant"] == v]
        s0 = [r["stage_active_mae"][0] for r in sub]
        s1 = [r["stage_active_mae"][1] for r in sub]
        s2 = [r["stage_active_mae"][2] for r in sub]
        p5 = [r["mean_post_shift_500"] for r in sub]
        pq = [r["mean_preq_postshift"] for r in sub]
        ag = [r["stage_agents"][-1] for r in sub]
        lo = [r["loo_pct"] for r in sub]
        pr = [sum(r["stage_pruned"]) for r in sub]
        print(
            f"  {v:18s} | g10={np.mean(s0):.4f}+-{np.std(s0,ddof=1):.4f} | "
            f"g4={np.mean(s1):.4f}+-{np.std(s1,ddof=1):.4f} | "
            f"g20={np.mean(s2):.4f}+-{np.std(s2,ddof=1):.4f} | "
            f"post500={np.mean(p5):.4f}+-{np.std(p5,ddof=1):.4f} | "
            f"preq23={np.mean(pq):.4f}+-{np.std(pq,ddof=1):.4f} | "
            f"agents={np.mean(ag):.0f}+-{np.std(ag,ddof=1):.0f} | pruned={np.mean(pr):.0f} | LOO={np.mean(lo):.1f}%"
        )

    out_path = out_dir / "results_E9_pendulum_diagnostics.json"
    out_path.write_text(json.dumps({
        "pendulum_pretrain_loo": pretrain_res,
        "pendulum_explore_loo": explore_res,
        "pendulum_nonstat_ablation": ablat_res,
        "wall_s": round(time.perf_counter() - t_all, 1),
    }, indent=2), encoding="utf-8")
    print(f"\nDONE M1 in {time.perf_counter() - t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
