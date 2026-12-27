"""
Experiment E7 (EAAI): temporally correlated random exploration on Pendulum.
Same protocol, kCELL settings, seeds and metrics as E4, without any controller. Action sources:
  uniform      independent uniform actions (must reproduce the E4 "Uniform Exploration" runs)
  hold<h>      uniform action held for h steps
  ou<tau>      Gaussian AR(1) noise, correlation time tau steps, stationary std 1, clipped to [-2, 2]
All settings are reported; none is selected on its result.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_E4_pendulum_exploration_fixed as E4

SOURCES = ("uniform", "hold5", "hold10", "hold20", "hold40", "ou5", "ou10", "ou20", "ou40")


def run(job):
    source, seed, n_steps = job
    torch.set_num_threads(1)
    X_test, y_test = E4.build_test_grid()
    trainer = E4.OnlineTrainer(
        in_dim=4, out_dim=3, agent_cls=E4.LinearAgent, neighbor_confidence=0.95, min_points=5,
        confidence_forget=0.1, confidence_norm_steepness=3.0, confidence_destroy_th=0.3, gain_th=0.0,
        kernel_lengthscale=1.0, k_closest=5, jitter=1e-8, agent_kwargs=dict(),
    )
    env = gym.make("NeutralPendulum-v0", max_episode_steps=500)
    torch.manual_seed(seed)
    np.random.seed(seed)
    env.action_space.seed(seed)
    rng = np.random.default_rng(seed)
    trainer.reset()
    obs, _ = env.reset(seed=seed)
    state = lambda: np.array([env.unwrapped.state[0] % (2.0 * np.pi), env.unwrapped.state[1]])
    states, noise, action = [state()], rng.standard_normal(), None
    for i in range(n_steps):
        if source == "uniform":
            action = env.action_space.sample()
        elif source.startswith("hold"):
            if i % int(source[4:]) == 0:
                action = env.action_space.sample()
        else:
            rho = np.exp(-1.0 / int(source[2:]))
            noise = rho * noise + np.sqrt(1 - rho**2) * rng.standard_normal()
            action = np.array([noise], dtype=np.float32).clip(-2, 2)
        nxt, _, done, truncated, _ = env.step(action)
        trainer.learn_one(
            torch.as_tensor(np.hstack([obs, action]), dtype=torch.float32).view(1, -1),
            torch.as_tensor(nxt - obs, dtype=torch.float32).view(1, -1),
        )
        obs = nxt
        states.append(state())
        if done or truncated:
            obs, _ = env.reset()
            trainer.reset()
    pred = E4.LinearBatchPredictorWrapper(trainer).predict_batch(torch.as_tensor(X_test, dtype=torch.float32)).detach().numpy()
    curve, _ = E4.cumulative_coverage_curve(np.vstack(states), len(states))
    return dict(source=source, seed=seed, coverage_pct=float(curve[-1] * 100), test_mae=float(np.abs(pred - y_test).mean()),
                agents=int(trainer.n_agents))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", default=list(SOURCES))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default=str(Path(__file__).with_name("results_E7_rerun.json")))
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = []
        for r in ex.map(run, [(s, k, a.steps) for s in a.sources for k in a.seeds]):
            rows.append(r)
            print(r, flush=True)
            Path(a.out).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for s in a.sources:
        v = np.array([[r["coverage_pct"], r["test_mae"], r["agents"]] for r in rows if r["source"] == s])
        print(s, "mean", v.mean(0).round(4), "sd", v.std(0, ddof=1).round(4) if len(v) > 1 else "-", flush=True)


if __name__ == "__main__":
    main()
