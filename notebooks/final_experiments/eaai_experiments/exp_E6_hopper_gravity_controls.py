"""
Experiment E6 (EAAI): separating gravity from policy effects on Hopper.
Streams (50 training / 10 test episodes per gravity, 9.81 -> 4 -> 20 m/s^2):
  own                          one SAC policy per gravity (protocol of the original notebook)
  default|low-gravity|high-gravity   one SAC policy used under all three gravities
  paired                       identical state-action inputs under all three gravities
Methods: kcell, aht, lwpr (optional package), rls (global linear RLS), rls99 (forgetting 0.99), persist (next obs = obs).
Needs: gymnasium[mujoco], stable-baselines3, river. Example:
  python exp_E6_hopper_gravity_controls.py --conditions own default --methods kcell rls persist --seeds 0
"""
import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
GRAVITIES = (9.81, 4.0, 20.0)
POLICIES = ("default", "low-gravity", "high-gravity")
N_EPISODES, N_TEST = 60, 10


def make_env(gravity):
    env = gym.make("Hopper-v5", max_episode_steps=500)
    env.unwrapped.model.opt.gravity[:] = [0, 0, -gravity]
    return env


def rollout(policy, gravity, seed):
    env = make_env(gravity)
    data = env.unwrapped.data
    torch.manual_seed(seed)
    episodes = []
    for k in range(N_EPISODES):
        obs, _ = env.reset(seed=seed * 1000 + k)
        X, Y, Q, done = [], [], [], False
        while not done:
            action, _ = policy.predict(obs, deterministic=False)
            Q.append(np.r_[data.qpos, data.qvel])
            nxt, _, terminated, truncated, _ = env.step(action)
            X.append(np.r_[obs, action])
            Y.append(nxt)
            obs, done = nxt, terminated or truncated
        if len(X) > 1:  # the notebook drops the last transition of each episode
            episodes.append(tuple(np.array(v[:-1], dtype=float) for v in (X, Y, Q)))
    return episodes


def replay(gravity, X, Q):
    env = make_env(gravity)
    env.reset(seed=0)
    u, Y = env.unwrapped, []
    for x, q in zip(X, Q):
        u.data.qacc_warmstart[:] = 0
        u.set_state(q[:6], q[6:])
        u.do_simulation(x[11:], u.frame_skip)
        Y.append(u._get_obs())
    return np.array(Y)


def make_streams(condition, seed):
    from stable_baselines3 import SAC

    folder = HERE.parent / "online_nonstationary_modeling" / "datasets"
    policies = {n: SAC.load(folder / f"hopper_{n}_sac50k", device="cpu") for n in POLICIES}
    if condition == "paired":
        base = rollout(policies["default"], GRAVITIES[0], 50 + seed)
        runs = [[(X, replay(g, X, Q)) for X, _, Q in base] for g in GRAVITIES]
    else:
        runs = [
            [(X, Y) for X, Y, _ in rollout(policies[POLICIES[i] if condition == "own" else condition], g, 100 * i + seed)]
            for i, g in enumerate(GRAVITIES)
        ]
    return [(r[:-N_TEST], tuple(np.vstack(v) for v in zip(*r[-N_TEST:]))) for r in runs]


class KCell:
    def __init__(self):
        from cell.agents.linear_agent import LinearAgent
        from cell.trainers.online_trainer import OnlineTrainer

        self.t = OnlineTrainer(
            in_dim=14, out_dim=11, agent_cls=LinearAgent, neighbor_confidence=0.9999999, min_points=14,
            confidence_forget=0.1, confidence_norm_steepness=3.0, confidence_destroy_th=0.0, gain_th=0.6,
            kernel_lengthscale=3.0, agent_kwargs=dict(forgetting=0.99),
        )

    def new_episode(self):
        self.t.reset()

    def predict(self, x):
        with torch.no_grad():
            return self.t.predict_one(torch.as_tensor(x).view(1, -1)).numpy()[0]

    def learn(self, x, y):
        self.t.learn_one(torch.as_tensor(x).view(1, -1), torch.as_tensor(y).view(1, -1))


class RLS:
    def __init__(self, forgetting=1.0):
        self.g, self.P, self.W = forgetting, np.eye(15) * 1e3, np.zeros((15, 11))

    def predict(self, x):
        return np.r_[x, 1.0] @ self.W

    def learn(self, x, y):
        a = np.r_[x, 1.0]
        k = self.P @ a
        k /= self.g + a @ k
        self.W = self.W + np.outer(k, y - a @ self.W)
        P = (self.P - np.outer(k, a @ self.P)) / self.g
        self.P = (P + P.T) / 2


class Persistence:
    def predict(self, x):
        return x[:11]

    def learn(self, x, y):
        pass


class HoeffdingTree:
    def __init__(self):
        from river import compose, multioutput, tree

        self.t = compose.FuncTransformer(self.d) | multioutput.RegressorChain(tree.HoeffdingAdaptiveTreeRegressor(seed=0))

    @staticmethod
    def d(x):
        return dict(enumerate(x))

    def predict(self, x):
        return np.array(list(self.t.predict_one(x).values()))

    def learn(self, x, y):
        self.t.learn_one(x, self.d(y))


class Lwpr:
    """init_D and norm_in selected on the first-gravity prequential MAE of stream own/0."""
    def __init__(self):
        from lwpr import LWPR

        t = self.t = LWPR(14, 11)
        t.init_D, t.norm_in, t.init_alpha = 0.1 * np.eye(14), 2.0 * np.ones(14), 0.01 * np.eye(14)
        t.update_D = t.meta = True
        self.predict, self.learn = t.predict, t.update


METHODS = dict(kcell=KCell, aht=HoeffdingTree, lwpr=Lwpr, rls=RLS, rls99=lambda: RLS(0.99), persist=Persistence)


def run(method, streams, max_episodes=0):
    torch.manual_seed(42)
    np.random.seed(42)
    model, matrix = METHODS[method](), []
    for episodes, _ in streams:
        for X, Y in episodes[: max_episodes or None]:
            if hasattr(model, "new_episode"):
                model.new_episode()
            for x, y in zip(X, Y):
                model.learn(x, y)
        matrix.append([float(np.abs(np.array([model.predict(x) for x in Xt]) - Yt).mean()) for _, (Xt, Yt) in streams])
    return matrix  # matrix[i][j]: test MAE on gravity j after training stage i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conditions", nargs="+", default=["own", *POLICIES, "paired"])
    p.add_argument("--methods", nargs="+", default=["kcell", "aht", "rls", "rls99", "persist"], choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--max-episodes", type=int, default=0, help="0 = all 50 training episodes per gravity")
    p.add_argument("--out", default=str(HERE / "results_E6_rerun.json"))
    a = p.parse_args()
    torch.set_num_threads(1)
    results = {}
    for condition in a.conditions:
        for seed in a.seeds:
            streams = make_streams(condition, seed)
            for method in a.methods:
                M = run(method, streams, a.max_episodes)
                results.setdefault(condition, {}).setdefault(method, {})[str(seed)] = M
                print(condition, seed, method, np.round(M, 3).tolist(), flush=True)
                Path(a.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
