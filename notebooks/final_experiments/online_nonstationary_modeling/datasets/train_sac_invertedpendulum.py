import gymnasium as gym
import gymnasium_robotics
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3 import SAC


def make_env(gravity=9.81) -> gym.Env:
    env = gym.make("Hopper-v5", max_episode_steps=500)
    env.unwrapped.model.opt.gravity[:] = [0, 0, -gravity]
    return env


variations = {
    "high-gravity": dict(gravity=20),
    "low-gravity": dict(gravity=4),
    "default": dict(gravity=9.81),
}

for v in variations:
    env = make_vec_env(make_env, n_envs=1, env_kwargs=variations[v])

    model = SAC("MlpPolicy", env, verbose=1, tensorboard_log="./logs", device="cuda")
    model.learn(total_timesteps=50_000)
    model.save(f"invertedpendulum_{v}_sac30k.zip")
