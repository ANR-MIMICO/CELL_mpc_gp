import minari
import gymnasium as gym
import tqdm
from stable_baselines3 import SAC
from minari import DataCollector


def make_env(gravity=9.81) -> gym.Env:
    env = gym.make("Hopper-v5", max_episode_steps=500)
    env.unwrapped.model.opt.gravity[:] = [0, 0, -gravity]
    return env


variations = {
    "high-gravity": dict(gravity=20),
    "low-gravity": dict(gravity=4),
    "default": dict(gravity=9.81),
}

for variation in variations:
    env = make_env(**variations[variation])
    env = DataCollector(env, record_infos=False)
    rl_model = SAC.load(f"hopper_{variation}_sac50k")

    total_episodes = 100
    dataset_id = f"hopper-50k/{variation}/sac-v0"
    dataset = None

    if dataset_id in minari.list_local_datasets():
        dataset = minari.load_dataset(dataset_id)

    with tqdm.trange(total_episodes) as pbar:
        for episode_id in pbar:
            obs, _ = env.reset()
            while True:
                action, _ = rl_model.predict(obs, deterministic=False)
                obs, reward, terminated, truncated, infos = env.step(action)
                pbar.set_description(
                    f"terminated: {terminated}, truncated: {truncated}"
                )

                if terminated or truncated:
                    break

        if dataset is None:
            dataset = env.create_dataset(
                dataset_id=dataset_id,
                algorithm_name="sac",
                author="cblancovolle",
            )
        else:
            env.add_to_dataset(dataset)
