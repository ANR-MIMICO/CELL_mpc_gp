import minari
import gymnasium as gym
import tqdm
from stable_baselines3 import SAC
from minari import DataCollector


def make_env(gravity=9.81, pole_mass=5.01859164, cart_mass=10.47197551) -> gym.Env:
    """
    Create a fresh InvertedPendulum env and apply physics changes.
    We create a new env for each variation to avoid state leakage.
    """
    env = gym.make("InvertedPendulum-v4", max_episode_steps=500)
    env.unwrapped.model.opt.gravity[:] = [0, 0, -gravity]
    env.unwrapped.model.body_mass = [0, cart_mass, pole_mass]
    return env


variations = {
    "high-gravity": dict(gravity=20),
    "low-gravity": dict(gravity=4),
    "default": dict(gravity=9.81),
}

for variation in variations:
    env = make_env(**variations[variation])
    env = DataCollector(env, record_infos=True)
    rl_model = SAC.load(f"invertedpendulum_{variation}_sac30k")

    total_episodes = 100
    dataset_id = f"inverted-pendulum/{variation}/sac-v0"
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
