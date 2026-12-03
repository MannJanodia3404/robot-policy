"""Evaluate a trained policy (or a random baseline) on new Reacher targets."""
import argparse
import csv
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np
from stable_baselines3 import PPO, SAC

ENV_ID = "Reacher-v5"
SUCCESS_RADIUS_M = 0.02   # 2 cm
EVAL_SEED = 1000          # training used seed 0, so these targets are new

def load_policy(algo, env):
    if algo == "random":
        return lambda obs: env.action_space.sample()
    cls = {"sac": SAC, "ppo": PPO}[algo]
    model = cls.load(Path("models") / f"{algo}_reacher")
    return lambda obs: model.predict(obs, deterministic=True)[0]

def run_episodes(algo, episodes):
    env = gym.make(ENV_ID)
    env.action_space.seed(EVAL_SEED)
    policy = load_policy(algo, env)
    final_dists = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED + ep)   # a new target each episode
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
        final_dists.append(float(np.linalg.norm(obs[-2:])))
    env.close()
    return np.array(final_dists)
def record_video(algo, path, episodes=5):
    env = gym.make(ENV_ID, render_mode="rgb_array", width=480, height=480)
    env.action_space.seed(EVAL_SEED)
    policy = load_policy(algo, env)
    frames = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED + ep)
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            frames.append(env.render())
            done = terminated or truncated
    env.close()
    imageio.mimsave(path, frames, fps=50)
    imageio.mimsave(Path(path).with_suffix(".gif"), frames[::2], duration=40, loop=0)
    print(f"Saved {path} and a GIF")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["random", "sac", "ppo"], required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()

    dists = run_episodes(args.algo, args.episodes)
    success = 100 * np.mean(dists < SUCCESS_RADIUS_M)
    mean_cm = 100 * dists.mean()
    print(f"{args.algo.upper()}: success {success:.0f}%, "
          f"mean final distance {mean_cm:.2f} cm")

    path = Path("results.csv")
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["method", "success_rate_pct", "mean_final_distance_cm"])
        writer.writerow([args.algo, f"{success:.0f}", f"{mean_cm:.2f}"])

    if args.video:
        record_video(args.algo, f"reacher_{args.algo}.mp4")


if __name__ == "__main__":
    main()