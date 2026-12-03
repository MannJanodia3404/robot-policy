"""Train a reaching policy for the MuJoCo Reacher arm with SAC or PPO."""
import argparse
import time
from pathlib import Path

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env

ENV_ID = "Reacher-v5"
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["sac", "ppo"], required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    args = parser.parse_args()

    steps = args.steps or (100_000 if args.algo == "sac" else 300_000)
    device = args.device or ("auto" if args.algo == "sac" else "cpu")
    log_dir = Path("logs") / args.algo
    log_dir.mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    if args.algo == "sac":
        env = make_vec_env(ENV_ID, n_envs=1, seed=args.seed,
                           monitor_dir=str(log_dir))
        model = SAC("MlpPolicy", env, seed=args.seed, verbose=1, device=device,
                    tensorboard_log="logs/tensorboard")
    else:
        env = make_vec_env(ENV_ID, n_envs=4, seed=args.seed,
                           monitor_dir=str(log_dir))
        model = PPO("MlpPolicy", env, seed=args.seed, verbose=1, device=device,
                    n_steps=512, batch_size=64, learning_rate=3e-4,
                    tensorboard_log="logs/tensorboard")
    print(f"Training {args.algo.upper()} on device: {model.device}")
    start = time.time()
    model.learn(total_timesteps=steps, tb_log_name=args.algo)
    minutes = (time.time() - start) / 60

    model.save(Path("models") / f"{args.algo}_reacher")
    (log_dir / "train_time.txt").write_text(f"{minutes:.1f}\n")
    print(f"Saved after {steps} steps in {minutes:.1f} minutes")


if __name__ == "__main__":
    main()