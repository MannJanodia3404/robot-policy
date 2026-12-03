from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_curve(log_dir):
    files = sorted(Path(log_dir).glob("*monitor.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f, skiprows=1) for f in files])
    df = df.sort_values("t")                 # t = time each episode finished
    df["timesteps"] = df["l"].cumsum()       # l = episode length, r = reward
    df["reward_smooth"] = df["r"].rolling(50, min_periods=1).mean()
    return df


def main():
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, color in [("sac", "tab:blue"), ("ppo", "tab:orange")]:
        df = load_curve(Path("logs") / algo)
        if df is not None:
            ax.plot(df["timesteps"], df["reward_smooth"], color=color,
                    label=algo.upper())
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Episode reward (rolling mean of 50)")
    ax.set_title("Reacher-v5: SAC vs PPO learning curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("training_curves.png", dpi=150)
    print("Saved training_curves.png")


if __name__ == "__main__":
    main()