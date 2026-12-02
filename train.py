"""Training pipeline for PPO on RigidBodyEnv."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from env import RigidBodyEnv


def load_monitor_rewards(log_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load episode rewards from Monitor CSV files sorted by completion time."""
    episodes: list[tuple[float, float]] = []
    for csv_path in sorted(log_dir.glob("*.monitor.csv")):
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            # First line is JSON metadata comment, second line is header (r, l, t)
            next(reader, None)
            next(reader, None)
            for row in reader:
                if not row:
                    continue
                reward = float(row[0])
                wall_time = float(row[2])
                episodes.append((wall_time, reward))

    if not episodes:
        return np.array([]), np.array([])

    episodes.sort(key=lambda item: item[0])
    rewards = np.array([r for _, r in episodes], dtype=np.float64)
    ep_indices = np.arange(1, len(rewards) + 1, dtype=np.float64)
    return ep_indices, rewards


def plot_training_curve(log_dir: Path, output_path: Path) -> None:
    """Plot raw and smoothed episode rewards and save to disk."""
    episodes, rewards = load_monitor_rewards(log_dir)
    if len(rewards) == 0:
        raise RuntimeError(f"No monitor episode logs found in {log_dir}")

    window = min(50, max(5, len(rewards) // 20))
    kernel = np.ones(window) / window
    smoothed = np.convolve(rewards, kernel, mode="valid")
    smoothed_x = episodes[window - 1 :]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.plot(episodes, rewards, color="#93c5fd", alpha=0.45, linewidth=0.9, label="Episode Reward")
    ax.plot(
        smoothed_x,
        smoothed,
        color="#1d4ed8",
        linewidth=2.2,
        label=f"Moving Average ({window} episodes)",
    )
    ax.set_title("PPO Training Reward Curve — RigidBodyEnv", fontsize=13, fontweight="bold")
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("Episode Return", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved training curve to {output_path}")


def main() -> None:
    log_dir = Path("logs")
    model_path = Path("models/ppo_rigid_body.zip")
    plot_path = Path("assets/training_curve.png")

    log_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Clear old monitor CSVs so plots reflect the current run
    for old_csv in log_dir.glob("*.monitor.csv"):
        old_csv.unlink()

    print("Validating RigidBodyEnv with SB3 check_env...")
    check_env(RigidBodyEnv(), warn=True)
    print("Environment check passed.")

    vec_env = make_vec_env(
        RigidBodyEnv,
        n_envs=4,
        seed=42,
        monitor_dir=str(log_dir),
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        seed=42,
        tensorboard_log=str(log_dir / "tb"),
    )

    total_timesteps = 150_000
    print(f"Training PPO for {total_timesteps:,} timesteps...")
    model.learn(total_timesteps=total_timesteps)
    model.save(str(model_path))
    print(f"Saved trained model to {model_path}")

    vec_env.close()
    plot_training_curve(log_dir, plot_path)


if __name__ == "__main__":
    main()
