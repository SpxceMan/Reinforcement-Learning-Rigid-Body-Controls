"""Evaluate trained PPO controller against a classical PD baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from env import RigidBodyEnv


def rollout(
    env: RigidBodyEnv,
    controller: Callable[[np.ndarray, float, float], float],
    theta_0: float = 2.0,
    omega_0: float = 0.0,
) -> dict[str, np.ndarray]:
    """Run a single deterministic episode from (theta_0, omega_0)."""
    obs, info = env.reset(options={"theta": theta_0, "omega": omega_0})

    times = [0.0]
    thetas = [info["theta"]]
    omegas = [info["omega"]]
    torques = [0.0]

    for step_idx in range(1, env.max_steps + 1):
        norm_action = controller(obs, env.theta, env.omega)
        obs, _, terminated, truncated, info = env.step(
            np.array([norm_action], dtype=np.float32)
        )
        times.append(step_idx * env.dt)
        thetas.append(info["theta"])
        omegas.append(info["omega"])
        torques.append(info["torque"])
        if terminated or truncated:
            break

    return {
        "time": np.array(times, dtype=np.float64),
        "theta": np.array(thetas, dtype=np.float64),
        "omega": np.array(omegas, dtype=np.float64),
        "torque": np.array(torques, dtype=np.float64),
    }


def compute_metrics(traj: dict[str, np.ndarray], dt: float, theta_0: float) -> dict[str, float | None]:
    """Compute settling time, max overshoot, final error, and control effort."""
    time = traj["time"]
    theta = traj["theta"]
    torque = traj["torque"]

    # Settling time: earliest time after which |theta| < 0.05 rad for the rest of the episode
    within_band = np.abs(theta) < 0.05
    settling_time: float | None = None
    if within_band[-1]:
        # Walk backwards to find the last index outside the band
        outside_indices = np.where(~within_band)[0]
        if len(outside_indices) == 0:
            settling_time = float(time[0])
        else:
            last_outside = int(outside_indices[-1])
            if last_outside + 1 < len(time):
                settling_time = float(time[last_outside + 1])

    # Max overshoot past target theta=0 (opposite sign to initial disturbance)
    if theta_0 >= 0.0:
        max_overshoot = float(max(0.0, -np.min(theta)))
    else:
        max_overshoot = float(max(0.0, np.max(theta)))

    final_error = float(abs(theta[-1]))
    control_effort = float(np.sum(torque[1:] ** 2) * dt)

    return {
        "settling_time": settling_time,
        "max_overshoot": max_overshoot,
        "final_error": final_error,
        "control_effort": control_effort,
    }


def plot_comparison(
    ppo_traj: dict[str, np.ndarray],
    pd_traj: dict[str, np.ndarray],
    tau_max: float,
    output_path: Path,
) -> None:
    """Create 3-panel comparison plot of PPO vs PD control response."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True, dpi=150)

    # Panel 1: Angle
    ax = axes[0]
    ax.plot(ppo_traj["time"], ppo_traj["theta"], color="#1d4ed8", linewidth=2.2, label="PPO (RL)")
    ax.plot(pd_traj["time"], pd_traj["theta"], color="#dc2626", linewidth=1.8, linestyle="--", label="PD Baseline")
    ax.axhspan(-0.05, 0.05, color="#10b981", alpha=0.14, label=r"$\pm 0.05$ rad band")
    ax.axhline(0.0, color="#6b7280", linewidth=0.9, linestyle=":")
    ax.set_ylabel(r"Angle $\theta$ (rad)", fontsize=11)
    ax.set_title("Rigid-Body Control Response: PPO vs. Classical PD", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)

    # Panel 2: Angular Velocity
    ax = axes[1]
    ax.plot(ppo_traj["time"], ppo_traj["omega"], color="#1d4ed8", linewidth=2.2, label="PPO (RL)")
    ax.plot(pd_traj["time"], pd_traj["omega"], color="#dc2626", linewidth=1.8, linestyle="--", label="PD Baseline")
    ax.axhline(0.0, color="#6b7280", linewidth=0.9, linestyle=":")
    ax.set_ylabel(r"Angular Velocity $\dot{\theta}$ (rad/s)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Applied Torque
    ax = axes[2]
    ax.plot(ppo_traj["time"][1:], ppo_traj["torque"][1:], color="#1d4ed8", linewidth=2.2, label="PPO (RL)")
    ax.plot(pd_traj["time"][1:], pd_traj["torque"][1:], color="#dc2626", linewidth=1.8, linestyle="--", label="PD Baseline")
    ax.axhline(tau_max, color="#9ca3af", linewidth=0.9, linestyle=":")
    ax.axhline(-tau_max, color="#9ca3af", linewidth=0.9, linestyle=":")
    ax.set_ylabel(r"Torque $\tau$ (N$\cdot$m)", fontsize=11)
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved control response plot to {output_path}")


def main() -> None:
    model_path = Path("models/ppo_rigid_body.zip")
    output_path = Path("assets/control_response.png")
    theta_0 = 2.0
    omega_0 = 0.0

    env = RigidBodyEnv()
    model = PPO.load(str(model_path))

    def ppo_controller(obs: np.ndarray, _theta: float, _omega: float) -> float:
        action, _ = model.predict(obs, deterministic=True)
        return float(np.asarray(action).item())

    # Classical PD baseline: u = -Kp * theta - Kd * omega, clipped to [-tau_max, tau_max]
    kp = 15.0
    kd = 4.0

    def pd_controller(_obs: np.ndarray, theta: float, omega: float) -> float:
        u = -kp * theta - kd * omega
        u_clipped = float(np.clip(u, -env.tau_max, env.tau_max))
        return u_clipped / env.tau_max

    ppo_traj = rollout(env, ppo_controller, theta_0=theta_0, omega_0=omega_0)
    pd_traj = rollout(env, pd_controller, theta_0=theta_0, omega_0=omega_0)

    ppo_metrics = compute_metrics(ppo_traj, env.dt, theta_0)
    pd_metrics = compute_metrics(pd_traj, env.dt, theta_0)

    def fmt_time(val: float | None) -> str:
        return f"{val:.3f} s" if val is not None else "Did not settle"

    print("\n=== Control Benchmark (theta_0 = 2.0 rad, omega_0 = 0.0 rad/s) ===")
    print(f"{'Metric':<30} | {'PPO (RL)':<18} | {'PD (Kp=15, Kd=4)':<18}")
    print("-" * 72)
    print(f"{'Settling Time (|theta|<0.05)':<30} | {fmt_time(ppo_metrics['settling_time']):<18} | {fmt_time(pd_metrics['settling_time']):<18}")
    print(f"{'Max Overshoot (rad)':<30} | {ppo_metrics['max_overshoot']:<18.4f} | {pd_metrics['max_overshoot']:<18.4f}")
    print(f"{'Final Angular Error (rad)':<30} | {ppo_metrics['final_error']:<18.5f} | {pd_metrics['final_error']:<18.5f}")
    print(f"{'Control Effort (int u^2 dt)':<30} | {ppo_metrics['control_effort']:<18.2f} | {pd_metrics['control_effort']:<18.2f}")

    plot_comparison(ppo_traj, pd_traj, env.tau_max, output_path)


if __name__ == "__main__":
    main()
