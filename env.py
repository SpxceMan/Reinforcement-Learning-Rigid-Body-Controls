"""Custom Gymnasium environment for 1-DOF torque-controlled rigid-body dynamics."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np


def wrap_angle(theta: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return float(((theta + np.pi) % (2.0 * np.pi)) - np.pi)


class RigidBodyEnv(gym.Env):
    """1-DOF inverted rigid rod with continuous torque control.

    Dynamics:
        I * theta_ddot = tau + m * g * (L / 2) * sin(theta) - b * theta_dot

    where theta = 0 corresponds to the upright equilibrium.
    """

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.m: float = 1.0
        self.L: float = 1.0
        self.I: float = (1.0 / 3.0) * self.m * (self.L ** 2)
        self.g: float = 9.81
        self.b: float = 0.1
        self.tau_max: float = 10.0
        self.omega_max: float = 10.0
        self.dt: float = 0.02
        self.max_steps: int = 300

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        obs_high = np.array([1.0, 1.0, self.omega_max], dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-obs_high, high=obs_high, dtype=np.float32
        )

        self.theta: float = 0.0
        self.omega: float = 0.0
        self.step_count: int = 0

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [np.cos(self.theta), np.sin(self.theta), self.omega],
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        if options is not None and ("theta" in options or "omega" in options):
            self.theta = wrap_angle(float(options.get("theta", 0.0)))
            self.omega = float(
                np.clip(options.get("omega", 0.0), -self.omega_max, self.omega_max)
            )
        else:
            self.theta = float(self.np_random.uniform(-np.pi, np.pi))
            self.omega = float(self.np_random.uniform(-2.0, 2.0))

        self.step_count = 0
        info = {"theta": self.theta, "omega": self.omega, "torque": 0.0}
        return self._get_obs(), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_arr = np.asarray(action, dtype=np.float32)
        normalized_torque = float(np.clip(action_arr.item(), -1.0, 1.0))
        torque = normalized_torque * self.tau_max

        # Semi-implicit Euler integration
        gravity_torque = self.m * self.g * (self.L / 2.0) * np.sin(self.theta)
        alpha = (torque + gravity_torque - self.b * self.omega) / self.I

        self.omega = float(
            np.clip(self.omega + alpha * self.dt, -self.omega_max, self.omega_max)
        )
        self.theta = wrap_angle(self.theta + self.omega * self.dt)
        self.step_count += 1

        # Shaped quadratic reward for smooth deadbeat settling
        reward = -(
            1.0 * (self.theta ** 2)
            + 0.1 * (self.omega ** 2)
            + 0.005 * (torque ** 2)
        )

        terminated = False
        truncated = self.step_count >= self.max_steps
        info = {
            "theta": self.theta,
            "omega": self.omega,
            "torque": torque,
        }
        return self._get_obs(), float(reward), terminated, truncated, info
