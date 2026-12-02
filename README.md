# Reinforcement Learning Rigid-Body Controls

A custom **Gymnasium** environment and **Stable-Baselines3 (PPO)** control pipeline for stabilizing a non-linear 1-DOF torque-controlled rigid rod, benchmarked against a classical PD controller.

## Overview

This project models an inverted 1-DOF rigid rod actuated by a continuous joint torque $\tau \in [-\tau_{\max}, \tau_{\max}]$ and trained with Proximal Policy Optimization (PPO) using a shaped quadratic reward for smooth deadbeat settling.

### System Dynamics

The rod of mass $m = 1.0\text{ kg}$ and length $L = 1.0\text{ m}$ (moment of inertia $I = \frac{1}{3}mL^2$) obeys the non-linear equation of motion:

$$I \ddot{\theta} = \tau + m g \frac{L}{2} \sin(\theta) - b \dot{\theta}$$

where:
- $\theta \in [-\pi, \pi]\text{ rad}$ is the angular deviation from the upright equilibrium ($\theta = 0$)
- $\dot{\theta} \in [-10, 10]\text{ rad/s}$ is the angular velocity
- $g = 9.81\text{ m/s}^2$, damping $b = 0.1\text{ N}\cdot\text{m}\cdot\text{s/rad}$, $\tau_{\max} = 10.0\text{ N}\cdot\text{m}$
- State integration uses **semi-implicit Euler** with $dt = 0.02\text{ s}$ and horizon `max_steps = 300` ($6.0\text{ s}$)

### RL Formulation

- **Observation Space**: $[\cos\theta,\ \sin\theta,\ \dot{\theta}]$ (`Box`, `float32`)
- **Action Space**: Normalized torque $a \in [-1, 1]$ scaled internally to $\tau = a \cdot \tau_{\max}$
- **Reward Function**:
  $$r = -\left(1.0\,\theta^2 + 0.1\,\dot{\theta}^2 + 0.005\,\tau^2\right)$$

## Project Structure

```text
.
├── env.py               # Custom RigidBodyEnv(gym.Env) with semi-implicit Euler integration
├── train.py             # Env validation, 4-env vectorized PPO training (150k steps), reward plotting
├── evaluate.py          # PPO vs. classical PD rollout, metrics, and 3-panel response plot
├── requirements.txt     # Python dependencies
├── models/              # Saved PPO policy (ppo_rigid_body.zip)
├── logs/                # SB3 Monitor CSVs and TensorBoard logs
└── assets/              # Generated training and control response plots
```

## Setup & Usage

1. **Create a virtual environment and install dependencies**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Train the PPO agent** (150,000 timesteps across 4 parallel environments):
   ```bash
   python train.py
   ```
   Saves the trained model to `models/ppo_rigid_body.zip` and generates `assets/training_curve.png`.

3. **Evaluate PPO against the PD baseline**:
   ```bash
   python evaluate.py
   ```
   Runs deterministic rollouts from $\theta_0 = 2.0\text{ rad}, \dot{\theta}_0 = 0.0\text{ rad/s}$ and generates `assets/control_response.png`.

## Benchmark Results

Evaluated from an initial disturbance of $\theta_0 = 2.0\text{ rad}$, $\dot{\theta}_0 = 0.0\text{ rad/s}$ over a $6.0\text{ s}$ horizon:

| Metric | PPO (RL) | PD Baseline ($K_p=15, K_d=4$) |
| :--- | :---: | :---: |
| **Settling Time** ($\|\theta\| < 0.05\text{ rad}$) | **0.960 s** | 1.300 s |
| **Max Overshoot** ($\text{rad}$) | 0.0169 | 0.0000 |
| **Final Steady-State Error** ($\text{rad}$) | 0.01691 | 0.00000 |
| **Control Effort** ($\int u^2\,dt$) | 28.55 | 27.20 |

### Training Reward Curve

![PPO Training Reward Curve](assets/training_curve.png)

### Control Response Comparison (PPO vs. PD)

![Control Response Comparison](assets/control_response.png)
