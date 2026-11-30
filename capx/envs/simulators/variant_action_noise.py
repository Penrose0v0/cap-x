"""Execution (coordinate) noise shared by the 7 `*_variants.py` task envs.

Every Cartesian target a policy sends to the arm (the `solve_ik*` / `goto_pose` entry points
of the Franka APIs) is displaced before it reaches the IK solver, so the hand lands near, not
on, the commanded point. The policy's observations are untouched: a closed-loop policy can
see that the object is not where it meant to put it and correct, an open-loop one (perceive
once, replay a fixed sequence of poses) cannot. Two kinds of error, composable:

  - per-call noise  (xy_sigma_m, z_sigma_m):      fresh Gaussian offset for every command
  - per-episode bias (bias_xy_sigma_m, bias_z_sigma_m): one Gaussian offset drawn at the start
    of the episode and added to every command -- a calibration error, observable only
    through its effect on the scene

Both are drawn from the wrapper env's own `_rng` (reseeded per trial), so a trial is
reproducible. The bias is redrawn whenever the env's step counter restarts (a new episode).
"""

from __future__ import annotations

from typing import Any

import numpy as np

ACTION_NOISE_KEY = "action_noise"

# Presets layer onto any task preset ("stack_3_cubes+action_noise_10mm"). The z sigma is half
# the xy one: height errors are the ones that drive a gripper into the table.
ACTION_NOISE_PRESETS: dict[str, dict[str, Any]] = {
    "action_noise_5mm": {ACTION_NOISE_KEY: {"xy_sigma_m": 0.005, "z_sigma_m": 0.0025}},
    "action_noise_10mm": {ACTION_NOISE_KEY: {"xy_sigma_m": 0.010, "z_sigma_m": 0.005}},
    "action_noise_20mm": {ACTION_NOISE_KEY: {"xy_sigma_m": 0.020, "z_sigma_m": 0.010}},
    "action_bias_10mm": {ACTION_NOISE_KEY: {"bias_xy_sigma_m": 0.010, "bias_z_sigma_m": 0.005}},
    "action_bias_20mm": {ACTION_NOISE_KEY: {"bias_xy_sigma_m": 0.020, "bias_z_sigma_m": 0.010}},
}


def action_noise_config(env: Any) -> dict[str, float] | None:
    """The `action_noise` block of the low-level env's resolved variation config, if any."""
    robosuite_env = getattr(env, "robosuite_env", None)
    config = getattr(robosuite_env, "variation_config", None) or {}
    noise = config.get(ACTION_NOISE_KEY)
    return dict(noise) if noise else None


def _episode_bias(env: Any, noise: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """The episode's fixed offset, redrawn when the env's step counter has restarted."""
    step = int(getattr(env, "_sim_step_count", 0))
    state = getattr(env, "_action_noise_state", None)
    if state is None or step < state["last_step"]:
        sigma = np.array(
            [noise.get("bias_xy_sigma_m", 0.0), noise.get("bias_xy_sigma_m", 0.0), noise.get("bias_z_sigma_m", 0.0)],
            dtype=np.float64,
        )
        state = {"bias": rng.normal(0.0, 1.0, size=3) * sigma, "last_step": step}
        env._action_noise_state = state
    state["last_step"] = step
    return np.asarray(state["bias"], dtype=np.float64)


def perturb_target_position(env: Any, position: np.ndarray) -> np.ndarray:
    """``position`` (metres, any frame -- the noise is isotropic in xy) displaced by the env's
    action noise; unchanged when the env has none."""
    noise = action_noise_config(env)
    target = np.asarray(position, dtype=np.float64).reshape(3)
    if noise is None:
        return target
    rng = getattr(env, "_rng", None)
    if rng is None:
        rng = env._rng = np.random.default_rng()
    offset = np.zeros(3, dtype=np.float64)
    if noise.get("bias_xy_sigma_m") or noise.get("bias_z_sigma_m"):
        offset += _episode_bias(env, noise, rng)
    if noise.get("xy_sigma_m") or noise.get("z_sigma_m"):
        sigma = np.array([noise.get("xy_sigma_m", 0.0), noise.get("xy_sigma_m", 0.0), noise.get("z_sigma_m", 0.0)])
        offset += rng.normal(0.0, 1.0, size=3) * sigma
    return target + offset
