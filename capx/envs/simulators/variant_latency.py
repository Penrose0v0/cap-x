"""Latency presets: thinking and perceiving take simulated time.

Without these presets the simulation only advances inside motion primitives: while the LLM
writes code and while a perception call (SAM3, GraspNet, OWL-ViT ...) runs, the scene is
frozen, so a moving object waits for the policy. Under a latency preset the arm holds its
pose and the simulation runs on for the time those take (LIBERO-Dynamic's inference-latency
model, arXiv 2610.24579):

  - LLM time: every model query of a trial (the first code generation and every multi-turn
    decision) is charged before the code it produced starts running. Charged from
    capx/envs/trial.py through `charge_llm_latency`.
  - Perception time: every perception call the generated code makes (the API functions
    `is_perception_function` accepts) is charged after it returns, so its answer describes
    the scene as it was when the call started. Wrapped where the API functions are bound
    into the exec namespace (capx/envs/tasks/base.py). Motion calls are never charged (they
    already step the simulation), and neither are proprioception (gripper pose) and IK.

Two modes:
  - fixed      `llm_s` per model query, `perception_s` per perception call. Reproducible;
               the default 5 s / 0.5 s.
  - wallclock  the measured wall-clock time of the query / call times `scale`. Closest to a
               real robot, but depends on API and GPU load, so not reproducible.

The presets compose with every other preset ("moving_target_slow+latency_fixed"); with a
static scene they only make the video longer. Each charge is logged on the env
(`env._latency_log`, a list of (kind, wall_s, charged_s)).
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable

LATENCY_KEY = "latency"

LATENCY_PRESETS: dict[str, dict[str, Any]] = {
    "latency_fixed": {LATENCY_KEY: {"mode": "fixed", "llm_s": 5.0, "perception_s": 0.5}},
    "latency_wallclock": {LATENCY_KEY: {"mode": "wallclock", "scale": 1.0}},
}

# Functions that read the world through a sensor or a model. Names, not classes: the same
# names recur across the Franka / handover / two-arm-lift APIs and their reduced variants.
_PERCEPTION_EXACT = {
    "get_observation",
    "get_object_pose",
    "get_all_object_poses",
    "sample_grasp_pose",
    "get_pot_pose",
    "get_hammer_pose",
    "get_handle0_pos",
    "get_handle1_pos",
}
_PERCEPTION_PREFIXES = ("detect_", "segment_", "point_prompt_", "grasp_plan")


def is_perception_function(name: str) -> bool:
    return name in _PERCEPTION_EXACT or name.startswith(_PERCEPTION_PREFIXES)


def is_latency_preset(name: str) -> bool:
    return name in LATENCY_PRESETS


def latency_config(env: Any) -> dict[str, Any] | None:
    """The `latency` block of a low-level env's resolved variation config, if any."""
    robosuite_env = getattr(env, "robosuite_env", None)
    config = getattr(robosuite_env, "variation_config", None) or {}
    block = config.get(LATENCY_KEY)
    return dict(block) if block else None


def charged_seconds(cfg: dict[str, Any], kind: str, wall_s: float) -> float:
    if cfg.get("mode", "fixed") == "wallclock":
        return max(0.0, float(wall_s)) * float(cfg.get("scale", 1.0))
    return float(cfg.get(f"{kind}_s", 0.0))


def charge(env: Any, kind: str, wall_s: float) -> float:
    """Advance `env`'s simulation by the time a `kind` ("llm" / "perception") event that took
    `wall_s` seconds costs under its latency preset; returns the seconds charged (0 without
    a preset or on an env that cannot advance time)."""
    cfg = latency_config(env)
    if cfg is None or not hasattr(env, "advance_time"):
        return 0.0
    seconds = charged_seconds(cfg, kind, wall_s)
    if seconds > 0.0:
        env.advance_time(seconds)
    log = getattr(env, "_latency_log", None)
    if log is None:
        log = []
        env._latency_log = log
    log.append((kind, float(wall_s), seconds))
    return seconds


def charge_llm_latency(code_env: Any, wall_s: float) -> float:
    """Charge one model query to a CodeExecutionEnv (or a low-level env)."""
    return charge(getattr(code_env, "low_level_env", code_env), "llm", wall_s)


def wrap_api_function(env: Any, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """`fn` itself, or, for a perception function under a latency preset, a wrapper that
    charges the call after it returns. A call that stepped the simulation itself (a
    perception helper that also moves the arm) is not charged again. Calls nested inside the
    wrapper (an API function calling another) are charged once, by the outermost wrapper."""
    if latency_config(env) is None or not is_perception_function(name) or getattr(fn, "_latency_wrapped", False):
        return fn

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if getattr(env, "_latency_depth", 0) > 0:
            return fn(*args, **kwargs)
        env._latency_depth = 1
        steps_before = getattr(env, "_sim_step_count", None)
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            env._latency_depth = 0
            wall = time.perf_counter() - start
            if getattr(env, "_sim_step_count", None) == steps_before:
                charge(env, "perception", wall)

    wrapper._latency_wrapped = True  # type: ignore[attr-defined]
    return wrapper


def restore_step_budget(env: Any) -> None:
    """Undo the horizon / max_steps extensions `advance_time` made during the last episode."""
    base = getattr(env, "_latency_budget_base", None)
    if base is None:
        return
    horizon, max_steps = base
    robosuite_env = getattr(env, "robosuite_env", None)
    if robosuite_env is not None:
        robosuite_env.horizon = horizon
    env.max_steps = max_steps
    del env._latency_budget_base


def latency_summary(env: Any) -> dict[str, float]:
    """Totals of this episode's charges: {"llm_s", "perception_s", "llm_calls", "perception_calls"}."""
    env = getattr(env, "low_level_env", env)
    out = {"llm_s": 0.0, "perception_s": 0.0, "llm_calls": 0.0, "perception_calls": 0.0}
    for kind, _wall, seconds in getattr(env, "_latency_log", None) or []:
        out[f"{kind}_s"] += seconds
        out[f"{kind}_calls"] += 1
    return out


__all__ = [
    "LATENCY_KEY",
    "LATENCY_PRESETS",
    "charge",
    "charge_llm_latency",
    "charged_seconds",
    "is_latency_preset",
    "is_perception_function",
    "latency_config",
    "latency_summary",
    "restore_step_budget",
    "wrap_api_function",
]
