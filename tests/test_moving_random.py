"""moving_target_random* presets (variant_dynamic.py, trajectory "random"): the Lift cube follows
a seeded random walk -- it moves at the preset speed, turns, stays near its start, repeats
exactly for the same seed and differs between seeds -- and the prompt describes it."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_cube_lift_variants import (  # noqa: E402
    FrankaRobosuiteCubeLiftVariantsLowLevel,
)
from capx.envs.simulators.variant_dynamic import MOVING_TARGET_PRESETS, random_walk_legs  # noqa: E402
from capx.envs.simulators.variant_prompts import resolve_prompt  # noqa: E402


def _track(variation, seed, seconds=6.0):
    wrapper = FrankaRobosuiteCubeLiftVariantsLowLevel(privileged=True, enable_render=False, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    env = wrapper.robosuite_env
    zero = np.zeros(env.action_dim)
    path = []
    for _ in range(int(seconds * env.control_freq)):
        env.step(zero)
        path.append(np.array(env.sim.data.body_xpos[env.cube_body_id][:2]))
    return np.array(path), env


def test_random_walk_legs_bounded_and_seeded():
    legs = random_walk_legs(np.random.default_rng(0), speed=0.06, radius=0.10, turn_s=(0.5, 1.5),
                            horizon_s=60.0, clearance=lambda a, b, t0, t1: 1.0)
    again = random_walk_legs(np.random.default_rng(0), speed=0.06, radius=0.10, turn_s=(0.5, 1.5),
                             horizon_s=60.0, clearance=lambda a, b, t0, t1: 1.0)
    assert len(legs) > 30
    for (t0, p0, v), (t1, p1, _) in zip(legs, legs[1:]):
        assert 0.5 - 1e-9 <= t1 - t0 <= min(1.5, 0.10 / 0.06) + 1e-9
        assert np.allclose(p0 + v * (t1 - t0), p1)
        assert np.linalg.norm(p1) <= 0.10 + 1e-9
        assert np.isclose(np.linalg.norm(v), 0.06)
    assert all(np.allclose(a[2], b[2]) for a, b in zip(legs, again))


@pytest.mark.parametrize("preset", ["moving_target_random", "moving_target_random_fast"])
def test_cube_follows_seeded_random_walk(preset):
    speed = MOVING_TARGET_PRESETS[preset]["moving_target"]["speed_mps"]
    path, env = _track(preset, seed=3)
    vel = np.diff(path, axis=0) * env.control_freq
    assert abs(np.median(np.linalg.norm(vel, axis=1)) - speed) < 0.2 * speed
    heading = np.arctan2(vel[:, 1], vel[:, 0])
    assert np.sum(np.abs(np.angle(np.exp(1j * np.diff(heading)))) > 0.5) >= 3
    assert np.max(np.linalg.norm(path - path[0], axis=1)) < 0.105
    again, _ = _track(preset, seed=3)
    assert np.allclose(path, again, atol=1e-6)
    other, _ = _track(preset, seed=4)
    assert np.max(np.linalg.norm((other - other[0]) - (path - path[0]), axis=1)) > 0.02


def _track_all(variation, seed, seconds=20.0):
    from capx.envs.simulators.robosuite_cubes_variants import FrankaRobosuiteCubesVariantsLowLevel

    wrapper = FrankaRobosuiteCubesVariantsLowLevel(privileged=True, enable_render=False, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    env = wrapper.robosuite_env
    zero = np.zeros(env.action_dim)
    a, b = [], []
    for _ in range(int(seconds * env.control_freq)):
        env.step(zero)
        a.append(np.array(env.sim.data.body_xpos[env.cubeA_body_id][:2]))
        b.append(np.array(env.sim.data.body_xpos[env.cubeB_body_id][:2]))
    return np.array(a), np.array(b), env


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_stack_both_cubes_walk_apart(seed):
    """moving_all_random_fast: the green cube walks too, on its own path, and never meets the red one."""
    red, green, env = _track_all("moving_all_random_fast", seed)
    for path in (red, green):
        speed = np.linalg.norm(np.diff(path, axis=0), axis=1) * env.control_freq
        assert abs(np.median(speed) - 0.10) < 0.02
        assert np.max(np.linalg.norm(path - path[0], axis=1)) < 0.105
    assert np.max(np.linalg.norm((red - red[0]) - (green - green[0]), axis=1)) > 0.03
    # Faces touch at 4.5 cm between centres; the walks keep 5.5 cm + 2 cm margin.
    assert np.min(np.linalg.norm(red - green, axis=1)) > 0.06
    again_red, again_green, _ = _track_all("moving_all_random_fast", seed)
    assert np.allclose(red, again_red, atol=1e-6) and np.allclose(green, again_green, atol=1e-6)


@pytest.mark.parametrize("task", ["cube_lifting", "cube_stack", "cube_restack", "nut_assembly", "two_arm_handover", "two_arm_lift"])
@pytest.mark.parametrize("preset", ["moving_target_random_fast", "moving_all_random_fast"])
def test_random_prompt(task, preset):
    text = resolve_prompt(task, [preset, "action_bias_20mm"])
    assert text is not None and "moving unpredictably" in text and "10 cm per second" in text
    assert "every 0.5 to 1 second," in text
    if preset == "moving_all_random_fast":
        assert "Any other object on the table may be moving too" in text
