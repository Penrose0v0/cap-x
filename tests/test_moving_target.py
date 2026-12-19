"""moving_target_* presets (variant_dynamic.py): the hidden carrier drags the Lift cube along
the configured trajectory, nothing is added without the preset, episodes are seeded, and the
lift success check is unchanged."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_cube_lift_variants import (  # noqa: E402
    FrankaRobosuiteCubeLiftVariantsLowLevel,
)
from capx.envs.simulators.robosuite_cube_putdown_variants import VARIATIONS as PUTDOWN_VARIATIONS  # noqa: E402
from capx.envs.simulators.variant_dynamic import (  # noqa: E402
    CARRIER_CLEARANCE_M,
    MOVING_TARGET_PRESETS,
    _triangle,
)
from capx.envs.simulators.variant_prompts import resolve_prompt  # noqa: E402


def _make(variation="moving_target_slow", seed=0):
    wrapper = FrankaRobosuiteCubeLiftVariantsLowLevel(
        privileged=True, enable_render=False, variation=variation, seed=seed
    )
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _cube_pos(env):
    return np.array(env.sim.data.body_xpos[env.cube_body_id])


def test_triangle_wave_is_continuous_and_bounded():
    amplitude = 0.1
    prev, _ = _triangle(0.0, amplitude)
    for u in np.linspace(0.0, 1.0, 2001)[1:]:
        value, sign = _triangle(u, amplitude)
        assert -amplitude - 1e-9 <= value <= amplitude + 1e-9
        assert abs(value - prev) <= 0.0005 + 1e-9
        if abs(value) < amplitude - 0.001:  # away from a reversal the step has the sign
            assert np.sign(value - prev) == sign
        prev = value
    assert _triangle(0.0, amplitude)[0] == 0.0
    assert _triangle(amplitude, amplitude)[0] == pytest.approx(amplitude)
    assert _triangle(3 * amplitude, amplitude)[0] == pytest.approx(-amplitude)


def test_baseline_has_no_carrier():
    wrapper, env = _make("baseline")
    assert env.moving_target is None
    assert env.moving_target_status() is None
    with pytest.raises(ValueError):
        env.sim.model.body_name2id("moving_target_carrier")
    # Lift's cube rests on the table itself.
    assert abs(_cube_pos(env)[2] - env.table_offset[2] - env.cube.size[2]) < 0.003


def test_putdown_does_not_inherit_the_presets():
    assert not any(name in PUTDOWN_VARIATIONS for name in MOVING_TARGET_PRESETS)


@pytest.mark.parametrize("variation", ["moving_target_slow", "moving_target_fast"])
def test_cube_follows_the_carrier(variation):
    wrapper, env = _make(variation, seed=2)
    speed = MOVING_TARGET_PRESETS[variation]["moving_target"]["speed_mps"]
    start = _cube_pos(env)
    assert abs(start[2] - env.table_offset[2] - CARRIER_CLEARANCE_M - env.cube.size[2]) < 0.003
    slips = []
    for _ in range(160):  # 8 s: at least one reversal at both speeds
        wrapper._step_once()
        status = env.moving_target_status()
        expected = start[:2] + np.array(status["displacement_xy"])
        slips.append(np.linalg.norm(_cube_pos(env)[:2] - expected))
    assert status["speed_mps"] == speed
    assert status["elapsed_s"] == pytest.approx(8.0, abs=0.06)
    assert max(slips) < 0.008, max(slips)
    # The cube really travelled, it is not just the carrier's bookkeeping.
    travelled = np.linalg.norm(_cube_pos(env)[:2] - start[:2])
    assert travelled > 0.02
    assert abs(_cube_pos(env)[2] - start[2]) < 0.003
    assert not wrapper.task_completed()


def test_direction_and_phase_are_seeded():
    _, env_a = _make(seed=7)
    _, env_b = _make(seed=7)
    _, env_c = _make(seed=8)
    assert np.allclose(env_a.moving_target.direction, env_b.moving_target.direction)
    assert env_a.moving_target.phase0 == env_b.moving_target.phase0
    assert not np.allclose(env_a.moving_target.direction, env_c.moving_target.direction)


def test_lift_success_is_unchanged():
    wrapper, env = _make()
    pos = _cube_pos(env)
    env.sim.data.set_joint_qpos(env.cube.joints[0], np.r_[pos[0], pos[1], pos[2] + 0.10, 1, 0, 0, 0])
    env.sim.forward()
    assert wrapper.task_completed()


def test_prompt_announces_the_motion():
    slow = resolve_prompt("cube_lifting", "moving_target_slow")
    fast = resolve_prompt("cube_lifting", "moving_target_fast")
    assert "3 cm per second" in slow and "6 cm per second" in fast
    assert "red cube" in slow
    tinted = resolve_prompt("cube_lifting", ["moving_target_slow", "color_shift_strong"])
    assert "red" not in tinted and "cm per second" in tinted


def test_sweep_avoids_the_distractor_and_the_table_edge():
    for seed in range(4):
        wrapper, env = _make(["moving_target_slow", "distractor_object"], seed=seed)
        st = env.moving_target_status()
        assert st["clearance_m"] >= 0.0, st
        a, b = env.moving_target.swept_segment(np.array(st["start_xy"]), np.array(st["direction_xy"]), env.moving_target.phase0)
        assert np.abs(np.concatenate([a, b])).max() <= 0.32 + 1e-9
