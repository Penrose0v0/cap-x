"""moving_target_* presets on two_arm_handover (variant_dynamic.py + robosuite_handover_variants.py):
the hidden carrier is centred on this task's offset table and drags the hammer along, nothing
is added without the preset, episodes are seeded, the sweep stays on the 0.8 x 0.3 m table,
two_arm_handback does not inherit the presets, and the handover success check is unchanged."""

import mujoco
import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_handback_variants import VARIATIONS as HANDBACK_VARIATIONS  # noqa: E402
from capx.envs.simulators.robosuite_handover_variants import (  # noqa: E402
    VARIATIONS,
    RobosuiteHandoverVariantsEnv,
)
from capx.envs.simulators.variant_dynamic import CARRIER_CLEARANCE_M, MOVING_TARGET_PRESETS  # noqa: E402
from capx.envs.simulators.variant_prompts import resolve_prompt  # noqa: E402

SETTLE_STEPS = 20  # the spawned hammer intersects the table and rises ~2.5 cm in the first steps


def _make(variation="moving_target_slow", seed=0):
    wrapper = RobosuiteHandoverVariantsEnv(privileged=True, enable_render=False, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _hammer_pos(env):
    return np.array(env.sim.data.body_xpos[env.hammer_body_id])


def _hammer_yaw_deg(env):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, env.sim.data.body_xquat[env.hammer_body_id])
    axis = mat.reshape(3, 3)[:, 2]  # the handle axis
    return float(np.degrees(np.arctan2(axis[1], axis[0])))


def _settle(wrapper, steps=SETTLE_STEPS):
    for _ in range(steps):
        wrapper._step_once()


def test_presets_are_registered():
    assert all(name in VARIATIONS for name in MOVING_TARGET_PRESETS)


def test_handback_does_not_inherit_the_presets():
    assert not any(name in HANDBACK_VARIATIONS for name in MOVING_TARGET_PRESETS)
    assert "harder_handover" in HANDBACK_VARIATIONS


def test_baseline_has_no_carrier():
    wrapper, env = _make("baseline")
    assert env.moving_target is None
    assert env.moving_target_status() is None
    with pytest.raises(ValueError):
        env.sim.model.body_name2id("moving_target_carrier")


def test_carrier_is_centred_on_the_offset_table():
    # TwoArmHandover's table is centred on table_offset (y = -0.45 m), not on the world origin.
    _, env = _make("moving_target_slow")
    body = env.sim.model.body_name2id("moving_target_carrier")
    assert np.allclose(env.sim.model.body_pos[body][:2], env.table_offset[:2])
    assert env.sim.model.body_pos[body][2] == pytest.approx(env.table_offset[2] + CARRIER_CLEARANCE_M - 0.001)


@pytest.mark.parametrize("variation", ["moving_target_slow", "moving_target_fast"])
def test_hammer_follows_the_carrier(variation):
    wrapper, env = _make(variation, seed=1)
    speed = MOVING_TARGET_PRESETS[variation]["moving_target"]["speed_mps"]
    _settle(wrapper)
    status = env.moving_target_status()
    ref, ref_disp = _hammer_pos(env), np.array(status["displacement_xy"])
    yaw0 = _hammer_yaw_deg(env)
    slips, yaws = [], []
    for _ in range(160):  # 8 s: at least one reversal at both speeds
        wrapper._step_once()
        status = env.moving_target_status()
        expected = ref[:2] + np.array(status["displacement_xy"]) - ref_disp
        slips.append(np.linalg.norm(_hammer_pos(env)[:2] - expected))
        yaws.append(abs(_hammer_yaw_deg(env) - yaw0))
    assert status["speed_mps"] == speed
    assert status["elapsed_s"] == pytest.approx((160 + SETTLE_STEPS) / 20.0, abs=0.06)
    assert wrapper.get_current_time_s() == pytest.approx((160 + SETTLE_STEPS) / 20.0)
    assert max(slips) < 0.010, max(slips)
    # A long object on a reversing slab may yaw a little; measured 0.5-3.5 deg over 12 s.
    assert max(yaws) < 5.0, max(yaws)
    # The hammer really travelled, it is not just the carrier's bookkeeping.
    assert np.linalg.norm(_hammer_pos(env)[:2] - ref[:2]) > 0.02
    assert abs(_hammer_pos(env)[2] - ref[2]) < 0.003
    assert not wrapper.task_completed()


def test_direction_and_phase_are_seeded():
    _, env_a = _make(seed=7)
    _, env_b = _make(seed=7)
    _, env_c = _make(seed=8)
    assert np.allclose(env_a.moving_target.direction, env_b.moving_target.direction)
    assert env_a.moving_target.phase0 == env_b.moving_target.phase0
    assert not np.allclose(env_a.moving_target.direction, env_c.moving_target.direction)


def test_sweep_stays_on_the_narrow_table():
    # table_true_size is 0.8 x 0.3 m: with the 8 cm edge margin the hammer's centre has to stay
    # within |x| <= 0.32, |y| <= 0.07 of the table centre, so directions end up near the x axis.
    for seed in range(6):
        _, env = _make(seed=seed)
        st = env.moving_target_status()
        assert st["clearance_m"] >= 0.0, (seed, st)
        centre = np.asarray(env.table_offset[:2])
        a, b = env.moving_target.swept_segment(np.array(st["start_xy"]), np.array(st["direction_xy"]), env.moving_target.phase0)
        for end in (a, b):
            rel = np.abs(end - centre)
            assert rel[0] <= 0.32 + 1e-9 and rel[1] <= 0.07 + 1e-9, (seed, end - centre)


def test_distractor_is_an_obstacle_with_the_handle_half_length():
    wrapper, env = _make(["moving_target_slow", "distractor_object"], seed=0)
    obstacles = env._moving_target_obstacles()
    assert len(obstacles) == 1
    assert obstacles[0][1] == pytest.approx(0.02 + env.hammer.handle_length / 2.0)
    _settle(wrapper, 40)  # runs


def test_success_geometry_is_unchanged():
    # The carrier lifts the hammer 2 mm; the handover check (hammer >= 0.1 m above the table
    # in Arm 1's grasp) is far from that.
    base_wrapper, base_env = _make("baseline")
    _settle(base_wrapper)
    moving_wrapper, moving_env = _make("moving_target_slow")
    _settle(moving_wrapper)
    _, _, h_base, t_base = base_env._get_task_info()
    _, _, h_move, t_move = moving_env._get_task_info()
    assert t_base == pytest.approx(t_move)
    assert abs((h_move - t_move) - (h_base - t_base)) < 0.006
    assert not moving_wrapper.task_completed()


def test_prompt_announces_the_motion():
    slow = resolve_prompt("two_arm_handover", "moving_target_slow")
    fast = resolve_prompt("two_arm_handover", "moving_target_fast")
    assert "3 cm per second" in slow and "6 cm per second" in fast
    assert "The hammer is moving" in slow
    assert "cm per second" not in (resolve_prompt("two_arm_handover", "baseline") or "")  # None: no prompt fix
