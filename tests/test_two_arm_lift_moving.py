"""moving_target_* presets (variant_dynamic.py) on two_arm_lift: the hidden carrier drags the
pot (a compound object with handles) along the configured trajectory without yawing it,
nothing is added without the preset, episodes are seeded, the sweep stays on the table, the
lift success check is unchanged and two_arm_putdown (pot in both hands) drops the presets."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

import robosuite.utils.transform_utils as T  # noqa: E402

from capx.envs.simulators.robosuite_two_arm_lift_variants import (  # noqa: E402
    VARIATIONS,
    RobosuiteTwoArmLiftVariantsEnv,
)
from capx.envs.simulators.robosuite_two_arm_putdown_variants import VARIATIONS as PUTDOWN_VARIATIONS  # noqa: E402
from capx.envs.simulators.variant_dynamic import CARRIER_CLEARANCE_M, MOVING_TARGET_PRESETS  # noqa: E402
from capx.envs.simulators.variant_prompts import resolve_prompt  # noqa: E402


def _make(variation="moving_target_slow", seed=0):
    # privileged + enable_render: the wrapper's get_observation needs one render camera.
    wrapper = RobosuiteTwoArmLiftVariantsEnv(privileged=True, enable_render=True, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _pot_pos(env):
    return np.array(env.sim.data.body_xpos[env.sim.model.body_name2id(env.pot.root_body)])


def _pot_yaw_deg(env):
    quat_wxyz = np.array(env.sim.data.body_xquat[env.sim.model.body_name2id(env.pot.root_body)])
    return float(np.degrees(T.mat2euler(T.quat2mat(T.convert_quat(quat_wxyz, to="xyzw")))[2]))


def test_presets_registered_on_lift_only():
    assert all(name in VARIATIONS for name in MOVING_TARGET_PRESETS)
    assert not any(name in PUTDOWN_VARIATIONS for name in MOVING_TARGET_PRESETS)


def test_baseline_has_no_carrier():
    wrapper, env = _make("baseline")
    assert env.moving_target is None
    assert env.moving_target_status() is None
    with pytest.raises(ValueError):
        env.sim.model.body_name2id("moving_target_carrier")
    # The pot rests on the table itself (root body at body_half_size above the top).
    assert abs(_pot_pos(env)[2] - env.table_offset[2] - env.pot.body_half_size[2]) < 0.003


@pytest.mark.parametrize("variation", ["moving_target_slow", "moving_target_fast"])
def test_pot_follows_the_carrier_without_yawing(variation):
    wrapper, env = _make(variation, seed=2)
    speed = MOVING_TARGET_PRESETS[variation]["moving_target"]["speed_mps"]
    # The slab touches the pot's bottom plate: every contact geom of the compound object got
    # the carrier bit, so the pot sees the slab.
    carrier_geom = env.sim.model.geom_name2id("moving_target_carrier_g0")
    assert env.sim.model.geom_conaffinity[carrier_geom] == 2
    for name in env.pot.contact_geoms:
        assert env.sim.model.geom_conaffinity[env.sim.model.geom_name2id(name)] & 2
    for _ in range(5):  # the pot climbs the 2 mm slab in the first steps
        wrapper._step_once()
    start = _pot_pos(env)
    yaw0 = _pot_yaw_deg(env)
    assert abs(start[2] - env.table_offset[2] - CARRIER_CLEARANCE_M - env.pot.body_half_size[2]) < 0.003
    status0 = env.moving_target_status()
    slips, yaws, travelled = [], [], []
    for _ in range(160):  # 8 s: at least one reversal at both speeds
        wrapper._step_once()
        status = env.moving_target_status()
        expected = start[:2] + np.array(status["displacement_xy"]) - np.array(status0["displacement_xy"])
        slips.append(np.linalg.norm(_pot_pos(env)[:2] - expected))
        yaws.append(abs(_pot_yaw_deg(env) - yaw0))
        travelled.append(np.linalg.norm(_pot_pos(env)[:2] - start[:2]))
    assert status["speed_mps"] == speed
    assert status["elapsed_s"] == pytest.approx(8.25, abs=0.06)
    assert wrapper.get_current_time_s() == pytest.approx(8.25, abs=1e-6)
    assert max(slips) < 0.010, max(slips)
    assert max(yaws) < 1.0, max(yaws)  # measured: 0.00 deg
    # The pot really travelled (peak displacement, the wave may be back near its start at 8 s).
    assert max(travelled) > 0.05
    assert abs(_pot_pos(env)[2] - start[2]) < 0.003
    assert not wrapper.task_completed()


def test_images_follow_the_pot():
    wrapper, env = _make("moving_target_fast", seed=1)
    before = wrapper.get_observation()["robot0_robotview"]["images"]["depth"].copy()
    for _ in range(60):  # 3 s = 18 cm of travel
        wrapper._step_once()
    after = wrapper.get_observation()["robot0_robotview"]["images"]["depth"]
    assert before.shape == after.shape
    assert np.mean(np.abs(before - after) > 0.005) > 0.002  # the pot moved in the image


def test_direction_and_phase_are_seeded():
    _, env_a = _make(seed=7)
    _, env_b = _make(seed=7)
    _, env_c = _make(seed=8)
    assert np.allclose(env_a.moving_target.direction, env_b.moving_target.direction)
    assert env_a.moving_target.phase0 == env_b.moving_target.phase0
    assert not np.allclose(env_a.moving_target.direction, env_c.moving_target.direction)


def test_lift_success_is_unchanged():
    wrapper, env = _make()
    qpos = np.array(env.sim.data.get_joint_qpos(env.pot.joints[0]))
    qpos[2] += 0.12
    env.sim.data.set_joint_qpos(env.pot.joints[0], qpos)
    env.sim.forward()
    assert wrapper.task_completed()


def test_prompt_announces_the_motion():
    slow = resolve_prompt("two_arm_lift", "moving_target_slow")
    fast = resolve_prompt("two_arm_lift", "moving_target_fast")
    assert "3 cm per second" in slow and "6 cm per second" in fast
    assert "pot" in slow.lower()


@pytest.mark.parametrize("variation", ["moving_target_slow", ["moving_target_fast", "distractor_object"]])
def test_sweep_stays_on_the_table_and_clear_of_the_distractor(variation):
    for seed in range(3):
        wrapper, env = _make(variation, seed=seed)
        st = env.moving_target_status()
        assert st["clearance_m"] >= 0.0, st
        a, b = env.moving_target.swept_segment(
            np.array(st["start_xy"]), np.array(st["direction_xy"]), env.moving_target.phase0
        )
        # Pot centre path 8 cm inside the table edge; the handles reach 0.17 m further.
        ends = np.stack([a, b]) - np.asarray(env.table_offset[:2])
        assert np.abs(ends).max() <= 0.32 + 1e-9
