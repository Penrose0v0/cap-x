"""cube_putdown success check: the episode starts with the cube grasped in the air and fails;
a gentle put-down (lower onto the table, open, retract) passes; dropping it from the air or
from a few centimetres, keeping hold of it, not retracting, or leaving it tilted all fail; the
shaped reward gives the documented partial values."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.in_hand_reset import solve_site_ik  # noqa: E402
from capx.envs.simulators.robosuite_cube_putdown_variants import (  # noqa: E402
    CLEARANCE_M,
    MAX_DROP_M,
    FrankaRobosuiteCubePutdownVariantsLowLevel,
)
from capx.integrations.franka.common import close_gripper, open_gripper  # noqa: E402


def _make(variation="baseline", seed=0):
    wrapper = FrankaRobosuiteCubePutdownVariantsLowLevel(
        privileged=True, enable_render=False, variation=variation, seed=seed
    )
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _site(env):
    sid = env.robots[0].eef_site_id["right"]
    return sid, np.array(env.sim.data.site_xpos[sid]), np.array(env.sim.data.site_xmat[sid]).reshape(3, 3)


def _move_site(wrapper, delta):
    """Move the grip site by `delta` (world frame) keeping its orientation."""
    env = wrapper.robosuite_env
    robot = env.robots[0]
    sid, pos, mat = _site(env)
    q, pos_err, _ = solve_site_ik(
        env.sim, robot._ref_joint_pos_indexes, robot._ref_joint_vel_indexes, robot.joint_indexes,
        sid, pos + np.asarray(delta), mat, wrapper._current_joints,
    )
    assert pos_err < 2e-3
    wrapper.move_to_joints_blocking(q)


def _lower_cube_to(wrapper, gap):
    """Lower the held cube until its bottom is `gap` above the table (negative = press)."""
    env = wrapper.robosuite_env
    _move_site(wrapper, [0.0, 0.0, -(env._height_above_rest() - gap)])


def _settle(wrapper, steps=30):
    for _ in range(steps):
        wrapper._step_once()


def test_starts_in_hand_and_fails():
    wrapper, env = _make()
    s = env.putdown_status()
    assert s["held"] and s["gripper_contact"]
    assert 0.07 < s["height_above_rest_m"] < 0.19
    assert not s["dropped"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0
    # The grasp holds while the arm stays put.
    _settle(wrapper, 40)
    assert env.putdown_status()["held"]


@pytest.mark.parametrize("variation", ["baseline", "target_object_swap", "robot_position_shift"])
def test_gentle_putdown_passes(variation):
    wrapper, env = _make(variation, seed=1)
    _lower_cube_to(wrapper, -0.003)
    open_gripper(wrapper)
    _move_site(wrapper, [0.0, 0.0, 0.10])
    _settle(wrapper)
    s = env.putdown_status()
    assert s["max_unsupported_height_m"] < 0.005, s
    assert wrapper.task_completed(), s
    assert wrapper.compute_reward() == 1.0


def test_teleported_goal_state_passes():
    wrapper, env = _make()
    robot = env.robots[0]
    sid, pos, mat = _site(env)
    cube_xy = np.array(env.sim.data.body_xpos[env.cube_body_id][:2])
    half_z = env._cube_half_sizes()[2]
    # Cube resting on the table, hand open 15 cm above it, all set before any physics step.
    env.sim.data.set_joint_qpos(env.cube.joints[0], np.r_[cube_xy, env.table_offset[2] + half_z, 1, 0, 0, 0])
    q, _, _ = solve_site_ik(
        env.sim, robot._ref_joint_pos_indexes, robot._ref_joint_vel_indexes, robot.joint_indexes,
        sid, np.r_[cube_xy, env.table_offset[2] + 0.17], mat, wrapper._current_joints,
    )
    env.sim.data.qpos[robot._ref_joint_pos_indexes] = q
    env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]] = [0.04, -0.04]
    env.sim.data.qvel[:] = 0
    env.sim.forward()
    wrapper._current_joints = q
    wrapper._set_gripper(1.0)
    _settle(wrapper)
    assert wrapper.task_completed(), env.putdown_status()


def test_open_in_the_air_is_a_drop():
    wrapper, env = _make()
    open_gripper(wrapper)
    _move_site(wrapper, [0.0, 0.0, 0.05])
    _settle(wrapper)
    s = env.putdown_status()
    # It lands flat and released, far from the hand -- only the drop tracking rejects it.
    assert s["on_table"] and s["flat"] and s["released"] and s["clearance_m"] >= CLEARANCE_M
    assert s["dropped"] and s["max_unsupported_height_m"] > 0.05
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0


def test_release_a_few_cm_up_is_a_drop():
    wrapper, env = _make()
    _lower_cube_to(wrapper, 0.03)
    open_gripper(wrapper)
    _move_site(wrapper, [0.0, 0.0, 0.10])
    _settle(wrapper)
    s = env.putdown_status()
    assert s["max_unsupported_height_m"] > MAX_DROP_M
    assert s["dropped"] and not wrapper.task_completed()


def test_still_holding_fails_with_partial_reward():
    wrapper, env = _make()
    _lower_cube_to(wrapper, -0.003)
    _settle(wrapper)
    s = env.putdown_status()
    assert s["on_table"] and s["held"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.5, abs=0.01)


def test_released_but_hand_not_moved_away_fails():
    wrapper, env = _make()
    _lower_cube_to(wrapper, -0.003)
    open_gripper(wrapper)
    _settle(wrapper)
    s = env.putdown_status()
    assert s["released"] and s["clearance_m"] < CLEARANCE_M
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.75, abs=0.01)


def test_tilted_cube_fails():
    wrapper, env = _make()
    _lower_cube_to(wrapper, -0.003)
    open_gripper(wrapper)
    _move_site(wrapper, [0.0, 0.0, 0.10])
    # Lean the cube against nothing at 30 degrees: tilted and above its resting height.
    pos = np.array(env.sim.data.body_xpos[env.cube_body_id])
    ang = np.deg2rad(30) / 2
    env.sim.data.set_joint_qpos(env.cube.joints[0], np.r_[pos[:2], pos[2] + 0.006, np.cos(ang), np.sin(ang), 0, 0])
    env.sim.forward()
    s = env.putdown_status()
    assert not s["flat"] and not wrapper.task_completed()


def test_target_zone_preset():
    wrapper, env = _make("putdown_target_zone", seed=2)
    assert env.zone_xy is not None
    start_xy = np.array(env.sim.data.body_xpos[env.cube_body_id][:2])
    assert np.linalg.norm(start_xy - env.zone_xy) > 0.08
    # Straight down where it is: outside the zone, so no success.
    _lower_cube_to(wrapper, -0.003)
    open_gripper(wrapper)
    _move_site(wrapper, [0.0, 0.0, 0.10])
    _settle(wrapper)
    s = env.putdown_status()
    assert not s["in_zone"] and not s["dropped"] and not wrapper.task_completed()
    # Pick it up again, carry it over the zone and put it down there: success.
    _move_site(wrapper, [0.0, 0.0, -0.10])
    close_gripper(wrapper)
    _move_site(wrapper, [0.0, 0.0, 0.05])
    cube_xy = np.array(env.sim.data.body_xpos[env.cube_body_id][:2])
    _move_site(wrapper, np.r_[env.zone_xy - cube_xy, 0.0])
    _lower_cube_to(wrapper, -0.003)
    open_gripper(wrapper)
    _move_site(wrapper, [0.0, 0.0, 0.10])
    _settle(wrapper)
    s = env.putdown_status()
    assert s["in_zone"], s
    assert wrapper.task_completed(), s
