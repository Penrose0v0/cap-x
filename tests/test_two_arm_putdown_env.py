"""two_arm_putdown success check: the in-hand initial state fails, a pot resting on the table with
both arms clear passes, and every cheat the checker guards against fails (letting go in the air
with one or both hands, a fast touchdown, throwing, ending with the pot still held, hands left on
the handles, carrying the pot elsewhere). Also checks the partial reward values and that the
in-hand reset holds on the presets that change the pot or the robots."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_two_arm_putdown_variants import (  # noqa: E402
    LIFT_HEIGHT_RANGE_M,
    MAX_TOUCHDOWN_SPEED_MPS,
    RobosuiteTwoArmPutdownVariantsEnv,
)


def _make(variation="baseline", seed=0):
    wrapper = RobosuiteTwoArmPutdownVariantsEnv(privileged=True, enable_render=True, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _steps(wrapper, n):
    for _ in range(n):
        wrapper._step_once()


def _pot_on_table(env, dx=0.0, dy=0.0, lin_vel=(0.0, 0.0, 0.0), height=0.0):
    qpos = np.array(env.sim.data.get_joint_qpos(env._pot_joint), dtype=np.float64)
    qpos[0] += dx
    qpos[1] += dy
    qpos[2] = env.table_offset[2] + env.pot.top_offset[2] + height
    env.sim.data.set_joint_qpos(env._pot_joint, qpos)
    env.sim.data.set_joint_qvel(env._pot_joint, np.array([*lin_vel, 0.0, 0.0, 0.0]))
    env.sim.forward()


def _arms_home(wrapper, env):
    wrapper._set_gripper(1.0)
    wrapper._set_gripper_arm1(1.0)
    for robot in env.robots:
        q = np.array(robot.init_qpos, dtype=np.float64)
        q[1] -= 0.5  # shoulder back: hand well above and behind the handle
        env.sim.data.qpos[robot._ref_joint_pos_indexes] = q
        env.sim.data.qvel[robot._ref_joint_vel_indexes] = 0.0
        env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]] = [0.04, -0.04]
    env.sim.forward()


def _arms_on_handles(wrapper, env):
    """Both hands on the handles of the pot where it is now, closed."""
    for i, robot in enumerate(env.robots):
        q = env._grasp_joints(i)
        assert q is not None
        env.sim.data.qpos[robot._ref_joint_pos_indexes] = q
        env.sim.data.qvel[robot._ref_joint_vel_indexes] = 0.0
    env.sim.forward()
    wrapper._set_gripper(0.0)
    wrapper._set_gripper_arm1(0.0)


def test_initial_state_is_held_aloft_and_fails():
    wrapper, env = _make()
    s = env.putdown_status()
    assert env.reset_info["grasp_ok"]
    assert LIFT_HEIGHT_RANGE_M[0] - 0.01 <= s["elevation_m"] <= LIFT_HEIGHT_RANGE_M[1]
    assert s["tilt_deg"] < 2.0
    assert s["robot_touching"] and not s["released"] and not s["cleared"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() < 0.05
    # Holding still keeps it up: nothing slips out of the grasp.
    _steps(wrapper, 40)
    s = env.putdown_status()
    assert s["elevation_m"] > 0.10 and not s["released_in_air"] and not wrapper.task_completed()


def test_teleported_goal_state_passes():
    wrapper, env = _make()
    _arms_home(wrapper, env)
    _pot_on_table(env)
    _steps(wrapper, 20)
    s = env.putdown_status()
    assert s["resting"] and s["released"] and s["cleared"] and s["near_spawn"], s
    assert wrapper.task_completed()
    assert wrapper.compute_reward() == 1.0


def test_opening_both_grippers_in_the_air_fails():
    wrapper, env = _make()
    wrapper._set_gripper(1.0)
    wrapper._set_gripper_arm1(1.0)
    _steps(wrapper, 60)
    # Even with the arms then moved away and the pot set straight on its spawn spot.
    _arms_home(wrapper, env)
    _pot_on_table(env)
    _steps(wrapper, 20)
    s = env.putdown_status()
    assert s["released_in_air"] and s["dropped"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0


def test_letting_go_with_one_arm_in_the_air_fails():
    wrapper, env = _make()
    wrapper._set_gripper(1.0)
    _steps(wrapper, 40)
    s = env.putdown_status()
    assert s["released_in_air"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0


def test_fast_touchdown_fails():
    wrapper, env = _make()
    _arms_home(wrapper, env)
    # 3 mm above the table (below the let-go-in-the-air height), falling at 2x the limit.
    _pot_on_table(env, height=0.003, lin_vel=(0.0, 0.0, -2 * MAX_TOUCHDOWN_SPEED_MPS))
    _steps(wrapper, 20)
    s = env.putdown_status()
    assert not s["released_in_air"]
    assert s["max_touchdown_speed_mps"] > MAX_TOUCHDOWN_SPEED_MPS and s["dropped"]
    assert not wrapper.task_completed()


def test_thrown_pot_fails():
    wrapper, env = _make()
    _arms_home(wrapper, env)
    _pot_on_table(env, lin_vel=(1.5, 0.0, 0.0))
    _steps(wrapper, 40)
    s = env.putdown_status()
    assert s["too_fast"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0


def test_tipped_on_the_way_down_fails():
    wrapper, env = _make()
    _arms_home(wrapper, env)
    _pot_on_table(env)
    env.max_tilt_deg = 40.0  # as if it had swung over on the way down
    _steps(wrapper, 10)
    assert env.putdown_status()["tipped"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0


def test_still_held_and_not_cleared_get_partial_reward():
    wrapper, env = _make()
    # Hands solved for the pot 4 mm up, then the pot set on the table: the hands press it down
    # slightly, as a real put-down does, so it rests on the table while still gripped.
    _pot_on_table(env, height=0.004)
    _arms_on_handles(wrapper, env)
    _pot_on_table(env)
    _steps(wrapper, 80)  # the closing fingers pop the pot up ~2 mm; it settles back
    s = env.putdown_status()
    assert s["resting"] and not s["released"] and not s["cleared"], s
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.6, abs=0.01)

    # Grippers open but the hands stay on the handles.
    wrapper._set_gripper(1.0)
    wrapper._set_gripper_arm1(1.0)
    _steps(wrapper, 30)
    s = env.putdown_status()
    assert s["released"] and not s["cleared"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.8, abs=0.01)


def test_carried_elsewhere_fails():
    wrapper, env = _make()
    _arms_home(wrapper, env)
    _pot_on_table(env, dx=0.0, dy=0.2)
    _steps(wrapper, 20)
    s = env.putdown_status()
    assert not s["near_spawn"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.9)


@pytest.mark.parametrize("variation", ["target_object_swap", "robot_position_shift", "object_position_shift", "distractor_object"])
def test_in_hand_reset_holds_on_presets(variation):
    wrapper, env = _make(variation, seed=3)
    assert env.reset_info["grasp_ok"]
    _steps(wrapper, 40)
    s = env.putdown_status()
    assert s["elevation_m"] > 0.10 and s["tilt_deg"] < 5.0 and not s["released_in_air"]
