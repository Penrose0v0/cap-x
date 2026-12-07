"""two_arm_handback success check: the in-hand reset holds; the initial state fails; a scripted
ground-truth handback passes with the staged partial rewards; and the cheats fail: Arm 1 just
opening, a hammer teleported onto the table without a handover, a drop onto the table after a
real handover, ending with Arm 0 still holding the hammer."""

import mujoco
import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_handback_variants import (  # noqa: E402
    CLEAR_DISTANCE_M,
    HOLD_EEF_WXYZ_B0,
    RobosuiteHandbackVariantsEnv,
)

PLACE_EEF_WXYZ_B0 = np.array([0.0, 0.0, 1.0, 0.0])  # HOLD_EEF_WXYZ_B0 turned 90 deg about z


def _make(variation="baseline", seed=0):
    wrapper = RobosuiteHandbackVariantsEnv(privileged=True, enable_render=False, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _hold(wrapper, steps):
    for _ in range(steps):
        wrapper._step_once()


def _to_b0(env, p_world):
    base_pos = np.array(env.sim.data.body_xpos[env.base0_body_id])
    base_mat = np.array(env.sim.data.body_xmat[env.base0_body_id]).reshape(3, 3)
    return base_mat.T @ (np.asarray(p_world) - base_pos)


def _move(wrapper, arm, pos_b0, quat_b0):
    """Ground-truth IK (the env's own DLS solver) + the wrapper's blocking joint move."""
    env = wrapper.robosuite_env
    qpos, qvel = env.sim.data.qpos.copy(), env.sim.data.qvel.copy()
    pos_w, mat_w = env._base0_to_world(np.asarray(pos_b0, dtype=float), np.asarray(quat_b0, dtype=float))
    q_now = qpos[np.array(env.robots[arm]._ref_joint_pos_indexes)]
    rng = np.random.default_rng(0)
    best = None
    # The gripper is symmetric: the pose or its 180-degree twin about the approach axis, from
    # the current joints first, then a few perturbed starts; the closest-to-current good answer.
    for target in (mat_w, mat_w @ np.diag([-1.0, -1.0, 1.0])):
        for k in range(6):
            q0 = q_now + (rng.normal(0, 0.4, 7) if k else 0.0)
            joints, err = env._solve_arm_ik(arm, pos_w, target, q0)
            score = err + 0.01 * np.linalg.norm(joints - q_now)
            if best is None or score < best[0]:
                best = (score, joints, err)
            if err < 1e-3:
                break
    _, joints, err = best
    env.sim.data.qpos[:], env.sim.data.qvel[:] = qpos, qvel
    mujoco.mj_forward(env.sim.model._model, env.sim.data._data)
    assert err < 0.02, (arm, np.round(pos_b0, 3).tolist(), err)
    (wrapper.move_to_joints_blocking if arm == 0 else wrapper.move_to_joints_blocking_arm1)(joints)


def _gripper(wrapper, arm, fraction):
    (wrapper._set_gripper if arm == 0 else wrapper._set_gripper_arm1)(fraction)
    _hold(wrapper, 30)


def _take_point_b0(env):
    """A handle point 3.5 cm past the head, on the hammer axis (ground truth)."""
    handle = np.array(env.sim.data.geom_xpos[env.hammer_handle_geom_id])
    head = np.array(env.sim.data.geom_xpos[env.hammer_head_geom_id])
    u = (handle - head) / np.linalg.norm(handle - head)
    return _to_b0(env, head + u * (env.hammer.head_halfsize + 0.035))


def _take_back(wrapper):
    env = wrapper.robosuite_env
    take = _take_point_b0(env)
    _move(wrapper, 0, take + [-0.2, 0, 0.18], HOLD_EEF_WXYZ_B0)
    _move(wrapper, 0, take + [0, 0, 0.06], HOLD_EEF_WXYZ_B0)
    _move(wrapper, 0, take + [0, 0, 0.012], HOLD_EEF_WXYZ_B0)
    _gripper(wrapper, 0, 0.0)
    return take


def _release_arm1(wrapper):
    env = wrapper.robosuite_env
    grip = _to_b0(env, env.sim.data.site_xpos[env.grip_site_ids[1]])
    _gripper(wrapper, 1, 1.0)
    _move(wrapper, 1, grip + [0, 0, 0.12], HOLD_EEF_WXYZ_B0)
    _move(wrapper, 1, grip + [0.15, 0, 0.15], HOLD_EEF_WXYZ_B0)


def _carry_and_lower(wrapper, take, release_height):
    env = wrapper.robosuite_env
    table_z = _to_b0(env, env.sim.data.site_xpos[env.table_top_id])[2]
    table_x = _to_b0(env, env.sim.data.site_xpos[env.table_top_id])[0]
    carry = np.array([table_x, take[1], table_z + 0.22])
    _move(wrapper, 0, [take[0], take[1], carry[2]], HOLD_EEF_WXYZ_B0)
    _move(wrapper, 0, carry, HOLD_EEF_WXYZ_B0)
    _move(wrapper, 0, carry, PLACE_EEF_WXYZ_B0)
    place = np.array([table_x, take[1], table_z + 1.2 * env.hammer.handle_radius + 0.016 + release_height])
    _move(wrapper, 0, place + [0, 0, 0.06], PLACE_EEF_WXYZ_B0)
    _move(wrapper, 0, place, PLACE_EEF_WXYZ_B0)
    return place


def test_reset_starts_in_arm1_hand_and_fails():
    for seed in range(3):
        wrapper, env = _make(seed=seed)
        s = env.handback_status()
        assert s["arm1_grasp_handle"] and not s["arm0_touch"]
        assert s["handle_above_table"] > 0.25 and not s["on_table"]
        assert not env._check_success() and env.reward() == 0.0
        assert wrapper._gripper_fraction_1 == 0.0  # Arm 1 keeps holding on the first command
        _hold(wrapper, 200)  # the grip holds: no slip, no drop
        s = env.handback_status()
        assert s["arm1_grasp_handle"] and s["tilt"] < 0.15 and not s["drop_detected"]
        wrapper.close()


def test_scripted_handback_passes_with_stage_rewards():
    wrapper, env = _make(seed=0)
    take = _take_back(wrapper)
    assert env.track["mutual"] and not env.track["solo"]
    assert env.reward() == pytest.approx(0.25)
    _release_arm1(wrapper)
    assert env.track["solo"]
    assert env.reward() == pytest.approx(0.5)
    place = _carry_and_lower(wrapper, take, release_height=0.0)
    assert not env._check_success()  # still held
    _gripper(wrapper, 0, 1.0)
    _move(wrapper, 0, place + [0, 0, 0.06], PLACE_EEF_WXYZ_B0)  # hand off it, still close
    _hold(wrapper, 20)
    s = env.handback_status()
    assert s["on_table"] and not s["arm0_touch"] and min(s["gripper_clearance"]) < CLEAR_DISTANCE_M
    assert env.reward() == pytest.approx(0.75)  # released but Arm 0 still right next to it
    _move(wrapper, 0, place + [0, 0, 0.20], PLACE_EEF_WXYZ_B0)
    _hold(wrapper, 20)
    assert env._check_success(), env.handback_status()
    assert env.reward() == 1.0 and wrapper.task_completed()
    wrapper.close()


def test_arm1_just_opening_fails():
    wrapper, env = _make(seed=2)
    _gripper(wrapper, 1, 1.0)
    _hold(wrapper, 60)
    s = env.handback_status()
    assert not s["mutual"] and s["drop_detected"] and not s["on_table"]
    assert not env._check_success() and env.reward() == 0.0
    wrapper.close()


def test_teleported_hammer_without_handover_fails_and_with_track_passes():
    wrapper, env = _make(seed=3)
    _gripper(wrapper, 1, 1.0)
    # Hammer lying on the table centre (the forward task's rest pose), arms where they are.
    table = np.array(env.sim.data.site_xpos[env.table_top_id])
    quat = np.array([0.7071068, 0.0, 0.7071068, 0.0])
    env.sim.data.set_joint_qpos(env.hammer.joints[0], np.concatenate([table + [0, 0, 0.05], quat]))
    env.sim.data.set_joint_qvel(env.hammer.joints[0], np.zeros(6))
    env.sim.forward()
    _hold(wrapper, 60)
    s = env.handback_status()
    assert s["on_table"] and not s["arm0_touch"] and not s["arm1_touch"]
    assert min(s["gripper_clearance"]) >= CLEAR_DISTANCE_M
    assert not env._check_success() and env.reward() == 0.0  # no handover happened
    # Same final state after a real handover (no drop) is a success.
    env.track.update(mutual=True, solo=True, peak_free_speed=0.0, longest_airborne_s=0.0, drop_detected=False)
    assert env._check_success() and env.reward() == 1.0
    wrapper.close()


def test_drop_after_real_handover_fails():
    wrapper, env = _make(seed=7)
    take = _take_back(wrapper)
    _release_arm1(wrapper)
    place = _carry_and_lower(wrapper, take, release_height=0.08)  # let go 8 cm above the table
    _gripper(wrapper, 0, 1.0)
    _move(wrapper, 0, place + [0, 0, 0.20], PLACE_EEF_WXYZ_B0)
    _hold(wrapper, 40)
    s = env.handback_status()
    assert s["mutual"] and s["solo"] and s["on_table"]
    assert s["drop_detected"], s
    assert not env._check_success()
    assert env.reward() == pytest.approx(0.5)
    wrapper.close()


def test_presets_reset():
    for variation in ("distractor_object", "target_object_swap", "robot_position_shift", "object_position_shift"):
        wrapper, env = _make(variation=variation, seed=5)
        s = env.handback_status()
        assert s["arm1_grasp_handle"] and not s["on_table"] and not env._check_success()
        wrapper.close()
