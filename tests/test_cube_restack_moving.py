"""moving_target_* presets on cube_restack and cube_unstack (variant_dynamic.py): the hidden
carrier drags the bottom cube of the start stack and the cube(s) on top ride along, nothing is
added without the preset, episodes are seeded, restack's success check works on the carrier,
and unstack's check is measured against the carrier and the bottom cube's whole swept path."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_cubes_restack_variants import (  # noqa: E402
    VARIATIONS as RESTACK_VARIATIONS,
    FrankaRobosuiteCubesRestackVariantsLowLevel,
)
from capx.envs.simulators.robosuite_cubes_unstack_variants import (  # noqa: E402
    BOTTOM_MAX_DRIFT_M,
    VARIATIONS as UNSTACK_VARIATIONS,
    FrankaRobosuiteCubesUnstackVariantsLowLevel,
)
from capx.envs.simulators.variant_dynamic import CARRIER_CLEARANCE_M, MOVING_TARGET_PRESETS  # noqa: E402
from capx.envs.simulators.variant_prompts import resolve_prompt  # noqa: E402

WRAPPERS = {
    "cube_restack": FrankaRobosuiteCubesRestackVariantsLowLevel,
    "cube_unstack": FrankaRobosuiteCubesUnstackVariantsLowLevel,
}


def _make(task, variation="moving_target_slow", seed=0):
    wrapper = WRAPPERS[task](privileged=True, enable_render=False, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _cubes(env):
    cubes = [env.cubeA, env.cubeB]
    if getattr(env, "cubeC", None) is not None:
        cubes.append(env.cubeC)
    return cubes


def _pos(env, obj):
    return np.array(env.sim.data.body_xpos[env.sim.model.body_name2id(obj.root_body)])


def _settle(env, steps=100):
    for _ in range(steps):
        env.sim.step()


def _put(env, obj, xyz):
    addr = env.sim.model.get_joint_qpos_addr(obj.joints[0])[0]
    env.sim.data.qpos[addr : addr + 3] = xyz
    env.sim.data.qpos[addr + 3 : addr + 7] = [1, 0, 0, 0]
    env.sim.data.qvel[:] = 0
    env.sim.forward()


def test_both_tables_have_the_presets():
    for name in MOVING_TARGET_PRESETS:
        assert name in RESTACK_VARIATIONS and name in UNSTACK_VARIATIONS


@pytest.mark.parametrize("task", list(WRAPPERS))
def test_baseline_has_no_carrier(task):
    wrapper, env = _make(task, "baseline")
    assert env.moving_target is None and env.moving_target_status() is None
    with pytest.raises(ValueError):
        env.sim.model.body_name2id("moving_target_carrier")
    _settle(env)
    # The red bottom cube rests on the table itself, green on it.
    red, green = _pos(env, env.cubeA), _pos(env, env.cubeB)
    assert abs(red[2] - env.table_offset[2] - 0.02) < 0.003
    assert abs(green[2] - red[2] - 0.04) < 0.004


@pytest.mark.parametrize("task", list(WRAPPERS))
@pytest.mark.parametrize("variation", ["moving_target_slow", "moving_target_fast"])
def test_stack_follows_the_carrier_and_the_top_cube_stays_on(task, variation):
    wrapper, env = _make(task, variation, seed=2)
    speed = MOVING_TARGET_PRESETS[variation]["moving_target"]["speed_mps"]
    _settle(env)  # the sampler drops the top cube from a 1 cm gap
    cubes = _cubes(env)
    start = [_pos(env, c) for c in cubes]
    assert abs(start[0][2] - env.table_offset[2] - CARRIER_CLEARANCE_M - 0.02) < 0.003
    carrier_slip, stack_slip, top_dz, travel = [], [], [], []
    for _ in range(160):  # 8 s: at least one reversal at both speeds
        wrapper._step_once()
        status = env.moving_target_status()
        now = [_pos(env, c) for c in cubes]
        travel.append(np.linalg.norm(now[0][:2] - start[0][:2]))
        carrier_slip.append(np.linalg.norm(now[0][:2] - (start[0][:2] + np.array(status["displacement_xy"]))))
        for i in range(1, len(cubes)):
            stack_slip.append(np.linalg.norm((now[i][:2] - now[0][:2]) - (start[i][:2] - start[0][:2])))
            top_dz.append(abs(now[i][2] - start[i][2]))
    assert status["speed_mps"] == speed
    assert status["elapsed_s"] == pytest.approx(8.0, abs=0.06)
    assert max(carrier_slip) < 0.008, max(carrier_slip)
    assert max(stack_slip) < 0.008, max(stack_slip)  # the top cube rides along
    assert max(top_dz) < 0.004, max(top_dz)  # and does not hop or fall off
    # It really travelled (largest excursion: where it is at 8 s depends on the seeded phase).
    assert max(travel) > 0.02, max(travel)
    assert not wrapper.task_completed()


def test_three_cube_tower_rides_along():
    wrapper, env = _make("cube_unstack", ["moving_target_fast", "unstack_3_cubes"], seed=1)
    _settle(env)
    cubes = _cubes(env)
    assert len(cubes) == 3
    start = [_pos(env, c) for c in cubes]
    worst = 0.0
    for _ in range(160):
        wrapper._step_once()
        now = [_pos(env, c) for c in cubes]
        for i in (1, 2):
            worst = max(worst, np.linalg.norm((now[i][:2] - now[0][:2]) - (start[i][:2] - start[0][:2])))
    assert worst < 0.008, worst
    assert abs(_pos(env, cubes[2])[2] - start[2][2]) < 0.004


@pytest.mark.parametrize("task", list(WRAPPERS))
def test_direction_and_phase_are_seeded(task):
    _, env_a = _make(task, seed=7)
    _, env_b = _make(task, seed=7)
    _, env_c = _make(task, seed=8)
    assert np.allclose(env_a.moving_target.direction, env_b.moving_target.direction)
    assert env_a.moving_target.phase0 == env_b.moving_target.phase0
    assert not np.allclose(env_a.moving_target.direction, env_c.moving_target.direction)


def test_restack_success_on_the_carrier():
    """Red on green with the stack resting on the carrier counts; the wrapper's held-in-the-air
    gate still applies."""
    wrapper, env = _make("cube_restack", "moving_target_fast")
    for _ in range(40):
        wrapper._step_once()
    assert not wrapper.task_completed()
    red, green = _pos(env, env.cubeA), _pos(env, env.cubeB)
    table = env.table_offset[2]
    _put(env, env.cubeB, [red[0] - 0.15, red[1] + 0.10, table + 0.021])
    _put(env, env.cubeA, [red[0] - 0.15, red[1] + 0.10, table + 0.062])
    _settle(env)
    assert wrapper.task_completed()
    # Held in the air (both elevated: the wrapper's gate is 4 cm above the robot base, i.e.
    # about 16 cm above the table) is still rejected.
    _put(env, env.cubeB, [red[0] - 0.15, red[1] + 0.10, table + 0.25])
    _put(env, env.cubeA, [red[0] - 0.15, red[1] + 0.10, table + 0.29])
    env.sim.forward()
    assert not wrapper.task_completed()


def test_unstack_bottom_drift_is_measured_against_the_carrier():
    wrapper, env = _make("cube_unstack", "moving_target_fast", seed=3)
    _settle(env)
    red0 = _pos(env, env.cubeA)
    seg_a, seg_b = env.bottom_swept_segment()
    normal = np.array([-(seg_b - seg_a)[1], (seg_b - seg_a)[0]])
    normal /= np.linalg.norm(normal)
    # Green put down well off the path, on the side away from the robot's reach limits.
    spot = 0.5 * (seg_a + seg_b) + 0.12 * normal
    _put(env, env.cubeB, [spot[0], spot[1], env.table_offset[2] + 0.021])
    _settle(env)
    travel = []
    for _ in range(100):  # 5 s: the carrier takes the red cube several cm away from its spawn
        wrapper._step_once()
        travel.append(np.linalg.norm(_pos(env, env.cubeA)[:2] - red0[:2]))
    status = env.unstack_status()
    assert max(travel) > 0.05, max(travel)  # moved in the world (largest excursion: seeded phase)
    assert status["bottom_drift_m"] < 0.01  # but not relative to the carrier
    assert status["bottom_in_place"] and all(status["off_path"])
    assert wrapper.task_completed()
    # A bottom cube pushed off the path (across it) fails, however far the carrier is.
    red = _pos(env, env.cubeA)
    _put(env, env.cubeA, [red[0] + 0.05 * normal[0], red[1] + 0.05 * normal[1], red[2]])
    env.sim.forward()
    status = env.unstack_status()
    assert status["bottom_lateral_m"] > BOTTOM_MAX_DRIFT_M
    assert not status["bottom_in_place"] and not wrapper.task_completed()


def test_unstack_rejects_a_green_cube_left_on_the_path():
    wrapper, env = _make("cube_unstack", "moving_target_slow", seed=4)
    _settle(env)
    seg_a, seg_b = env.bottom_swept_segment()
    assert np.linalg.norm(seg_b - seg_a) == pytest.approx(0.20, abs=1e-6)
    red = _pos(env, env.cubeA)
    # On the path, 8 cm ahead of the red cube: apart from it right now, hit on the next pass.
    along = (seg_b - seg_a) / np.linalg.norm(seg_b - seg_a)
    far_end = seg_b if np.dot(seg_b - red[:2], along) > np.dot(seg_a - red[:2], along) else seg_a
    spot = red[:2] + 0.08 * np.sign(np.dot(far_end - red[:2], along)) * along
    _put(env, env.cubeB, [spot[0], spot[1], env.table_offset[2] + 0.021])
    _settle(env)
    status = env.unstack_status()
    assert all(status["on_table"]) and not any(status["too_close"]) and not any(status["touching"])
    assert not all(status["off_path"])
    assert not wrapper.task_completed()


def test_unstack_along_path_allowance_is_one_gripper_hold():
    wrapper, env = _make("cube_unstack", "moving_target_fast", seed=5)
    status = env.unstack_status()
    assert status["bottom_along_max_m"] == pytest.approx(BOTTOM_MAX_DRIFT_M + 1.5 * 0.06)
    _, env_slow = _make("cube_unstack", "moving_target_slow", seed=5)
    assert env_slow.unstack_status()["bottom_along_max_m"] == pytest.approx(BOTTOM_MAX_DRIFT_M + 1.5 * 0.03)
    _, env_static = _make("cube_unstack", "baseline", seed=5)
    assert env_static.unstack_status()["bottom_along_max_m"] == BOTTOM_MAX_DRIFT_M


def test_prompts_announce_the_motion():
    for task in WRAPPERS:
        slow = resolve_prompt(task, "moving_target_slow")
        fast = resolve_prompt(task, "moving_target_fast")
        assert "3 cm per second" in slow and "6 cm per second" in fast
        assert "red cube" in slow and "green cube" in slow
    assert "path" in resolve_prompt("cube_unstack", "moving_target_slow")
