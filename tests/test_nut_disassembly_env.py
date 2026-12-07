"""nut_disassembly success check: fails on the seated nut, passes once the nut rests flat on
the table well away from its peg, and rejects the lazy variants (too close to the peg,
dropped from a height, flung across the table, tilted, gripper left on it, distractor
pushed away), with the partial reward values in between."""

import math

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_nut_disassembly_variants import (  # noqa: E402
    MIN_PEG_DISTANCE_M,
    FrankaRobosuiteNutDisassemblyVariantsLowLevel,
    NutDisassemblyVariants,
)


def _make(variation, seed=0):
    wrapper = FrankaRobosuiteNutDisassemblyVariantsLowLevel(privileged=True, enable_render=False, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _settle(wrapper, steps=40):
    # Through the wrapper so robosuite's step (and the per-physics-step tracking) runs.
    for _ in range(steps):
        wrapper._step_once()


def _put(env, nut, xyz, yaw=math.pi, tilt=0.0, linear_velocity=(0.0, 0.0, 0.0)):
    rot_yaw = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    rot_tilt = np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0.0, 0.0])
    w1, x1, y1, z1 = rot_yaw
    w2, x2, y2, z2 = rot_tilt
    quat = [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
    env.sim.data.set_joint_qpos(nut.joints[0], np.concatenate([np.asarray(xyz, dtype=np.float64), quat]))
    addr = env._nut_qvel_addr[nut.name]
    env.sim.data.qvel[addr : addr + 6] = 0.0
    env.sim.data.qvel[addr : addr + 3] = linear_velocity
    env.sim.forward()


def _table_spot(env, nut, dx, dy, dz=0.0):
    peg = env.sim.data.body_xpos[env._peg_body_id(nut)]
    return [peg[0] + dx, peg[1] + dy, env.table_offset[2] + 0.0105 + dz]


@pytest.mark.parametrize("variation", ["baseline", "target_object_swap", "object_position_shift"])
def test_seated_nut_fails_and_nut_on_table_passes(variation):
    wrapper, env = _make(variation)
    (nut,) = env.scored_nuts
    status = env.nut_status(nut)
    assert status["peg_distance_m"] < 0.01 and status["touching_table"]
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0
    _put(env, nut, _table_spot(env, nut, -0.17, 0.0))
    _settle(wrapper)
    assert wrapper.task_completed(), env.disassembly_status()
    assert wrapper.compute_reward() == 1.0


def test_nut_next_to_peg_fails():
    wrapper, env = _make("baseline")
    (nut,) = env.scored_nuts
    _put(env, nut, _table_spot(env, nut, -0.075, 0.0))
    _settle(wrapper)
    status = env.nut_status(nut)
    assert not status["touching_peg"] and status["peg_distance_m"] < MIN_PEG_DISTANCE_M
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0


def test_dropped_from_height_fails():
    wrapper, env = _make("baseline")
    (nut,) = env.scored_nuts
    _put(env, nut, _table_spot(env, nut, -0.17, 0.0, dz=0.08))
    _settle(wrapper)
    status = env.nut_status(nut)
    assert status["max_drop_m"] > 0.05
    assert status["touching_table"] and status["tilt_deg"] < 10.0
    assert not wrapper.task_completed()
    # The final state alone is a clean put-down: everything but the drop is satisfied.
    assert wrapper.compute_reward() == pytest.approx(0.5)


def test_flung_across_table_fails():
    wrapper, env = _make("baseline")
    (nut,) = env.scored_nuts
    _put(env, nut, _table_spot(env, nut, -0.12, 0.0), linear_velocity=(-1.0, 0.0, 0.0))
    _settle(wrapper, steps=60)
    status = env.nut_status(nut)
    assert status["max_free_speed_mps"] > 0.9
    assert status["max_drop_m"] < 0.01
    assert not wrapper.task_completed()


def test_tilted_nut_is_not_resting_flat():
    _, env = _make("baseline")
    (nut,) = env.scored_nuts
    _put(env, nut, _table_spot(env, nut, -0.17, 0.0, dz=0.008), tilt=math.radians(20.0))
    status = env.nut_status(nut)
    assert status["tilt_deg"] == pytest.approx(20.0, abs=0.5)
    off_peg, on_table, released = NutDisassemblyVariants._stages(status)
    assert off_peg and not on_table and not released


@pytest.mark.parametrize(
    "override",
    [{"grasped": True}, {"touching_robot": True}, {"gripper_distance_m": 0.05}, {"touching_other_nut": True}],
)
def test_held_or_touched_nut_is_not_released(override):
    status = {
        "peg_distance_m": 0.17,
        "touching_peg": False,
        "touching_table": True,
        "height_m": 0.01,
        "tilt_deg": 0.0,
        "grasped": False,
        "touching_robot": False,
        "touching_other_nut": False,
        "gripper_distance_m": 0.2,
    }
    assert all(NutDisassemblyVariants._stages(status))
    assert NutDisassemblyVariants._stages({**status, **override}) == (True, True, False)


def test_nut_in_the_air_gets_partial_reward():
    wrapper, env = _make("baseline")
    (nut,) = env.scored_nuts
    _put(env, nut, _table_spot(env, nut, -0.17, 0.0, dz=0.15))  # read before it falls
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.5 / 3)


def test_distractor_pushed_away_fails():
    wrapper, env = _make("distractor_object")
    (nut,) = env.scored_nuts
    distractor = next(other for other in env.nuts if other is not nut)
    _put(env, nut, _table_spot(env, nut, -0.17, 0.0))
    _settle(wrapper)
    assert wrapper.task_completed()
    start = env._distractor_start[distractor.name]
    _put(env, distractor, [start[0] - 0.06, start[1], env.table_offset[2] + 0.0105])
    _settle(wrapper)
    assert env.disassembly_status()["distractor_drift_m"][distractor.name] > 0.05
    assert not wrapper.task_completed()


def test_both_nuts_partial_and_full():
    wrapper, env = _make("both_nuts")
    square, round_nut = env.scored_nuts
    assert not wrapper.task_completed()
    _put(env, square, _table_spot(env, square, -0.17, 0.0))
    _settle(wrapper)
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.25)
    _put(env, round_nut, _table_spot(env, round_nut, -0.17, 0.0))
    _settle(wrapper)
    assert wrapper.task_completed(), env.disassembly_status()
    assert wrapper.compute_reward() == 1.0
