"""cube_unstack success check: fails on the initial tower, passes once every upper cube rests
on the table apart from the others, and rejects a bulldozed bottom cube or touching cubes."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_cubes_unstack_variants import (  # noqa: E402
    FrankaRobosuiteCubesUnstackVariantsLowLevel,
)


def _make(variation, seed=0):
    wrapper = FrankaRobosuiteCubesUnstackVariantsLowLevel(privileged=True, enable_render=False, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    env = wrapper.robosuite_env
    _settle(env)
    return wrapper, env


def _settle(env, steps=200):
    for _ in range(steps):
        env.sim.step()


def _put(env, obj, xyz):
    addr = env.sim.model.get_joint_qpos_addr(obj.joints[0])[0]
    env.sim.data.qpos[addr : addr + 3] = xyz
    env.sim.data.qpos[addr + 3 : addr + 7] = [1, 0, 0, 0]
    env.sim.data.qvel[:] = 0
    env.sim.forward()


def _table_spot(env, base_xy, dx, dy):
    return [base_xy[0] + dx, base_xy[1] + dy, env.table_offset[2] + 0.021]


@pytest.mark.parametrize("variation,n_cubes", [("baseline", 2), ("unstack_3_cubes", 3)])
def test_initial_tower_fails_and_spread_cubes_pass(variation, n_cubes):
    wrapper, env = _make(variation)
    assert len(env.tower) == n_cubes
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0
    base = env._body_pos(env.tower[0])[:2].copy()
    for k, obj in enumerate(env.tower[1:]):
        _put(env, obj, _table_spot(env, base, -0.12, 0.09 if k == 0 else -0.09))
    _settle(env)
    assert wrapper.task_completed()
    assert wrapper.compute_reward() == 1.0


def test_partial_unstack_gets_partial_reward():
    wrapper, env = _make("unstack_3_cubes")
    base = env._body_pos(env.tower[0])[:2].copy()
    _put(env, env.tower[2], _table_spot(env, base, -0.12, 0.09))
    _settle(env)
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.25)


def test_bottom_cube_pushed_away_fails():
    wrapper, env = _make("baseline")
    base = env._body_pos(env.tower[0])[:2].copy()
    _put(env, env.tower[1], _table_spot(env, base, -0.12, 0.0))
    _put(env, env.tower[0], _table_spot(env, base, 0.0, 0.05))
    _settle(env)
    status = env.unstack_status()
    assert status["bottom_drift_m"] > 0.03
    assert not wrapper.task_completed()


def test_cubes_side_by_side_fail():
    wrapper, env = _make("baseline")
    base = env._body_pos(env.tower[0])[:2].copy()
    _put(env, env.tower[1], _table_spot(env, base, 0.0, 0.041))
    _settle(env)
    status = env.unstack_status()
    assert all(status["on_table"])
    assert any(status["too_close"])
    assert not wrapper.task_completed()
