"""spill_spread success check: the clean initial table fails; a fully spread region with the
sponge lifted passes; pressing outside the region, ramming the sponge, an arm touching the
table, leaving the sponge on the table or spreading too little all fail; partial rewards.

The arm is driven with fixed joint targets (no IK service needed): PRESS puts the flat pad
on the table around base (0.50, -0.10), RAM commands the same pad 10 cm into the table."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_spill_spread_variants import (  # noqa: E402
    FORCE_MAX_N,
    OUTSIDE_TOL_M,
    SUCCESS_FRACTION,
    FrankaRobosuiteSpillSpreadVariantsLowLevel,
)

ABOVE = [-0.368, 0.5935, 0.1292, -2.2887, -0.2707, 2.8689, -2.3557]
PRESS = [-0.1051, 0.8186, -0.0504, -2.1796, 0.2512, 2.993, -2.7444]
RAM = [-0.2601, 1.1703, 0.0153, -1.922, -0.279, 3.0903, -2.3316]
PRESS_XY_BASE = np.array([0.50, -0.10])


def _make(variation="baseline", seed=0):
    wrapper = FrankaRobosuiteSpillSpreadVariantsLowLevel(privileged=True, enable_render=False, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _drive(wrapper, joints, moves=6):
    for _ in range(moves):
        wrapper.move_to_joints_blocking(np.asarray(joints, dtype=np.float64))


def _press_xy_local(wrapper, env):
    base = np.asarray(wrapper.base_link_wxyz_xyz[4:7])
    return base[:2] + PRESS_XY_BASE - np.asarray(env.sim.data.body_xpos[env._table_body_id])[:2]


def _set_region(wrapper, env, dx=0.0, dy=0.0, hx=0.07, hy=0.10):
    """One region centred (dx, dy) from the PRESS pad position, markers re-laid out."""
    c = _press_xy_local(wrapper, env)
    env._layout_regions([(float(c[0] + dx), float(c[1] + dy), hx, hy)])
    env._reset_spread_tracking()


def _deposit(env, fraction):
    markers = env.model.mujoco_arena.markers
    for i in range(int(round(fraction * len(markers)))):
        env.deposited.add(i)
        env.sim.model.geom_rgba[env.sim.model.geom_name2id(markers[i].visual_geoms[0])][3] = 1.0


@pytest.mark.parametrize("variation,n_regions", [("baseline", 1), ("target_object_swap", 2)])
def test_initial_state_fails_and_spread_region_passes(variation, n_regions):
    wrapper, env = _make(variation)
    assert len(env.regions) == n_regions
    markers = env.model.mujoco_arena.markers
    assert all(env.sim.model.geom_rgba[env.sim.model.geom_name2id(m.visual_geoms[0])][3] == 0 for m in markers)
    # Every marker sits inside a region (inset by the disc radius).
    for m in markers:
        p = env.sim.data.body_xpos[env.sim.model.body_name2id(m.root_body)]
        assert env.outside_distance(p) == 0.0
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == 0.0
    _deposit(env, 1.0)
    assert wrapper.task_completed()
    assert wrapper.compute_reward() == 1.0


def test_partial_spread_gets_partial_reward_and_threshold():
    wrapper, env = _make()
    _deposit(env, 0.5)
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.45)
    env.deposited.clear()
    _deposit(env, SUCCESS_FRACTION - 0.01)
    assert not wrapper.task_completed()
    _deposit(env, SUCCESS_FRACTION)
    assert wrapper.task_completed()


def test_pressing_inside_region_deposits_and_must_lift():
    wrapper, env = _make()
    _set_region(wrapper, env)
    _drive(wrapper, ABOVE)
    assert len(env.deposited) == 0  # hovering deposits nothing
    _drive(wrapper, PRESS)
    status = env.spread_status()
    assert status["pad_contact_steps"] > 0
    assert 0 < status["deposited"] < status["markers"]
    assert status["max_outside_contact_m"] <= OUTSIDE_TOL_M
    assert not env.cheat_flags()
    # Even with every marker deposited, the sponge still on the table is not success.
    _deposit(env, 1.0)
    assert not env.pad_lifted()
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.9)
    _drive(wrapper, ABOVE)
    assert env.pad_lifted()
    assert wrapper.task_completed()


def test_pressing_outside_region_fails_and_deposits_nothing():
    wrapper, env = _make()
    _set_region(wrapper, env, dy=0.25, hy=0.09)  # region well clear of the pad
    _drive(wrapper, ABOVE)
    _drive(wrapper, PRESS)
    _drive(wrapper, ABOVE)
    status = env.spread_status()
    assert status["deposited"] == 0
    assert status["max_outside_contact_m"] > OUTSIDE_TOL_M
    assert "pressed_outside_region" in env.cheat_flags()
    _deposit(env, 1.0)
    assert env.pad_lifted()
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.45)


def test_ramming_the_sponge_into_the_table_fails():
    wrapper, env = _make()
    _set_region(wrapper, env, hx=0.085, hy=0.12)
    _drive(wrapper, ABOVE)
    _drive(wrapper, RAM)
    _drive(wrapper, ABOVE)
    flags = env.cheat_flags()
    assert env.peak_pad_force_n > FORCE_MAX_N or "arm_table_contact" in flags
    _deposit(env, 1.0)
    assert not wrapper.task_completed()


def test_arm_touching_table_fails():
    wrapper, env = _make()
    _deposit(env, 1.0)
    assert wrapper.task_completed()
    env.arm_table_contact = True
    assert "arm_table_contact" in env.cheat_flags()
    assert not wrapper.task_completed()
    assert wrapper.compute_reward() == pytest.approx(0.45)
