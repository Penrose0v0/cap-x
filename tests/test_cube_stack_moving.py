"""moving_target_* presets on cube_stack (variant_dynamic.py): the hidden carrier drags the
picked cube (cubeA) along its trajectory, the base cube stays put and the sweep avoids it,
nothing is added without the preset, episodes are seeded, and the stack success check is
unchanged."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_cubes_variants import (  # noqa: E402
    VARIATIONS,
    FrankaRobosuiteCubesVariantsLowLevel,
)
from capx.envs.simulators.variant_dynamic import CARRIER_CLEARANCE_M, MOVING_TARGET_PRESETS  # noqa: E402
from capx.envs.simulators.variant_prompts import resolve_prompt  # noqa: E402


def _make(variation="moving_target_slow", seed=0):
    wrapper = FrankaRobosuiteCubesVariantsLowLevel(
        privileged=True, enable_render=False, variation=variation, seed=seed
    )
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _pos(env, body_id):
    return np.array(env.sim.data.body_xpos[body_id])


def test_presets_are_registered():
    assert all(name in VARIATIONS for name in MOVING_TARGET_PRESETS)


def test_baseline_has_no_carrier():
    wrapper, env = _make("baseline")
    assert env.moving_target is None
    assert env.moving_target_status() is None
    with pytest.raises(ValueError):
        env.sim.model.body_name2id("moving_target_carrier")
    # Both cubes rest on the table itself.
    for body, half in ((env.cubeA_body_id, env.cube_A_length), (env.cubeB_body_id, env.cube_B_length)):
        assert abs(_pos(env, body)[2] - env.table_offset[2] - half) < 0.003


@pytest.mark.parametrize("variation", ["moving_target_slow", "moving_target_fast"])
def test_cube_a_follows_the_carrier_and_cube_b_stays(variation):
    wrapper, env = _make(variation, seed=2)
    speed = MOVING_TARGET_PRESETS[variation]["moving_target"]["speed_mps"]
    start_a = _pos(env, env.cubeA_body_id)
    start_b = _pos(env, env.cubeB_body_id)
    # cubeA sits on the slab, 2 mm above the table; cubeB on the table.
    assert abs(start_a[2] - env.table_offset[2] - CARRIER_CLEARANCE_M - env.cube_A_length) < 0.003
    assert abs(start_b[2] - env.table_offset[2] - env.cube_B_length) < 0.003
    slips = []
    for _ in range(160):  # 8 s: at least one reversal at both speeds
        wrapper._step_once()
        status = env.moving_target_status()
        expected = start_a[:2] + np.array(status["displacement_xy"])
        slips.append(np.linalg.norm(_pos(env, env.cubeA_body_id)[:2] - expected))
    assert status["speed_mps"] == speed
    assert status["elapsed_s"] == pytest.approx(8.0, abs=0.06)
    assert max(slips) < 0.008, max(slips)
    travelled = np.linalg.norm(_pos(env, env.cubeA_body_id)[:2] - start_a[:2])
    assert travelled > 0.02
    assert abs(_pos(env, env.cubeA_body_id)[2] - start_a[2]) < 0.003
    # The base cube never moved.
    assert np.linalg.norm(_pos(env, env.cubeB_body_id) - start_b) < 0.002
    assert not wrapper.task_completed()


def test_sweep_clears_the_base_cube_and_the_table_edge():
    for seed in range(6):
        wrapper, env = _make("moving_target_fast", seed=seed)
        st = env.moving_target_status()
        assert st["clearance_m"] >= 0.0, (seed, st)
        a, b = env.moving_target.swept_segment(
            np.array(st["start_xy"]), np.array(st["direction_xy"]), env.moving_target.phase0
        )
        assert np.abs(np.concatenate([a, b])).max() <= 0.32 + 1e-9
        # Two full periods; cubeB must not be touched by the sliding cubeA.
        start_b = _pos(env, env.cubeB_body_id)
        for _ in range(int(2 * 0.4 / 0.06 * 20)):
            wrapper._step_once()
            assert not env.check_contact(env.cubeA, env.cubeB)
        assert np.linalg.norm(_pos(env, env.cubeB_body_id) - start_b) < 0.002, seed


def test_sweep_clears_the_third_cube_and_a_distractor():
    for seed in range(3):
        _, env = _make(["moving_target_slow", "stack_3_cubes"], seed=seed)
        assert env.moving_target_status()["clearance_m"] >= 0.0
        assert len(env._moving_target_obstacles()) == 2
        _, env = _make(["moving_target_slow", "distractor_object"], seed=seed)
        assert env.moving_target_status()["clearance_m"] >= 0.0
        assert len(env._moving_target_obstacles()) == 2


def test_direction_and_phase_are_seeded():
    _, env_a = _make(seed=7)
    _, env_b = _make(seed=7)
    _, env_c = _make(seed=8)
    assert np.allclose(env_a.moving_target.direction, env_b.moving_target.direction)
    assert env_a.moving_target.phase0 == env_b.moving_target.phase0
    assert not np.allclose(env_a.moving_target.direction, env_c.moving_target.direction)


def test_stack_success_is_unchanged_and_a_placed_cube_stays():
    wrapper, env = _make("moving_target_fast", seed=3)
    pos_b = _pos(env, env.cubeB_body_id)
    env.sim.data.set_joint_qpos(
        env.cubeA.joints[0],
        np.r_[pos_b[0], pos_b[1], pos_b[2] + env.cube_B_length + env.cube_A_length + 0.001, 1, 0, 0, 0],
    )
    env.sim.data.set_joint_qvel(env.cubeA.joints[0], np.zeros(6))
    env.sim.forward()
    for _ in range(60):  # 3 s with the slab still sweeping underneath
        wrapper._step_once()
    assert wrapper.task_completed()
    assert np.linalg.norm(_pos(env, env.cubeA_body_id)[:2] - pos_b[:2]) < 0.005


def test_prompt_announces_the_motion():
    slow = resolve_prompt("cube_stack", "moving_target_slow")
    fast = resolve_prompt("cube_stack", "moving_target_fast")
    assert "3 cm per second" in slow and "6 cm per second" in fast
    assert "red cube" in slow and "green cube does not move" in slow


# ----------------------- moving_all_* (everything on the table moves) -----------------------

from capx.envs.simulators.variant_dynamic import _segment_segment_distance  # noqa: E402


def _follow_slip(env, body_id, carrier, start_xy):
    expected = start_xy + np.array(carrier.status(env.sim)["displacement_xy"])
    return float(np.linalg.norm(_pos(env, body_id)[:2] - expected))


def test_moving_all_gives_each_cube_its_own_carrier():
    wrapper, env = _make("moving_all_fast", seed=2)
    movers = env._all_movers()
    assert [c.contact_bit for c in movers] == [2, 4]
    assert env.moving_target is movers[0]
    (base_carrier, base_obj, kind), = env._moving_secondaries
    assert base_obj is env.cubeB and kind == "object"
    # Each cube touches only its own slab.
    for obj, bit in ((env.cubeA, 2), (env.cubeB, 4)):
        for name in obj.contact_geoms:
            gid = env.sim.model.geom_name2id(name)
            assert env.sim.model.geom_conaffinity[gid] & bit
            assert not env.sim.model.geom_conaffinity[gid] & (6 ^ bit)
    for carrier, bit in zip(movers, (2, 4)):
        gid = env.sim.model.geom_name2id(f"{carrier.name}_g0")
        assert env.sim.model.geom_contype[gid] == bit and env.sim.model.geom_conaffinity[gid] == bit
    status = env.moving_target_status()
    assert len(status["secondaries"]) == 1
    assert not np.allclose(status["direction_xy"], status["secondaries"][0]["direction_xy"])


@pytest.mark.parametrize("variation", ["moving_all_slow", "moving_all_fast"])
def test_moving_all_moves_both_cubes_apart(variation):
    wrapper, env = _make(variation, seed=2)
    target, base = env._all_movers()
    start_a = _pos(env, env.cubeA_body_id)[:2]
    start_b = _pos(env, env.cubeB_body_id)[:2]
    # Both cubes rest on their slabs, 2 mm above the table.
    assert abs(_pos(env, env.cubeB_body_id)[2] - env.table_offset[2] - CARRIER_CLEARANCE_M - env.cube_B_length) < 0.003
    slips, travel = [], []
    for _ in range(160):  # 8 s
        wrapper._step_once()
        slips.append(max(_follow_slip(env, env.cubeA_body_id, target, start_a),
                         _follow_slip(env, env.cubeB_body_id, base, start_b)))
        travel.append(np.linalg.norm(_pos(env, env.cubeB_body_id)[:2] - start_b))
        assert not env.check_contact(env.cubeA, env.cubeB)
    assert max(slips) < 0.008, max(slips)
    # The base cube really travelled (largest excursion: its position at 8 s depends on the seeded phase).
    assert max(travel) > 0.02, max(travel)
    assert base.status(env.sim)["speed_mps"] == target.status(env.sim)["speed_mps"]
    assert not wrapper.task_completed()


def test_moving_all_paths_keep_clear():
    for seed in range(6):
        _, env = _make("moving_all_fast", seed=seed)
        target, base = env._all_movers()
        assert target.radius_m == env.MOVING_TARGET_RADIUS_M
        assert base.radius_m == env._moving_object_radius(env.cubeB)
        d = _segment_segment_distance(*target.segment, *base.segment)
        needed = target.radius_m + base.radius_m + target.cfg["obstacle_margin_m"]
        # The two start spots can be closer than `needed` (then no direction is clear and the
        # least bad is kept); the paths never come closer than the faces touching (4.5 cm).
        assert d >= min(needed, 0.055) - 1e-9, (seed, d)
        if base.clearance_m >= 0.0:
            assert d >= needed - 1e-9, (seed, d)


def test_moving_all_without_the_preset_cubes_stay():
    _, env = _make("moving_target_fast", seed=2)
    assert env.moving_secondaries == []
    assert "secondaries" not in env.moving_target_status()


def test_moving_all_third_cube_and_distractor_move_too():
    _, env = _make(["moving_all_slow", "stack_3_cubes", "distractor_object"], seed=1)
    objs = [obj for _, obj, _ in env._moving_secondaries]
    assert objs[:2] == [env.cubeB, env.cubeC] and objs[2] is env.distractor_objects[0]
    assert [c.contact_bit for c in env._all_movers()] == [2, 4, 8, 16]
    # Each secondary avoids the others' start spots; the target avoids all of them.
    assert len(env._moving_target_obstacles()) == 3
    assert len(env._moving_secondary_obstacles("cubeB")) == 2


def test_red_cube_rides_on_the_moving_green_cube():
    wrapper, env = _make("moving_all_fast", seed=3)
    pos_b = _pos(env, env.cubeB_body_id)
    env.sim.data.set_joint_qpos(
        env.cubeA.joints[0],
        np.r_[pos_b[0], pos_b[1], pos_b[2] + env.cube_B_length + env.cube_A_length + 0.001, 1, 0, 0, 0],
    )
    env.sim.data.set_joint_qvel(env.cubeA.joints[0], np.zeros(6))
    env.sim.forward()
    for _ in range(60):  # 3 s, cubeB sliding (and reversing at the fast tier) underneath
        wrapper._step_once()
    assert np.linalg.norm(_pos(env, env.cubeB_body_id)[:2] - pos_b[:2]) > 0.02  # it did move
    assert wrapper.task_completed()
    assert np.linalg.norm(_pos(env, env.cubeA_body_id)[:2] - _pos(env, env.cubeB_body_id)[:2]) < 0.005


def test_moving_all_prompt():
    for name, cm in (("moving_all_slow", 3), ("moving_all_fast", 6)):
        text = resolve_prompt("cube_stack", name)
        assert f"{cm} cm per second" in text
        assert "does not move" not in text
        assert "The green cube is moving too" in text and "its own direction" in text
        assert "set the red cube down on the green cube where the green cube will be" in text
    tinted = resolve_prompt("cube_stack", ["moving_all_slow", "color_shift_mild"])
    assert "The larger cube is moving too" in tinted and "green" not in tinted.split("Goal")[1].split("\n")[0]
