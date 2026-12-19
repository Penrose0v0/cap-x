"""moving_target_* presets on nut_assembly (variant_dynamic.py): the hidden carrier drags the
active nut along its trajectory without rotating it, the sweep clears both pegs, nothing is
added without the preset, nut_disassembly does not inherit the presets, the on-peg success
check is unchanged and the prompt announces the motion."""

import math

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_nut_assembly_variants import (  # noqa: E402
    FrankaRobosuiteNutAssemblyVariantsLowLevel,
    VARIATIONS,
)
from capx.envs.simulators.robosuite_nut_disassembly_variants import VARIATIONS as DISASSEMBLY_VARIATIONS  # noqa: E402
from capx.envs.simulators.variant_dynamic import CARRIER_CLEARANCE_M, MOVING_TARGET_PRESETS  # noqa: E402
from capx.envs.simulators.variant_prompts import resolve_prompt  # noqa: E402

NUT_HALF_THICKNESS_M = 0.01


def _make(variation="moving_target_slow", seed=0):
    wrapper = FrankaRobosuiteNutAssemblyVariantsLowLevel(
        privileged=True, enable_render=False, variation=variation, seed=seed
    )
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _nut_pos(env):
    return np.array(env.sim.data.body_xpos[env.obj_body_id[env._active_nut_name]])


def _nut_yaw_deg(env):
    m = np.array(env.sim.data.body_xmat[env.obj_body_id[env._active_nut_name]]).reshape(3, 3)
    return math.degrees(math.atan2(m[1, 0], m[0, 0]))


def _peg_xy(env):
    peg = env.peg1_body_id if env._active_nut_name == "SquareNut" else env.peg2_body_id
    return np.array(env.sim.data.body_xpos[peg][:2])


def test_presets_are_registered():
    assert all(name in VARIATIONS for name in MOVING_TARGET_PRESETS)
    assert VARIATIONS["moving_target_slow"]["moving_target"]["speed_mps"] == 0.03
    assert VARIATIONS["moving_target_fast"]["moving_target"]["speed_mps"] == 0.06


def test_disassembly_does_not_inherit_the_presets():
    assert not any(name in DISASSEMBLY_VARIATIONS for name in MOVING_TARGET_PRESETS)
    assert "both_nuts" in DISASSEMBLY_VARIATIONS


def test_baseline_has_no_carrier():
    wrapper, env = _make("baseline")
    assert env.moving_target is None
    assert env.moving_target_status() is None
    with pytest.raises(ValueError):
        env.sim.model.body_name2id("moving_target_carrier")
    # The nut rests on the table itself.
    assert abs(_nut_pos(env)[2] - env.table_offset[2] - NUT_HALF_THICKNESS_M) < 0.003


@pytest.mark.parametrize("variation", ["moving_target_slow", "moving_target_fast"])
def test_nut_follows_the_carrier_without_rotating(variation):
    wrapper, env = _make(variation, seed=2)
    speed = MOVING_TARGET_PRESETS[variation]["moving_target"]["speed_mps"]
    status = env.moving_target_status()
    # This wrapper's settle steps already drive the carrier (they go through robosuite's
    # step), so the clock has 5 s on it at the end of reset.
    assert status["speed_mps"] == speed
    assert status["elapsed_s"] == pytest.approx(5.0, abs=0.06)
    start = _nut_pos(env)
    yaw0 = _nut_yaw_deg(env)
    disp0 = np.array(status["displacement_xy"])
    assert abs(start[2] - env.table_offset[2] - CARRIER_CLEARANCE_M - NUT_HALF_THICKNESS_M) < 0.003
    slips, yaws, travelled = [], [], []
    t0 = wrapper.get_current_time_s()
    for _ in range(160):  # 8 s: at least one reversal at both speeds
        wrapper._step_once()
        status = env.moving_target_status()
        expected = start[:2] + np.array(status["displacement_xy"]) - disp0
        slips.append(np.linalg.norm(_nut_pos(env)[:2] - expected))
        yaws.append(abs((_nut_yaw_deg(env) - yaw0 + 180.0) % 360.0 - 180.0))
        travelled.append(np.linalg.norm(_nut_pos(env)[:2] - start[:2]))
    # The wrapper's clock runs at sim rate (its step counter is advanced twice per step).
    assert wrapper.get_current_time_s() - t0 == pytest.approx(8.0, abs=0.06)
    assert status["elapsed_s"] == pytest.approx(13.0, abs=0.06)
    assert max(slips) < 0.008, max(slips)
    assert max(yaws) < 5.0, max(yaws)
    # The nut really travelled, it is not just the carrier's bookkeeping.
    assert max(travelled) > 0.05
    assert abs(_nut_pos(env)[2] - start[2]) < 0.003
    assert not wrapper.task_completed()


def test_direction_and_phase_are_seeded():
    _, env_a = _make(seed=7)
    _, env_b = _make(seed=7)
    _, env_c = _make(seed=8)
    assert np.allclose(env_a.moving_target.direction, env_b.moving_target.direction)
    assert env_a.moving_target.phase0 == env_b.moving_target.phase0
    assert not np.allclose(env_a.moving_target.direction, env_c.moving_target.direction)


@pytest.mark.parametrize("variation", [["moving_target_slow"], ["moving_target_fast", "both_nuts"], ["moving_target_slow", "distractor_object"]])
def test_sweep_clears_the_pegs_and_the_other_nut(variation):
    for seed in range(4):
        wrapper, env = _make(variation, seed=seed)
        st = env.moving_target_status()
        assert st["clearance_m"] >= 0.0, (variation, seed, st)
        obstacles = env._moving_target_obstacles()
        peg_xys = [np.array(env.sim.data.body_xpos[b][:2]) for b in (env.peg1_body_id, env.peg2_body_id)]
        assert len(obstacles) >= 2
        for peg_xy in peg_xys:
            assert any(np.allclose(np.asarray(xy), peg_xy) for xy, _ in obstacles)
        if len(variation) > 1:
            assert len(obstacles) == 3  # the other nut is on the table
        a, b = env.moving_target.swept_segment(np.array(st["start_xy"]), np.array(st["direction_xy"]), env.moving_target.phase0)
        for peg_xy in peg_xys:
            for point in np.linspace(a, b, 21):
                assert np.linalg.norm(point - peg_xy) >= 0.05
        half = np.asarray(env.table_full_size[:2]) / 2.0 - 0.08
        assert (np.abs(np.stack([a, b]) - np.asarray(env.table_offset[:2])) <= half + 1e-9).all()


def test_target_object_swap_moves_the_round_nut():
    wrapper, env = _make(["moving_target_slow", "target_object_swap"], seed=1)
    assert env._active_nut_name == "RoundNut"
    assert env._moving_target_object().name == "RoundNut"
    start = _nut_pos(env)
    travel = []
    for _ in range(40):
        wrapper._step_once()
        travel.append(np.linalg.norm(_nut_pos(env)[:2] - start[:2]))
    # Largest excursion: where the nut is after 2 s depends on the seeded phase.
    assert max(travel) > 0.02, max(travel)


def test_seated_nut_still_counts_as_success():
    wrapper, env = _make("moving_target_fast", seed=3)
    peg_xy = _peg_xy(env)
    env.sim.data.set_joint_qpos(
        env._moving_target_object().joints[0],
        np.r_[peg_xy[0], peg_xy[1], env.table_offset[2] + CARRIER_CLEARANCE_M + NUT_HALF_THICKNESS_M, 1.0, 0.0, 0.0, 0.0],
    )
    env.sim.forward()
    for _ in range(40):  # the carrier keeps moving under the seated nut
        wrapper._step_once()
    assert wrapper.task_completed()
    assert np.linalg.norm(_nut_pos(env)[:2] - peg_xy) < 0.03


def test_observation_images_are_current():
    """Without video recording robosuite only renders when asked; a moving nut must not be
    perceived where it was at reset."""
    wrapper_r = FrankaRobosuiteNutAssemblyVariantsLowLevel(privileged=True, enable_render=True, variation="moving_target_fast", seed=4)
    wrapper_r.reset(seed=4)
    first = np.asarray(wrapper_r.get_observation()["robot0_robotview"]["images"]["rgb"]).copy()
    for _ in range(60):
        wrapper_r._step_once()
    later = np.asarray(wrapper_r.get_observation()["robot0_robotview"]["images"]["rgb"])
    assert first.shape == later.shape
    assert (first != later).any()


def test_prompt_announces_the_motion():
    slow = resolve_prompt("nut_assembly", "moving_target_slow")
    fast = resolve_prompt("nut_assembly", "moving_target_fast")
    assert "3 cm per second" in slow and "6 cm per second" in fast
    assert "pegs do not move" in slow.lower()
    assert resolve_prompt("nut_disassembly", "baseline") is None or "cm per second" not in resolve_prompt("nut_disassembly", "baseline")
