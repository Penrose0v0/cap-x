"""moving_target_* presets on nut_assembly (variant_dynamic.py): the hidden carrier drags the
active nut along its trajectory without rotating it, the sweep clears both pegs, nothing is
added without the preset, nut_disassembly inherits only moving_all_*, the on-peg success
check is unchanged and the prompt announces the motion. moving_all_*: both pegs slide on
their own paths (clear of each other and of the nuts, within the arm's reach) and success
follows the moving peg."""

import math

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_nut_assembly_variants import (  # noqa: E402
    PEG_BODY_NAMES,
    PEG_MAX_REACH_M,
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


def test_disassembly_inherits_only_the_moving_all_presets():
    # moving_target_* would drag the seated nut off its peg; moving_all_* moves the pegs.
    assert "moving_target_slow" not in DISASSEMBLY_VARIATIONS and "moving_target_fast" not in DISASSEMBLY_VARIATIONS
    assert "moving_all_slow" in DISASSEMBLY_VARIATIONS and "moving_all_fast" in DISASSEMBLY_VARIATIONS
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


# ----------------------------------------------------------------------------------------
# moving_all_*: the pegs move too
# ----------------------------------------------------------------------------------------


def _peg_secondaries(env):
    return {ref: carrier for carrier, ref, kind in env._moving_secondaries if kind == "body"}


def _base_xy(env):
    return np.array(env.sim.data.body_xpos[env.sim.model.body_name2id(env.robots[0].robot_model.root_body)][:2])


@pytest.mark.parametrize("variation", ["moving_all_slow", "moving_all_fast"])
def test_moving_all_slides_both_pegs_on_their_own_paths(variation):
    wrapper, env = _make(variation, seed=1)
    pegs = _peg_secondaries(env)
    assert set(pegs) == set(PEG_BODY_NAMES)
    assert env.moving_target is not None  # the active nut still moves on its carrier
    model = env.sim.model
    bids = {name: model.body_name2id(name) for name in PEG_BODY_NAMES}
    # Each peg got its own pair of slide joints.
    for name, bid in bids.items():
        assert model.body_jntnum[bid] == 2, name
    z0 = {name: float(env.sim.data.body_xpos[bid][2]) for name, bid in bids.items()}
    start = {name: np.array(env.sim.data.body_xpos[bid][:2]) for name, bid in bids.items()}
    disp0 = {name: pegs[name].displacement(pegs[name].elapsed(env.sim))[0] for name in bids}
    for _ in range(40):  # 2 s
        wrapper._step_once()
    directions = []
    for name, bid in bids.items():
        carrier = pegs[name]
        expected = start[name] + carrier.displacement(carrier.elapsed(env.sim))[0] - disp0[name]
        now = np.array(env.sim.data.body_xpos[bid][:2])
        assert np.linalg.norm(now - expected) < 0.002, name
        assert np.linalg.norm(now - start[name]) > 0.03, name
        assert abs(float(env.sim.data.body_xpos[bid][2]) - z0[name]) < 1e-6, name  # no sinking or lifting
        directions.append(np.asarray(carrier.direction))
    assert not np.allclose(directions[0], directions[1])
    status = env.moving_target_status()
    assert len(status["secondaries"]) >= 2


@pytest.mark.parametrize("variation", [["moving_all_slow"], ["moving_all_fast", "both_nuts"], ["moving_all_slow", "distractor_object"]])
def test_moving_all_paths_keep_clear_and_within_reach(variation):
    for seed in range(4):
        _, env = _make(variation, seed=seed)
        movers = env._all_movers()
        assert all(c.clearance_m >= 0.0 for c in movers), (variation, seed, [c.clearance_m for c in movers])
        base = _base_xy(env)
        for name, carrier in _peg_secondaries(env).items():
            for end in carrier.segment:
                assert np.linalg.norm(np.asarray(end) - base) <= PEG_MAX_REACH_M + 0.01, (variation, seed, name)


def test_success_follows_the_moving_peg():
    wrapper, env = _make("moving_all_fast", seed=3)
    nut = env._moving_target_object()
    peg_bid = env.peg1_body_id if env._active_nut_name == "SquareNut" else env.peg2_body_id
    peg_xy = np.array(env.sim.data.body_xpos[peg_bid][:2])
    env.sim.data.set_joint_qpos(
        nut.joints[0],
        np.r_[peg_xy[0], peg_xy[1], env.table_offset[2] + CARRIER_CLEARANCE_M + NUT_HALF_THICKNESS_M, 1.0, 0.0, 0.0, 0.0],
    )
    env.sim.forward()
    for _ in range(40):  # 2 s: the peg carries the seated nut ~12 cm
        wrapper._step_once()
    now = np.array(env.sim.data.body_xpos[peg_bid][:2])
    assert np.linalg.norm(now - peg_xy) > 0.05
    assert np.linalg.norm(_nut_pos(env)[:2] - now) < 0.02
    assert wrapper.task_completed()


def test_moving_all_prompt_announces_the_pegs():
    slow = resolve_prompt("nut_assembly", "moving_all_slow")
    fast = resolve_prompt("nut_assembly", "moving_all_fast")
    assert "3 cm per second" in slow and "6 cm per second" in fast
    assert "peg" in slow.lower() and "pegs do not move" not in slow.lower()
