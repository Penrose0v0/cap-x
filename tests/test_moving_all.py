"""moving_all_* presets (variant_dynamic.py) on the single-object tasks: without distractors
they behave exactly like moving_target_*; with `distractor_object` the distractor moves on its
own carrier (own contact bit, direction, phase), never runs into the target, stays on the
table; the prompts add one sentence. cube_stack's base cube is covered in
test_cube_stack_moving.py."""

import numpy as np
import pytest

robosuite = pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_cube_lift_variants import FrankaRobosuiteCubeLiftVariantsLowLevel  # noqa: E402
from capx.envs.simulators.robosuite_cubes_restack_variants import FrankaRobosuiteCubesRestackVariantsLowLevel  # noqa: E402
from capx.envs.simulators.robosuite_cubes_unstack_variants import FrankaRobosuiteCubesUnstackVariantsLowLevel  # noqa: E402
from capx.envs.simulators.robosuite_handover_variants import RobosuiteHandoverVariantsEnv  # noqa: E402
from capx.envs.simulators.robosuite_two_arm_lift_variants import RobosuiteTwoArmLiftVariantsEnv  # noqa: E402
from capx.envs.simulators.variant_dynamic import MOVING_TARGET_PRESETS  # noqa: E402
from capx.envs.simulators.variant_prompts import resolve_prompt  # noqa: E402

TASKS = {
    "cube_lifting": (FrankaRobosuiteCubeLiftVariantsLowLevel, False),
    "cube_restack": (FrankaRobosuiteCubesRestackVariantsLowLevel, False),
    "cube_unstack": (FrankaRobosuiteCubesUnstackVariantsLowLevel, False),
    "two_arm_handover": (RobosuiteHandoverVariantsEnv, False),
    # two_arm_lift's get_observation needs a render camera.
    "two_arm_lift": (RobosuiteTwoArmLiftVariantsEnv, True),
}


def _make(task, variation, seed=0):
    cls, render = TASKS[task]
    wrapper = cls(privileged=True, enable_render=render, variation=variation, seed=seed)
    wrapper.reset(seed=seed)
    return wrapper, wrapper.robosuite_env


def _xy(env, obj):
    return np.array(env.sim.data.body_xpos[env.sim.model.body_name2id(obj.root_body)][:2])


@pytest.mark.parametrize("task", sorted(TASKS))
def test_presets_registered(task):
    _, env = _make(task, "moving_all_slow")
    assert all(name in type(env).PRESETS for name in MOVING_TARGET_PRESETS)


@pytest.mark.parametrize("task", sorted(TASKS))
def test_without_distractors_moving_all_is_moving_target(task):
    _, env_t = _make(task, "moving_target_fast", seed=4)
    _, env_a = _make(task, "moving_all_fast", seed=4)
    assert env_a.moving_secondaries == []
    assert "secondaries" not in env_a.moving_target_status()
    a, b = env_t.moving_target, env_a.moving_target
    assert np.allclose(a.direction, b.direction) and a.phase0 == b.phase0
    assert np.allclose(a.start_xy, b.start_xy)


@pytest.mark.parametrize("task", sorted(TASKS))
def test_the_distractor_moves_on_its_own_carrier(task):
    wrapper, env = _make(task, ["distractor_object", "moving_all_slow"], seed=1)
    target_obj = env._moving_target_object()
    (carrier, distractor, kind), = env._moving_secondaries
    assert kind == "object" and distractor is env.distractor_objects[0]
    assert [c.contact_bit for c in env._all_movers()] == [2, 4]
    assert carrier.radius_m == 0.02
    assert not np.allclose(carrier.direction, env.moving_target.direction)
    start = _xy(env, distractor)
    z0 = float(env.sim.data.body_xpos[env.sim.model.body_name2id(distractor.root_body)][2])
    slips, travelled = [], 0.0
    for _ in range(160):  # 8 s at 3 cm/s
        wrapper._step_once()
        expected = start + np.array(carrier.status(env.sim)["displacement_xy"])
        slips.append(float(np.linalg.norm(_xy(env, distractor) - expected)))
        travelled = max(travelled, float(np.linalg.norm(_xy(env, distractor) - start)))
        assert not env.check_contact(target_obj, distractor)
    assert max(slips) < 0.01, max(slips)
    assert travelled > 0.05
    z1 = float(env.sim.data.body_xpos[env.sim.model.body_name2id(distractor.root_body)][2])
    assert abs(z1 - z0) < 0.015  # still standing on the table
    # The path keeps the two footprints apart where the table allows it (the narrow handover
    # table and two_arm_lift's corner spot often do not: least bad direction, clearance < 0).
    assert carrier.clearance_m > -0.04


def test_restack_side_cube_moves_too():
    _, env = _make("cube_restack", ["stack_3_cubes", "distractor_object", "moving_all_fast"], seed=0)
    objs = [obj for _, obj, _ in env._moving_secondaries]
    assert objs == [env.cubeC, env.distractor_objects[0]]
    assert [c.contact_bit for c in env._all_movers()] == [2, 4, 8]


def test_unstack_tower_top_is_not_a_secondary():
    _, env = _make("cube_unstack", ["unstack_3_cubes", "moving_all_slow"], seed=0)
    assert env.moving_secondaries == []


@pytest.mark.parametrize("task", ["cube_lifting", "cube_restack", "cube_unstack", "two_arm_handover", "two_arm_lift"])
def test_prompt_adds_the_others_sentence(task):
    for speed, cm in (("slow", 3), ("fast", 6)):
        moving = resolve_prompt(task, f"moving_target_{speed}")
        everything = resolve_prompt(task, f"moving_all_{speed}")
        assert f"{cm} cm per second" in everything
        assert "Any other object on the table may be moving too" in everything
        assert everything.replace(" Any other object on the table may be moving too, each along its own path.", "") == moving
