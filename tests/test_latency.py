"""latency_* presets (capx/envs/simulators/variant_latency.py): charging LLM and perception time."""

from __future__ import annotations

import time

import pytest

from capx.envs.simulators import variant_latency as vl
from capx.envs.simulators.variant_prompts import resolve_prompt


class _FakeRobosuite:
    def __init__(self, cfg):
        self.variation_config = cfg
        self.control_freq = 20


class _FakeEnv:
    """Just enough of a RobosuiteBaseEnv: a step counter and advance_time."""

    def __init__(self, cfg):
        self.robosuite_env = _FakeRobosuite(cfg)
        self._sim_step_count = 0

    def advance_time(self, seconds):
        steps = int(round(seconds * self.robosuite_env.control_freq))
        self._sim_step_count += steps
        return steps


def test_perception_names():
    for name in ["get_observation", "get_object_pose", "sample_grasp_pose", "get_handle0_pos",
                 "detect_object_owlvit", "segment_sam3_text_prompt", "segment_sam2"]:
        assert vl.is_perception_function(name), name
    for name in ["goto_pose", "open_gripper", "solve_ik_arm0", "get_arm0_gripper_pose",
                 "move_to_joints_arm1", "update_handle0_pose_viser"]:
        assert not vl.is_perception_function(name), name


def test_fixed_mode_charges_constants():
    env = _FakeEnv(vl.LATENCY_PRESETS["latency_fixed"])
    assert vl.charge(env, "llm", 37.0) == 5.0
    assert env._sim_step_count == 100
    assert vl.charge(env, "perception", 3.0) == 0.5
    assert env._sim_step_count == 110
    s = vl.latency_summary(env)
    assert s == {"llm_s": 5.0, "perception_s": 0.5, "llm_calls": 1.0, "perception_calls": 1.0}


def test_wallclock_mode_charges_measured_time():
    env = _FakeEnv({"latency": {"mode": "wallclock", "scale": 2.0}})
    assert vl.charge(env, "llm", 1.5) == 3.0
    assert env._sim_step_count == 60


def test_no_preset_is_a_noop():
    env = _FakeEnv({})
    assert vl.charge(env, "llm", 10.0) == 0.0
    assert env._sim_step_count == 0
    fn = lambda: 1  # noqa: E731
    assert vl.wrap_api_function(env, "get_observation", fn) is fn


def test_wrapper_charges_perception_once_and_skips_motion():
    env = _FakeEnv(vl.LATENCY_PRESETS["latency_fixed"])

    def get_object_pose():
        return inner()

    def inner_raw():
        return "pose"

    inner = vl.wrap_api_function(env, "get_observation", inner_raw)
    outer = vl.wrap_api_function(env, "get_object_pose", get_object_pose)
    assert outer() == "pose"
    assert env._sim_step_count == 10  # one 0.5 s charge, not two

    def detect_and_move():
        env._sim_step_count += 7  # a perception helper that steps the sim itself
        return None

    wrapped = vl.wrap_api_function(env, "detect_thing", detect_and_move)
    wrapped()
    assert env._sim_step_count == 17

    goto = vl.wrap_api_function(env, "goto_pose", lambda: None)
    goto()
    assert env._sim_step_count == 17


def test_wrapper_charges_even_when_the_call_raises():
    env = _FakeEnv(vl.LATENCY_PRESETS["latency_wallclock"])

    def get_observation():
        time.sleep(0.06)
        raise RuntimeError("camera")

    wrapped = vl.wrap_api_function(env, "get_observation", get_observation)
    with pytest.raises(RuntimeError):
        wrapped()
    assert env._sim_step_count >= 1
    assert env._latency_depth == 0


@pytest.mark.parametrize(
    "task", ["cube_lifting", "cube_stack", "cube_restack", "cube_unstack", "nut_assembly", "two_arm_handover", "two_arm_lift"]
)
@pytest.mark.parametrize("preset,marker", [("latency_fixed", "about 5 s pass"), ("latency_wallclock", "tens of seconds")])
def test_prompts(task, preset, marker):
    for speed in ("moving_target_slow", "moving_target_fast"):
        text = resolve_prompt(task, [speed, preset])
        assert marker in text
        assert "take no simulated time" not in text
        # order of the preset list does not matter
        assert resolve_prompt(task, [preset, speed]) == text
    # a static scene keeps the yaml's own prompt
    assert resolve_prompt(task, preset) is None
