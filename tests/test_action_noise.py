"""perturb_target_position: no-op without the preset, Gaussian per-call noise, one bias per episode."""
from types import SimpleNamespace

import numpy as np

from capx.envs.simulators.variant_action_noise import ACTION_NOISE_PRESETS, perturb_target_position


def _env(variation_config, seed=0):
    return SimpleNamespace(robosuite_env=SimpleNamespace(variation_config=variation_config), _rng=np.random.default_rng(seed), _sim_step_count=0)


def test_no_noise_without_preset():
    env = _env({})
    target = np.array([0.5, 0.1, 0.2])
    assert np.array_equal(perturb_target_position(env, target), target)


def test_per_call_noise_has_the_configured_spread():
    env = _env(ACTION_NOISE_PRESETS["action_noise_10mm"])
    offsets = np.array([perturb_target_position(env, np.zeros(3)) for _ in range(4000)])
    assert abs(offsets[:, 0].std() - 0.010) < 0.001
    assert abs(offsets[:, 2].std() - 0.005) < 0.001
    assert abs(offsets.mean()) < 0.001


def test_bias_is_fixed_within_an_episode_and_redrawn_after_reset():
    env = _env(ACTION_NOISE_PRESETS["action_bias_20mm"])
    first = perturb_target_position(env, np.zeros(3))
    env._sim_step_count = 300
    assert np.array_equal(perturb_target_position(env, np.zeros(3)), first)
    assert 0.0 < np.linalg.norm(first) < 0.1
    env._sim_step_count = 0  # a reset restarts the step counter
    assert not np.array_equal(perturb_target_position(env, np.zeros(3)), first)
