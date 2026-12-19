# Latency presets: thinking and perceiving take simulated time

Status: implemented 2026-12-14 on branch `dynamic-latency` (worktree), not committed.
Code: `capx/envs/simulators/variant_latency.py`.

Without these presets the simulation only advances inside motion primitives. While the LLM
writes code, and while a perception call (SAM3, GraspNet, OWL-ViT ...) runs, the scene is
frozen, so a moving object waits for the policy. Under a latency preset the arm holds its
command (`RobosuiteBaseEnv.advance_time`, which steps `_step_once`) and the simulation runs
on for the time those take, as in LIBERO-Dynamic's inference-latency model.

| Preset | LLM query | Perception call |
|---|---|---|
| `latency_fixed` | 5 s each | 0.5 s each |
| `latency_wallclock` | measured wall-clock time | measured wall-clock time |

`latency_fixed` is reproducible. `latency_wallclock` is closest to a real robot but depends on
API and GPU load. Both compose with any preset, e.g. `moving_target_slow+latency_fixed` or
`moving_all_fast+latency_wallclock`. They are registered on the seven tasks that have moving
presets. On a static scene they only make the video longer.

## What is charged, and when

- **LLM time** (`capx/envs/trial.py`, `_charge_llm_time`):
  - Initial generation: the time from the initial visual-feedback capture to the first code.
    Charged before that code runs, so the image the model planned from is out of date when
    its code starts.
  - Multi-turn: every decision that ends in REGENERATE, charged before the new code runs.
  - A FINISH decision is not charged; the episode is scored as it stands.
- **Perception time** (`capx/envs/tasks/base.py` binds every API function through
  `wrap_api_function`):
  - Charged: the perception functions, i.e. `get_observation`, `get_object_pose`,
    `sample_grasp_pose`, `get_*_pose` of objects, `get_handle*_pos`, and `detect_*`,
    `segment_*`, `point_prompt_*`, `grasp_plan*`. The charge is applied after the call
    returns, so its answer describes the scene at the start of the call.
  - Nested calls are charged once. A perception call that stepped the simulation itself is
    not charged again.
  - Never charged: motion, gripper, proprioception (`get_arm*_gripper_pose`), IK.
- **Logs:**
  - Each charge is recorded in `env._latency_log`, which is reset every episode.
  - The trial log prints `[latency] ...` lines and a per-trial total. These are printed
    outside the exec'd code, so the model never sees them.

## Step budget

Each episode has an action budget: robosuite's `horizon` (1500 control steps = 75 s in most
tasks; 5000 in two_arm_lift). Past it, every step raises "executing action in terminated
episode". The task wrapper's `max_steps` truncation counts the same steps.

Waiting must not eat into that budget. Otherwise one 30 s wall-clock LLM turn would use
600 of the 1500 steps. So `advance_time` extends both limits by the steps it waits, and
`CodeExecutionEnvBase.reset` restores them (`restore_step_budget`). Checked offline: an 80 s
charged wait followed by the full tracking solver still succeeds.

## Prompt

The moving-object sentence says "perception calls take no simulated time". Under a latency
preset that clause is replaced (`variant_prompts.py`, generated for every task with a moving
entry) by:
- the per-call cost of perception (0.5 s, or "as long as they take in real time");
- the fact that the model's own reply time passes before its code runs ("about 5 s", or
  "often tens of seconds").

`resolve_prompt` now returns None when no fix changed the text (latency on a static scene),
so the yaml's own prompt is kept.

## Related fixes

- `capx/envs/scripts/patch_variant_config.py` now carries the multi-turn yamls'
  "After this code executes, ..." line over into a corrected prompt.
  - Before this fix, every multi-turn run of a preset with a prompt fix silently lost the
    line. That includes all moving_target_* multi-turn runs of 2026-12-07.
- `heuristics/common.py` `observe_motion` now reads the clock before perceiving, not after.
  - Without latency nothing changes. With latency, the old order stamped each sample one
    perception charge too late.

## First checks (offline harness, cube_lifting tracking solver)

The tracking solver is `heuristics/cube_lifting/solver_s3_moving.py`, seeds 0-5.

| Preset | Success |
|---|---|
| `moving_target_slow` | 6/6 |
| `moving_target_slow+latency_fixed` | 5/6 |
| `moving_target_fast+latency_wallclock`, with a simulated 20 s LLM reply | 6/6 |

- The solver re-perceives after the LLM charge, so the stale initial image does not hurt it.
  The LLM, which plans from that image, is the one the presets test.
- The lifting solver's perception is cheap: about 0.01 s per call on wall clock.
