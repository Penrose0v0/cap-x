# Dynamic tasks: moving-target presets

Status: all seven tasks done 2026-12-07, each with its own doc (`docs/<task>-moving.md`;
cube_unstack is covered by `docs/cube-restack-moving.md`). Nothing committed yet (branch geniac).

Every benchmark task whose start state has an object resting on the table gets two presets,
`moving_target_slow` (0.03 m/s) and `moving_target_fast` (0.06 m/s), under which that object
slides across the table in a straight line, back and forth over a 20 cm span, for the whole
episode. The mechanism is LIBERO-Dynamic's (arXiv 2610.24579) hidden carrier: a slab with x/y
slide joints under the object, position and velocity written every physics substep, contact
only with the object (contact bit 2), never rendered. Everything is in
`capx/envs/simulators/variant_dynamic.py`; wiring a task is a mixin, one attribute and one
call (see that module's docstring). The presets compose with every other preset of the task
and are selected like any other (`low_level.variation`, the sweep TSV plans,
`summarize_sweeps.py --presets dynamic`).

## What moves in each task

| Task | Moving object | Stays put | Notes |
|---|---|---|---|
| cube_lifting | the cube | - | reference implementation |
| cube_stack | the red cube (the one picked) | green base cube, distractors | sweep avoids the base cube |
| cube_restack | the bottom cube of the start stack; the top cube rides along | - | both grasps are on a moving stack |
| cube_unstack | the bottom cube; the tower rides along | - | "leave the red cube where it is" is measured relative to the carrier; the green cube must be put down clear of the whole swept path |
| nut_assembly | the active nut | the pegs | sweep avoids both pegs |
| two_arm_handover | the hammer | - | handover's table is offset in y; the sweep stays on it |
| two_arm_lift | the pot | - | both handles must be intercepted at once |

Not given the presets, and why:

- cube_putdown, two_arm_handback, two_arm_putdown: the object starts in the hand; the
  put-down checks want it on the table, not on a carrier. The preset tables they inherit are
  filtered with `is_moving_target_preset`.
- nut_disassembly: the nut starts seated on a peg, so moving_target_* (a carrier under the
  nut) is not given. moving_all_* is given: there the pegs move and push the seated nut
  (see the moving_all table below).
- spill_wipe, spill_spread: the sponge is attached to the gripper and the only table object is
  the stain / marked region. A sliding stain is not a dynamic-manipulation task; a moving tray
  could be added later.

## Conventions shared by all tasks

- **Prompt**: the task's Goal line plus `variant_dynamic.moving_target_sentence(subject, cm_per_s)`
  (what moves, straight line, ~20 cm span, the speed, that robot motions take simulated time
  and perception calls do not, observe twice, re-perceive before grasping, aim ahead). Entries
  live in `variant_prompts.py` and are applied by the sweep yaml patcher like the colour fixes.
- **Time**: the slab is driven from the sim clock; the object only moves while the simulation
  steps, i.e. inside motion primitives. Perception calls and LLM turns are free. No latency
  charge (LIBERO-Dynamic's inference-latency model) is applied; that would be a separate
  preset. `RobosuiteBaseEnv.get_current_time_s()` exposes the clock to solvers.
- **Images**: `RobosuiteBaseEnv.refresh_images_if_stale()`; the variants wrappers call it in
  `get_observation` so a moving object is never perceived from a stale render (without video
  recording robosuite used to serve the reset-time image forever).
- **Hard-coded baseline**: `heuristics/<task>/solver_s3_moving.py` (model
  `heuristic/<task>_moving`, sweep solver suffix `moving`), built from the task's static solver
  plus `heuristics/common.py`'s `MotionModel` (triangle-wave fit, amplitude fixed to the
  prompted span) and `observe_motion` (sample from a pose that does not block the camera until
  a reversal has been seen). The grasp is an intercept at the predicted touchdown time.
- **Sweeps**: TSV plans with the preset names; outputs under
  `outputs/current/<task>_moving/{heur_moving,heur_static_moving,claude_moving,claude_movingmt}_<task>_20261207_<preset>/`.

## moving_all_slow / moving_all_fast (everything on the table moves)

Same speeds; besides the target, every object the env lists in `_moving_secondary_objects()`
(default: the distractors) or `_moving_secondary_bodies()` (pegs) moves on its own carrier,
own contact bit, own random direction and phase. Paths are drawn target first, each clear of
the earlier ones by both footprints + 2 cm; where the start spots make that impossible the
least bad direction is kept (`clearance_m < 0`). Prompts: the moving_target text plus "Any
other object on the table may be moving too, each along its own path."; cube_stack's says the
green cube moves too and that the red cube goes down where the green cube will be.

| Task | Also moves under moving_all | Notes |
|---|---|---|
| cube_stack | green cube, blue cube (stack_3_cubes), distractor | tracking solver `solver_s3_movingall.py`: offline 25/25 slow, 24/25 fast (docs/cube-stack-moving.md) |
| cube_lifting | distractor | distractor spawns 10-13 cm out under moving_all (5-8 cm under the others) so the two paths can keep 7 cm |
| cube_restack | side cube (stack_3_cubes), distractor | |
| cube_unstack | distractor | the tower's cubes ride on the bottom cube as before |
| two_arm_handover | distractor | 0.45 m slabs (the distractor spawns beyond the default 0.30 m slab); narrow table: distractor `clearance_m` -0.03..0, never touched the hammer in tests |
| two_arm_lift | distractor | 0.45 m slabs (corner spawn spot); `clearance_m` -0.03..0 (the spot is inside the table margin), no contact |
| nut_assembly | both pegs (`_moving_secondary_bodies`: slide joints on the peg bodies, peg/table contact excluded, paths within 0.83 m of the robot base), the other nut (both_nuts), distractor | success reads the live peg position; tracking solver `solver_s3_movingall.py`: offline 8/10 slow, 11/11 fast (docs/nut-assembly-moving.md) |
| nut_disassembly | both pegs; the square peg pushes the seated nut (no carrier under it), distractor on its own carrier | inherits only moving_all_* (not moving_target_*); the nut must end 12 cm from every point of either peg's path (prompt: 15 cm); tracking solver `solver_s3_movingall.py` grasps just before a peg reversal: offline 8/10 slow, 5/10 fast (docs/nut-disassembly.md) |

Without a secondary (no distractor, no extra cube) moving_all_* draws exactly the
moving_target_* trajectory (`tests/test_moving_all.py`).

## Results

All sweeps 2026-12-07. Tracking solver n=30 per preset, everything else n=10 per preset.
Cells are slow / fast (0.03 / 0.06 m/s). "Static solver" is the task's open-loop
`solver_s3.py` run unchanged on the moving preset. Multi-turn takes each trial's last saved
turn; tasks without a `*_variants_multiturn.yaml` have no multi-turn column.

| Task | Static solver | Tracking solver | sonnet single turn | sonnet multi-turn |
|---|---|---|---|---|
| cube_lifting | 1/10 · 3/10 | 30/30 · 30/30 | 2/10 · 2/10 | 7/10 · 8/10 |
| cube_stack | 0/10 · 1/10 | 30/30 · 30/30 | 2/10 · 0/10 | 3/10 · 1/10 |
| cube_restack | 0/10 · 0/10 | 28/30 · 25/30 | 2/10 · 0/10 | no yaml |
| cube_unstack | 0/10 · 2/10 | 28/30 · 26/30 | 2/10 · 1/10 | 4/10 · 5/10 |
| nut_assembly | 1/10 · 0/10 | 30/30 · 29/30 | 0/10 · 0/10 | no yaml |
| two_arm_handover | 2/10 · 0/10 | 25/30 · 20/30 | 0/10 · 0/10 | no yaml |
| two_arm_lift | 2/10 · 4/10 | 29/30 · 24/30 (two-handed 13/30 · 14/30) | 1/10 · 0/10 | no yaml |

Static baselines for reference (object not moving): cube_lifting static solver 30/30, sonnet
16/20; cube_stack 25/30, sonnet 12/20; two_arm_handover `solver_s3.py` 18/30 (the 97 % figure
is `solver_s3_hard.py` on `harder_handover`), sonnet 0/20; two_arm_lift sonnet 2/20.

Caveats:

- two_arm_lift: `TwoArmLift._check_success` only checks the pot height, no tilt term, so a
  one-handed hang on one handle (pot tilted ~70 deg) counts. Of the tracking solver's 29/30 and
  24/30, only 13/30 and 14/30 lifted the pot level with both hands (reward 1.0). The static
  93-100 % numbers very likely include the same cases; adding a tilt term is a group decision.
- two_arm_handover: the 6 tracking-solver crashes are all "no plausible hammer detection"
  after 3 retries (OWL-ViT sometimes picks arm 0 as the hammer); the detector, not the
  tracking, limits the fast tier. Offline harness: 10/10 and 8/10.
- cube_restack, nut_assembly, two_arm_lift, two_arm_handover have no multi-turn yaml, so no
  multi-turn result.
- Multi-turn yamls in general: `patch_variant_config` overwrites `cfg.prompt` with
  `resolve_prompt`'s text, so the multi-turn instruction lines are dropped for every preset
  that carries a prompt fix (pre-existing, not introduced here).

Shared-code issues found while wiring the tasks (none fixed in shared files):

- `variant_dynamic.py`: `MovingTargetCarrier.install` places the slab at world xy (0, 0) and
  `MovingTargetMixin._reset_internal` uses `table_full_size`; two_arm_handover's table is
  offset to y = -0.45 m and its arena uses `table_true_size`. Worked around with overrides in
  the handover env; a table-centre / table-size hook on the mixin would be cleaner.
- `control_reduced.py` shares the IK warm start `self.cfg` between both arms (arm 1 seeded
  from arm 0's joints; the two-arm solvers reseed per arm before each call).
- Base `move_to_joints_blocking` does not update `gripper_link_wxyz_xyz`.
- The nut wrapper double-counted `_sim_step_count` (fixed in that wrapper's override).
- Harness `reset(seed=k)` now reseeds robosuite's rng (`reseed_robosuite` in
  robosuite_base.py), so a seed gives the same scene regardless of run order. Results from
  before 2026-12-14 used the old behaviour, where seed k was the k-th draw of one stream.
- `distractor_object` + moving can be unsatisfiable on the handover table; the carrier keeps
  the least-bad direction and reports `clearance_m < 0`.

## Open decisions for the group

- Latency (perception and LLM time cost simulated time): done 2026-12-14 as the
  `latency_fixed` / `latency_wallclock` presets, see docs/dynamic-latency.md.
- The 0.09 m/s tier, curved / zigzag trajectory families, two moving objects per task.
- A wrist camera: every solver perceives only from poses where the arm is out of the view.
- The pipeline is not bit-reproducible (PyRoKi IK warm start), so compare solvers on n >= 10.
