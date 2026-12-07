# cube_putdown: the reverse of cube_lifting

Status: implemented 2026-12-07 (environment with an in-hand reset, prompts, yaml configs,
hard-coded S3 solvers for baseline and the level-up preset, tests). Part of the reverse-task
set planned in `docs/cube-unstack.md`.

## Task

| | |
|---|---|
| Initial state | cube_lifting's goal state: the red cube (4.0-4.4 cm, Lift's own cube) grasped in the closed gripper, cube centre 10-20 cm above the table, hand pointing straight down with a random yaw (+-45 deg), hand xy = the cube's sampled table spot +-4 cm. |
| Goal (prompt) | Gently put the red cube down on the table: lower it until it rests on the table, only then open the gripper, then move the gripper at least 10 cm away. Nothing dropped from a height. The prompt states the table top height (z = -0.122 m in the robot base frame). |
| Success | All of: the cube touches the table with its centre within 5 mm of its resting height; flat (a face down within 10 deg; the cylinder swap must stand on an end); at rest (< 3 cm/s); not grasped and not touching any gripper geom; grip site >= 6 cm from the cube centre; and never dropped over the episode: never unsupported (touching nothing) more than 1.5 cm above its resting height, never hitting the table faster than 0.55 m/s. |
| Reward | 1.0 on success; 0.0 once the cube has been dropped; otherwise 0.25 x fraction of the way down + 0.25 if resting flat on the table + 0.25 if also released (0.5 = put down but still held, 0.75 = released but the hand not moved away). |
| Horizon | 1500 sim steps, as cube_lifting. The in-hand settle steps happen during reset and do not count. |

### In-hand reset

`capx/envs/simulators/in_hand_reset.py` (reusable, robot-agnostic; the two-arm reverse tasks
can call it once per arm):

1. `solve_site_ik`: damped least squares on MuJoCo's site Jacobian (scratch `MjData`, joint
   limits respected) to put the gripper's grip site at the sampled pose. No IK service.
2. `grasp_object_in_hand`: teleport the arm there with the fingers fully open, put the
   object's free joint at the grip site (squared up with the fingers), close the gripper for
   15 control steps with gravity switched off (so the object cannot fall while the fingers
   travel), restore gravity and settle 25 steps, then accept only if `_check_grasp` holds, the
   object is within 1.5 cm of the site and at rest. Otherwise the env resamples (up to 20
   attempts; in practice the first one succeeds).

`PutdownVariants.start_in_hand()` samples the pose, calls it, pushes the start out of a
distractor's way (>= 7 cm), resets the robosuite timestep, refreshes the observables (camera
included) and starts the drop tracker. The wrapper
(`FrankaRobosuiteCubePutdownVariantsLowLevel.reset`) calls it after cube_lifting's normal reset
and leaves the controller holding those joints with the gripper closed.

### Thresholds (measured 2026-12-07, privileged put-downs, tracked every 2 ms physics substep)

| Put-down | Max unsupported height | Impact speed |
|---|---|---|
| Released on the table / 2 mm above it | <= 0.4 cm | 0.27-0.29 m/s (last mm of free fall) |
| Held cube pushed 5 mm into the table in one move | 0 | 0.02 m/s |
| Opened 1 cm up | 1.2 cm | 0.48 m/s |
| Opened 1.5 cm up | 1.7 cm | 0.58 m/s |
| Opened 2 cm / 3 cm / 5 cm up | 2.2 / 3.2 / 5.2 cm | 0.66 / 0.80 / 1.01 m/s |
| Opened in the air at the start (9-17 cm) | 9-17 cm | 1.3-1.8 m/s |

Limits: unsupported height 1.5 cm, impact speed 0.55 m/s (free fall from 1.5 cm), so the two
agree for a plain drop and the speed limit also catches a cube thrown downwards. Every drop
in the table except the 1 cm one fails; the cheat "open the gripper in the air" lands the
cube flat and released far from the hand, and only the drop tracker rejects it.

## Presets

Every cube_lifting preset carries over (colour, lighting, object/robot position, distractor,
target_object_swap, language_paraphrase, compound_hard, camera orbits, action_noise_* /
action_bias_*), except lifting's own `lift_higher`. Position presets act through the Lift
sampler: the hand starts above the sampled cube spot. New difficulty preset:

- `putdown_target_zone`: an 8 cm green square (visual only, no collision) on the table, at
  least 12 cm from the start; success also needs the cube centre inside it. Registered in
  `DIFFICULTY_PRESETS` as cube_putdown's level-up preset.

Prompt fixes (`variant_prompts.py`): cube_lifting's colour fix (drop "red") and shape fix
(cube -> object) for the tints, compound_hard and the cylinder swap; `putdown_target_zone`
rewrites the goal sentence for the square. They compose in any preset order.

## Files

| Piece | Path |
|---|---|
| In-hand reset helper | `capx/envs/simulators/in_hand_reset.py` |
| Simulator + success check | `capx/envs/simulators/robosuite_cube_putdown_variants.py` (`PutdownVariants`, subclass of `LiftVariants`) |
| Code env + prompt | `capx/envs/tasks/franka/franka_cube_putdown.py` |
| Configs | `env_configs/cube_putdown/franka_robosuite_cube_putdown_variants.yaml`, `..._variants_multiturn.yaml` |
| Hard-coded S3 solvers | `heuristics/cube_putdown/solver_s3.py` (baseline), `solver_s3_hard.py` (target square) |
| Tests | `tests/test_cube_putdown_env.py` |

`robosuite_cube_lift_variants.py` got one backward-compatible change: the wrapper builds its
robosuite env from a `VARIANTS_ENV_CLS` class attribute (default `LiftVariants`) so the
put-down wrapper can swap it.

Run it like any other task; it is in the sweep scripts' task map but not in the default `all`
list:

```
bash scripts/run_heuristic_sweep_parallel.sh 3 30 8120 cube_putdown heur_cube_putdown singles   # the n=30 baseline used a one-line TSV: cube_putdown baseline 30
printf 'cube_putdown\tputdown_target_zone\t30\n' > zone.tsv  # the hard solver needs the square, so not hard_vs_base
bash scripts/run_heuristic_sweep_parallel.sh 3 zone.tsv 8120 cube_putdown heur_cube_putdown_hard singles hard
bash scripts/run_claude_code_sweep_parallel.sh sonnet 3 10 8112 cube_putdown claude_putdown singles
```

## Baseline

2026-12-07, full sweep pipeline (outputs archived under `outputs/current/cube_putdown/`):

| Run | Success |
|---|---|
| Hard-coded `solver_s3.py`, baseline, n=30 | 30/30 |
| Hard-coded `solver_s3_hard.py`, `putdown_target_zone`, n=30 | 30/30 |

Offline with the ground-truth harness: base solver 60/60 baseline seeds and 10/10 on each of
color_shift_mild / strong, target_object_swap, distractor_object, robot / object position
shift, lighting bright / dim, camera_shift_mild / strong, compound_hard and
action_noise_10mm; hard solver 40/40 on `putdown_target_zone`. The prompt's ORACLE_CODE
(FrankaControlApi: get_object_pose, goto_pose with z_approach, open, retract) passed 8/8.
No LLM sweep was run for this task yet.

Solver lessons:

- Nothing on the table to perceive and no hand pose in the S3 API: the held cube is found as
  red-dominant pixels above the table plane (SAM3 "cube" as fallback for tints), and its
  lowest visible points give its bottom height. The first descent assumes the hand is at the
  cube centre; a second look 2 cm above the table measures the remaining gap and the final
  move presses 3 mm into the table, so grasp-offset and IK errors cancel. The fingers open
  with the cube already on the table (unsupported height 0 in every run).
- The camera sees the held cube's front face: its point median sits ~2 cm nearer the camera
  than the cube centre. Harmless for a straight-down put-down; the target-square solver
  shifts it back by half a side and re-measures over the square before descending.
- Moving with a top-down orientation whose yaw differs from the start yaw just turns the
  wrist with the cube in it; no yaw estimate is needed.

## Open decisions

- A release up to 1.5 cm above the table still counts as gentle (the 1 cm drop in the table
  passes). Lower the limits if "gentle" should mean "released on contact".
- The prompt gives the table height. Without it a single-turn LLM policy has no way to know
  how far down the table is (only the cube is named); the solver measures it from depth.
- Sliding or pushing the cube along the table after release is not penalised as long as it
  ends flat, at rest and on the table (no xy constraint in the base task; the target-square
  preset adds one).
- Clearance is grip site to cube centre >= 6 cm (prompt says 10 cm); a hand that moves
  sideways instead of up also passes.
- The in-hand reset exists only through the low-level wrapper's `reset()`; constructing
  `PutdownVariants` directly and calling its own `reset()` gives the cube on the table, with
  the tracker off (reward 0).
- Noticed, not fixed: `env_configs/cube_lifting/..._variants.yaml` hard-codes the
  colour-shift prompt (its default variation is color_shift_mild), which the sweep keeps for
  presets without a prompt fix, so cube_lifting baseline cells run with the "pick up the
  cube" (no colour) wording. Same pattern as the cube_stack/restack note in the unstack doc.
