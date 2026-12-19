# cube_lifting with a moving cube (`moving_target_slow` / `moving_target_fast`)

Status: implemented 2026-12-07 (carrier mechanism, two presets on cube_lifting, prompt,
yaml, hard-coded S3 tracking solver, tests, sweeps). First of the dynamic tasks; the
mechanism is task-agnostic (`capx/envs/simulators/variant_dynamic.py`, `MovingTargetMixin`)
and the overview of all tasks is `docs/dynamic-tasks.md`. The motion model and observation
loop of the solver now live in `heuristics/common.py` (`MotionModel`, `observe_motion`).

## Task

| | |
|---|---|
| Scene | cube_lifting (LiftVariants, `robosuite_cube_lift_variants.py`), with the cube sliding across the table while the robot acts. |
| Motion | Straight line through the cube's sampled start spot, random direction and start phase per episode (seeded), constant speed, back and forth over a 20 cm span (triangle wave, amplitude 0.10 m). `moving_target_slow` 0.03 m/s, `moving_target_fast` 0.06 m/s. The cube never stops; it starts exactly where the placement sampler put it. |
| Goal (prompt) | cube_lifting's Goal line plus: the cube is moving, in a straight line, back and forth over about 20 cm at roughly 3 (or 6) cm per second; robot motions take simulated time while perception calls take none; observe it at two different times, perceive again before grasping, and aim where it will be, not where it was. `variant_prompts.resolve_prompt("cube_lifting", "moving_target_slow")`. |
| Success | Unchanged: cube centre more than 4 cm above the table at the end of the code (`lift_higher` still composes: 12 cm). |
| Horizon | 1500 control steps (75 s) as cube_lifting. |

## Mechanism: a hidden carrier, after LIBERO-Dynamic

LIBERO-Dynamic (arXiv 2610.24579) moves targets with an invisible slab under them driven
through contact friction, so the object stays force-driven. Same here:

- A body with x/y slide joints and one box geom (60 x 60 cm, 2 mm thick, top 2 mm above the
  table) is appended to the world in `_load_model`. Every physics substep (`_pre_action`)
  its joint positions AND velocities are written from the trajectory and the sim clock, so
  the friction cone sees a moving surface and drags the cube. A mocap body would not work:
  mocap bodies have zero velocity in the solver, so friction pins the object to the world.
- Contact bits: slab contype = conaffinity = 2; the cube's collision geoms get conaffinity
  1|2 = 3. The slab touches only the cube; the table, gripper and distractors never see it.
- The slab is a group-0 collision geom, which robosuite never renders, so it is invisible in
  RGB and depth (checked: making it opaque changes no depth pixel).
- Measured drag (prototype, 20 s, several reversals): cube-vs-slab slip under 1 mm at
  0.03 m/s, under 4 mm at 0.09 m/s, no yaw drift. The cube can be grasped, lifted off,
  knocked over or pushed; the slab keeps moving underneath.
- Time: the slab is driven from `sim.data.time`, so the cube moves only while the simulation
  steps. In CaP-X that is only inside the motion primitives (`move_to_joints_blocking`,
  `open_gripper`, ...): perception calls and LLM turns are free. No latency model (charging
  perception calls sim steps as LIBERO-Dynamic charges inference) is applied; it would be a
  separate preset.

Composable with every other cube_lifting preset (`"moving_target_slow+lighting_dim"`).
cube_putdown (which reuses the cube_lifting preset table) drops these presets.

### A fix that came with it: stale camera images

`RobosuiteBaseEnv._do_robosuite_step` renders the camera observables only when a video frame
is due; without `record_video` robosuite kept serving the images rendered at reset, so a
`get_observation` after a motion returned the pre-motion image. Static tasks barely noticed
(the sweeps record video, which re-renders every 2 steps); a moving cube would have been
perceived frozen. `refresh_images_if_stale()` re-renders on demand, and the cube_lifting
variants wrapper calls it in `get_observation`. Other wrappers are unchanged.

## Why it is hard for the existing pipeline

The static solver and the forward-task LLM code perceive once and then run blocking motions
(`goto_pose` up to 5 s of sim time, `close_gripper` 1.5 s). At 3 cm/s the cube has moved
further than its own width before the hand arrives. Static solver on `moving_target_slow`:
1/8 offline (the one success is a cube that happened to come back).

The capture window is the finger gap: fingers 8 cm apart, cube 4 cm, so the cube must be
within +-2 cm of the gap centre when the fingers come down, i.e. a timing error under
+-0.67 s at 3 cm/s and +-0.33 s at 6 cm/s. With the fingers closing ALONG the direction of
motion, a cube that arrives inside the gap slides against the leading finger and stays
trapped until the gripper closes; a cube short of the gap gets the trailing finger on its
top edge, tilts, and the lift fails.

## Hard-coded S3 solver (`heuristics/cube_lifting/solver_s3_moving.py`, model `heuristic/cube_lifting_moving`)

1. Observe from the home pose: perceive (the static solver's depth-based `perceive_target`)
   every 1.5 s (`open_gripper()` on an open gripper is the only wait the S3 API has) until a
   reversal has been seen with one sample after it; at least 5 samples.
2. Fit a triangle wave to all samples at once: direction from the principal axis, speed and
   turning time from a grid search, amplitude fixed to the prompted 10 cm (a free amplitude
   is not identifiable from 5 samples and a 1 cm error becomes 4-5 cm one leg later; it is
   only widened when the observed span is larger).
3. Intercept: hover 6 cm above the predicted grasp point, re-aim once from the hover, descend
   to the position predicted for touchdown (0.5 s) minus a 0.75 cm lead so the cube sits just
   past the centre on the side of the finger it moves towards, close, lift 18 cm. Hand yawed
   so the fingers close along the motion. The sim clock (`env.get_current_time_s()`, added to
   `RobosuiteBaseEnv`) is read before every move.

Offline (harness, 10 seeds each): slow 10/10, fast 10/10, static baseline 3/3. Sweep
results below.

## Results (2026-12-07)

| cube_lifting | static baseline | moving_target_slow (0.03 m/s) | moving_target_fast (0.06 m/s) |
|---|---|---|---|
| static S3 solver (perceive once, open loop) | 30/30 | 1/10 | 3/10 |
| tracking S3 solver `solver_s3_moving.py` (n=30) | 3/3 offline | 30/30 | 30/30 |
| claude-code sonnet, single turn (n=10) | 16/20 | 2/10 | 2/10 (1 crash) |
| claude-code sonnet, multi-turn (n=10, last saved turn) | - | 7/10 (1 crash) | 8/10 |

Static baseline numbers are the existing sweeps in `outputs/current`. Dynamic runs:
`outputs/current/cube_lifting_moving/{heur_moving,heur_static_moving,claude_moving,claude_movingmt}_20261207_*`.

Single-turn sonnet reads the prompt correctly (two or more perceptions to get the direction,
a lead at the prompted speed) but guesses the primitives' durations (2-3 s; a goto_pose is
about 1 s, close_gripper 1.5 s), never handles a reversal, and often perceives with the hand
over the cube, where SAM3 cuts the arm into the mask. The failed trials end with reward
0.55-0.59 (the hand reached the cube, nothing was lifted). Multi-turn recovers most of it
because a miss is not final: the cube is still on the table, the model re-perceives and
tries again, about 3 turns on average inside the 75 s horizon.

## Known limits / open decisions

- Perception from above is unreliable: both the depth-based solver and SAM3 see the arm when
  it hovers over the cube, so the solver only perceives from the home pose and relies on the
  model for the last ~5 s. A wrist camera would change this.
- The trial-to-trial pipeline is not bit-reproducible (the PyRoKi IK service warm-starts from
  the previous answer, so the same seed can differ between runs by a few control steps);
  at 6 cm/s a 0.3 s difference is the whole capture window.
- `distractor_object` + moving: the distractor sits still on the table 5-8 cm from the cube's
  start, in the way of some directions. Not handled.
- The 0.09 m/s LIBERO-Dynamic tier, the curved / zigzag trajectory families and a latency
  charge for perception calls are not implemented; the module is written so each is a
  config key.
- Multi-turn yamls: `patch_variant_config` replaces `cfg.prompt` with `resolve_prompt`'s
  text, which lacks the multi-turn instruction lines (pre-existing for every prompt-fixing
  preset).
