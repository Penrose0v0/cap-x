# nut_assembly with a moving nut (`moving_target_slow` / `moving_target_fast`)

Status: implemented 2026-12-07 (presets on nut_assembly, prompt, hard-coded S3 tracking
solver, tests, sweeps). Second task on the carrier mechanism introduced for cube_lifting
(`docs/cube-lifting-moving.md`, `capx/envs/simulators/variant_dynamic.py`); the mechanism is
unchanged, this page covers what is specific to the nut.

## Task

| | |
|---|---|
| Scene | nut_assembly (NutAssemblyVariants, `robosuite_nut_assembly_variants.py`), with the active nut sliding across the table while the robot acts. The active nut is the square nut, or the round one under `target_object_swap`; under `both_nuts` only the square nut moves. The pegs are arena fixtures and stay put. |
| Motion | Straight line through the nut's sampled start spot, random direction and start phase per episode (seeded), constant speed, back and forth over a 20 cm span (triangle wave, amplitude 0.10 m). `moving_target_slow` 0.03 m/s, `moving_target_fast` 0.06 m/s. The nut never rotates on the carrier (yaw drift < 0.001 deg over 8 s, slip < 2 mm). |
| Obstacles for the sweep | Both pegs (radius 0.05 m around the peg axis, so the nut's 8 cm handle stays clear) and the other nut when it is on the table (`distractor_object`, `both_nuts`; radius 0.14 m). The pegs are 35 cm from the nut's drop zone and never reachable by a 20 cm sweep; the other nut is, and the sweep direction avoids it. |
| Goal (prompt) | nut_assembly's Goal line plus the moving-target sentence: the nut is moving, in a straight line, back and forth over about 20 cm at roughly 3 (or 6) cm per second, the pegs do not move; robot motions take simulated time while perception calls take none; observe twice, perceive again before grasping, aim where it will be. `variant_prompts.resolve_prompt("nut_assembly", "moving_target_slow")`. |
| Success | Unchanged: the nut's centre within 3 cm of its peg's axis and below table + 5 cm, gripper away. A nut seated on the peg still counts with the carrier running under it (tested). |
| Horizon | 1000 control steps (50 s) as nut_assembly; the wrapper's 100 settle steps count, and the carrier already moves during them. |

Wiring: `NutAssemblyVariants(MovingTargetMixin, VariantMixin, NutAssemblySquare)`,
`_moving_target_object()` returns the active nut, `_install_moving_target()` runs at the end of
`_load_model`, `_moving_target_obstacles()` lists the pegs and the other nut. The carrier slab is
widened to 0.45 m half-size for this task (the default 0.30 m leaves the pegs at x = 0.23 off
the slab for negative displacements, and a nut seated on a peg would then rest half on the
slab's 2 mm edge). nut_disassembly builds its preset table from nut_assembly's and filters the
moving presets out with `is_moving_target_preset`: its nut starts seated on a fixed peg.

Two wrapper fixes came with it: `FrankaRobosuiteNutAssemblyVariantsLowLevel.get_current_time_s`
divides the step count by two (this wrapper advances `_sim_step_count` twice per control step,
kept from the original for its video cadence, so the base clock ran at twice the sim rate), and
`move_to_joints_blocking` now updates the gripper-link pose it reports in `robot_cartesian_pos`
(it reported the pose from before the move until the next gripper step). `get_observation`
calls `refresh_images_if_stale()` first.

## Why it is harder than the moving cube

The grasp is on the nut's handle (a 5.05 x 3.2 cm bar sticking 2.9-7.9 cm out of the ring),
with the fingers closing across it. The lifting solver's trick (fingers closing along the
motion, cube trapped against the leading finger) is not available, and the geometry is tight:

- Along the handle the pad centre must land between 5.4 cm from the hole (ring bar's outer
  face 4.4 cm plus half a 1.6 cm pad; a pad on the ring bar stalls the descent) and 7.1 cm
  (last position with the whole pad on the handle): a 1.7 cm window, 0.28 s at 6 cm/s.
- Across the handle the open pads (+-4.0 cm) must straddle a 3.2 cm bar.
- Nothing of the nut may pass under the pads while they are below the nut's top, which is
  the last ~0.35 s of the descent (the joint controller converges exponentially, so most of
  a descent is spent low). A pad landing on the ring bar or on the handle's edge shoves the
  nut off its track; this, not the closing window, was the dominant failure in development.
- The square peg leaves 6.7 mm of clearance per side: where the handle ends up in the fingers
  along its length (timing error x speed) shifts the whole nut by that much at the peg.

Static solver on the moving presets: perceives once and grasps where the nut was; the nut is
gone by the time the hand arrives. Results below.

## Hard-coded S3 solver (`heuristics/nut_assembly/solver_s3_moving.py`, model `heuristic/nut_assembly_moving`)

Reuses the static solver's depth-based nut/peg perception (`detect_nut` with a wider source
ROI, `detect_square_peg`), the level-up solver's IK branch selection and insertion sequence,
and adds:

1. Observe from the home pose every 1.5 s (`open_gripper()` on an open gripper is the only
   wait in the S3 API) until a reversal has been seen (`heuristics/common.py`
   `observe_motion` / `MotionModel`, amplitude fixed to the prompted 20 cm); samples more than
   1.5 cm off the fitted wave are dropped. The handle axis is the mean over the samples. 5-7
   samples, 6-9 s.
2. Intercept, planned so the nut never passes under the descending pads: the handle is
   centred between the pads 0.15 s BEFORE touchdown (a handle crossing the pads at 6 cm/s then
   stays within +-1.1 cm of the centre line over the whole low part of the descent); along the
   handle the pads aim at 6.6 cm from the hole for the moment the first pad touches the
   handle (0.17-0.40 s after `close_gripper` starts, from the measured finger-closing profile
   and the lateral speed; from then on the pad's friction pins the nut to the gripper). The
   plan is checked over the last 0.35 s of the descent plus the closing time: pads beyond the
   ring bar, hole within 2.2 cm of the centre line. That rules out the legs on which the nut
   arrives ring-first, so the solver waits at the hover (1.5 s steps, up to 7.5 s) for a leg
   on which the handle leads. Hover 4 cm above the grasp (pads 1 cm above the nut), grasp
   4 mm above the handle's mid-height.
3. Timing: the duration of the 4 cm descent depends on how far the grasp's IK solution is
   from the current joints (the IK service's answers for poses 4 cm apart can differ by
   0.5 rad in the wrist's redundant pair; 0.27 rad -> 0.70 s, 0.72 rad -> 1.05 s). The solver
   re-solves a few times, keeps the nearest solution and predicts the settling time as
   0.5 s + 0.75 s/rad. Planned-vs-actual touchdown is then within a few hundredths of a
   second (it was +-0.25 s before, i.e. +-1.5 cm at 6 cm/s).
4. In-hand correction after the lift: the ring's far edge in the birdview depth image
   (4.375 cm beyond the hole centre, 8.75 cm wide) gives the hole's position along the
   gripper's x axis to about 1 mm (ground-truth checked); lateral position and yaw are taken
   from the ring only when the whole ring is seen (with the handle pointing away from the
   robot the arm hides one side of it; the parallel gripper centres the handle to < 2 mm
   anyway, so the centred prior is used then). The insertion is planned from the measured
   nut-in-hand transform. When the ring is not seen at all (arm over it) the planned offset
   is used; with the timing above it is within ~6 mm.
5. Retry once if the gripper closed on nothing or could not close (pads on the ring): open,
   home, three more samples to re-anchor the model (a shoved nut keeps the carrier's
   direction, speed and phase but is offset), intercept again.

Offline (harness, 20 episodes per speed, after the fixes above): 20/20 slow, 20/20 fast
(before the descent-window planning: 16/20 and 16/20; before the IK-distance timing: 15-16/20).

## Results (2026-12-07)

| nut_assembly | static baseline | moving_target_slow (0.03 m/s) | moving_target_fast (0.06 m/s) |
|---|---|---|---|
| static S3 solver `solver_s3.py` (perceive once, open loop) | 90% (27/30) | 1/10 | 0/10 |
| tracking S3 solver `solver_s3_moving.py` (n=30) | 2/3 offline (static pipeline) | 30/30 | 29/30 |
| claude-code sonnet, single turn (n=10) | 0% (0/20) | 0/10 (10 crashes) | 0/10 (5 crashes) |
| claude-code sonnet, multi-turn | - | not run: nut_assembly has no `*_variants_multiturn.yaml` | - |

Static baseline numbers are the existing sweeps in `outputs/current` (`summarize_sweeps.py`,
heuristic singles and claude singles). Dynamic runs:
`outputs/current/nut_assembly_moving/{heur_moving,heur_static_moving,claude_moving}_nut_assembly_20261207_*`.

Single-turn sonnet never gets as far as a grasp: 15 of the 20 trials crash inside
`get_object_pose` / `sample_grasp_pose` with a Qhull "initial simplex is flat" error (the
open-vocabulary mask of the moving nut degenerates into a sliver), the rest end with the nut
untouched (reward < 0.04). The static task's single-turn sonnet baseline is 0% as well, so the
moving presets do not change that row.

The one tracking-solver failure (fast, trial 27): the first grasp missed with the nut at the
near edge of the workspace (base x = 0.28 m), the retry grasped it at t = 35 s and the in-hand
estimate took a 8 mm lateral offset from a ring that was only just fully visible; the
insertion missed and the nut was dropped next to the peg.

## moving_all_slow / moving_all_fast: the pegs move too (2026-12-14)

Under `moving_all_*` the nut moves as under `moving_target_*` and both pegs slide too, each on
its own straight ~20 cm path, with its own direction and phase, at the same speed. Under
`both_nuts` the other nut moves on its own carrier too, and so does the distractor under
`distractor_object`.

Env (`robosuite_nut_assembly_variants.py`):

- `_install_moving_target` now goes through the mixin's install. It keeps the 0.45 m slab
  (`carrier_half_size_m`) and declares the pegs as secondary bodies
  (`_moving_secondary_bodies` returns `peg1`, `peg2`). `MovingTargetCarrier.install_on_body`
  gives each fixed peg body two slide joints, driven through qpos/qvel every substep like
  the slabs.
- Peg/table contact. MuJoCo skips contacts between two static bodies, but a peg with slide
  joints is no longer static, and the pegs are sunk 5 cm into the table. So
  `_prepare_moving_pegs` adds a `<contact><exclude>` for each peg/table pair. It also sets
  density 10000 on the pegs' colliding geoms, so that a nut lying against a peg cannot slow
  it down. The drive is kinematic either way.
- Paths. Peg footprint 2.3 cm, nut footprint 8 cm. Each path keeps the usual 2 cm margin
  from every earlier path. Peg paths also stay within `PEG_MAX_REACH_M` = 0.83 m of the
  robot base. This is enforced by 13 tangent wall segments every 15 deg (`_peg_reach_walls`).
  For reference, a top-down hand reaches about 0.78 m at table height and 0.81 m at 17 cm,
  both measured with the PyRoKi IK.
- The mixin draws the paths one after another. On its own that left a negative
  `clearance_m` in up to 18 of 30 resets, so under move_all the whole set is redrawn up to
  30 times (`MOVING_ALL_REDRAWS`) until every clearance is >= 0. With the redraws, 0 of 30
  resets ended negative in every combination tested.
- Success needs no change: `_check_success` reads the live peg `body_xpos`, so a nut seated
  on a moving peg counts (test `test_success_follows_the_moving_peg`).
- Prompt (`TASK_PROMPT_FIXES["nut_assembly"]`, `_NUT_ALL_EXTRA`): the moving-nut text,
  then "The pegs are moving too, independently of the nut and of each other … Observe the
  target peg the same way, and lower the nut over it where the peg will be when the nut
  comes down onto it …", followed by the generic "other objects may be moving" sentence.

Solver: `heuristics/nut_assembly/solver_s3_movingall.py` (model suffix `movingall`), built on
`solver_s3_moving.py`:

1. Observation. Every 1.5 s, the nut as before plus the square peg's top centre
   (`detect_brass_peg`: tall depth band, mean R-B >= 40; the steel round peg is about -7).
   This goes on until both models have a reversal in the sampled window.
2. Intercept grasp: unchanged.
3. Re-observe the peg with the nut in hand. A close_gripper on an already closed gripper
   serves as a 1.5 s wait. Samples more than 6 cm off the model are dropped.
4. In-hand estimate, as before, but with points within 4 cm of the predicted peg masked out.
5. Drop insertion (`drop_on_peg`):
   - Transfer to a hover above where the peg will be (2 s budget). The handle yaw is chosen
     so the hand ends nearest the base (`reach_ranked_axes`); without that, far drops ended
     2-3 cm short.
   - If a peg reversal falls within ±0.4 s, wait it out.
   - Descend to 1 cm above the peg top, aiming at the peg position 0.30 s later. The descent
     is timed with an exponential settling model (`move_duration`: 0.06 + 0.25 ln(err/0.02)
     s); the old linear model was 0.1-0.13 s off.
   - At most two short re-aims, each the difference of two back-to-back IK solves, so the
     arm stays on one branch (`retarget_joints`).
   - Release (the nut drops about 1 cm over the moving peg), then retract.

Offline results (scratch harness, a fresh env per seed, IK and vision services shared with
the sweeps):

| preset | n | success | failures |
|---|---|---|---|
| moving_all_slow | 10 (seeds 0-9) | 8/10 | seed 5: the drop was 0.776 m from the base, right at the reach limit, and the nut landed 11 cm off. Seed 8: the drop was 0.773 m out and the nut stuck on the peg top (z = 0.108). |
| moving_all_fast | 11 (seeds 0-10) | 11/11 | |

The plain `moving_target_*` presets still use `solver_s3_moving.py`. When nothing moves,
`solver_s3_movingall.py` falls back to the static pipeline.

Open issues:

- The peg reach limit (0.83 m) is above the hand's comfortable top-down reach at table height
  (about 0.78 m). Drops near the far end of a peg path are the remaining failure. Lowering
  `PEG_MAX_REACH_M` to about 0.78 would trade path variety for reach.
- The square nut only, as `solver_s3_moving.py`.

## Known limits / open decisions

- The in-hand lateral/yaw estimate is only trusted when the whole ring is visible; with the
  handle pointing away from the robot (+x in the base frame) the forearm hides part of the
  ring and the solver falls back to the gripper-centred prior (fine) or, when the ring is
  entirely hidden, to the planned along-handle offset (within ~6 mm with the current timing).
  A wrist camera would remove this.
- The solver only handles the square nut: `target_object_swap` (round nut) moves the round
  nut correctly in the env, but the solver's ROI/geometry is the square nut's (as the static
  solver). `both_nuts` + moving (only the square nut moves) is not covered by a solver either.
- Ring-first legs are never used; at 3 cm/s the wait for the handle-leading leg can be up to
  ~7 s. With observation (6-9 s), hover, waits and a retry the episode can reach 45 s of the
  50 s horizon; the retry is skipped when less than ~17 s remain.
- Trial-to-trial the pipeline is not bit-reproducible (the IK service warm-starts from its
  previous answer).
- The 0.09 m/s tier, curved trajectories and a perception-latency charge are not implemented
  (see cube-lifting-moving.md).
