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
