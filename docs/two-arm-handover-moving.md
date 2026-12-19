# two_arm_handover with a moving hammer (`moving_target_slow` / `moving_target_fast`)

Status: implemented 2026-12-07 (presets wired on two_arm_handover, filtered out of
two_arm_handback, hard-coded S3 tracking solver, tests, sweeps). The carrier mechanism is the
one introduced for cube_lifting (`capx/envs/simulators/variant_dynamic.py`,
`MovingTargetMixin`; see `docs/cube-lifting-moving.md` and `docs/dynamic-tasks.md`); this note
covers what is specific to the hammer and the two arms.

## Task

| | |
|---|---|
| Scene | two_arm_handover (TwoArmHandoverVariants, `robosuite_handover_variants.py`): the hammer slides along the table while Arm 0 has to pick it up and hand it to Arm 1. Obstacles (the `distractor_object` cylinder) are only distractors; the hammer itself is what moves. |
| Motion | Straight line through the hammer's sampled start spot, random direction and start phase per episode (seeded), constant speed, back and forth over a 20 cm span. `moving_target_slow` 0.03 m/s, `moving_target_fast` 0.06 m/s. The table is TwoArmHandover's 0.8 x 0.3 m bridge between the arms (`table_true_size`), so with the 8 cm edge margin only directions within a few tens of degrees of the table's long axis fit, and that axis is the hammer's own: the hammer mostly slides lengthwise (head first or tip first), with a lateral component of at most ~0.7 x speed. |
| Goal (prompt) | two_arm_handover's Goal line plus the moving-object sentence (`variant_prompts.resolve_prompt("two_arm_handover", "moving_target_slow")`: "The hammer is moving: ... at roughly 3 cm per second ..."). |
| Success | Unchanged: Arm 1 holding the handle, Arm 0 not touching the hammer, hammer more than 0.10 m above the table (0.16 m under `harder_handover`). The slab lifts the resting hammer by 2 mm; nothing in the check sees that. |
| Horizon | 5000 control steps (250 s) as two_arm_handover. |

two_arm_handback (the reverse task) drops both presets: its hammer starts in Arm 1's hand
(`is_moving_target_preset` filter in `robosuite_handback_variants.py`).

## Wiring and what had to differ from cube_lifting

- `TwoArmHandoverVariants(MovingTargetMixin, VariantMixin, TwoArmHandover)`,
  `MOVING_TARGET_ATTR = "hammer"`, `_install_moving_target()` at the end of `_load_model`
  (after the mallet swap), `VARIATIONS.update(MOVING_TARGET_PRESETS)`.
- The slab is re-centred on the table. `MovingTargetCarrier.install` puts the slab body at
  world xy (0, 0), the table centre of every single-arm task; TwoArmHandover's table is centred
  on `table_offset = (0, -0.45, 0.8)`. Without the fix the slab lay off the table with only its
  edge under the hammer: the hammer did not follow (slip 190 mm) and was lifted 2 cm when the
  edge slid under it. `TwoArmHandoverVariants._install_moving_target` moves the body to the
  table centre; the slide joints are relative to the body, so the trajectory is unchanged.
- The table bounds are the true ones. `MovingTargetMixin._reset_internal` keeps the sweep
  inside `table_full_size` (0.8 x 1.2 m here, which TwoArmHandover only uses to place the robot
  bases); the arena is `table_true_size` (0.8 x 0.3 m). `TwoArmHandoverVariants._reset_internal`
  skips the mixin's carrier reset and runs it with the true table and 256 direction draws (few
  directions fit a 20 cm sweep on a 30 cm wide table). Over 8 seeds the clearance to the edge
  was >= 0 every time, directions 4-34 degrees off the x axis.
- The distractor cylinder is an obstacle with radius 2 cm + half the handle length (it sits
  off the handle-tip end of the hammer, x in [-0.35, -0.25] of the table). Not always
  satisfiable: a hammer spawned at x = -0.1 sweeping to -0.2 puts its tip at -0.32; the carrier
  then keeps the least bad direction (`clearance_m < 0` in `moving_target_status()`).
- The HammerObject is a CompositeObject; its `contact_geoms` (handle, head, neck, face, claw)
  all get the carrier's contact bit (conaffinity 1 -> 3, checked in the compiled model) and
  `root_body` is the handle body, which `_moving_target_start_xy` reads.
- Images and clock: the two-arm wrapper's `get_observation` already calls
  `_get_observations(force_update=True)`, which re-renders the cameras, so the stale-image fix
  of the single-arm wrappers (`refresh_images_if_stale`) is not needed; `_sim_step_count`
  advances in `_step_once` and all three `move_to_joints_blocking*` paths, so
  `get_current_time_s()` is right (checked against the carrier's own `elapsed_s`).

## Physics (privileged probe, seeds 0-7, 12 s after a 1 s settle)

- The hammer rests on two points (the head's underside and the handle tip; the handle is
  tilted 10-15 degrees, head end up) and is dragged through them. Slip of the hammer against
  the carrier: 0.7-2.6 mm typical, 8 mm worst case (oblique directions, both speeds); the
  tests require < 10 mm over 8 s.
- Yaw: 0.0-0.6 degrees typical, 3.3 degrees worst case (an oblique direction at 0.03 m/s
  and the shortest hammer); the tests require < 5 degrees. The long object does yaw a little
  on reversals, less than feared.
- The hammer is spawned intersecting the table and rises 2.5 cm (and shifts ~1 cm along its
  axis) during the first control steps, moving or not. A perception at t = 0 sees the
  unsettled hammer; the tracking solver waits 1.5 s before its first sample.

## Why it is hard for the existing pipeline

The static solver perceives once (t = 0), hovers 10 cm above the grasp point, descends and
closes: 1.5 + 1.8 + 1.0 s before the fingers touch, during which the hammer has moved 13 cm
(slow) or 26 cm (fast) along its axis, i.e. off the 7 cm of handle the grasp was aimed at,
onto the head (whose top blocks the descending fingers) or past the tip. The lateral
tolerance is the finger gap (8 cm) minus the handle (3-4 cm): +-2 cm. The static solver's
own baseline is 60 % (18/30) in `outputs/current/heuristic_singles`; the 97 % figure is the
level-up solver `solver_s3_hard.py` on `harder_handover`, which differs by the way Arm 1
approaches (see below).

## Hard-coded S3 solver (`heuristics/two_arm_handover/solver_s3_moving.py`, model `heuristic/two_arm_handover_moving`)

Imports `heuristics.two_arm_handover.solver_s3` (OWL-ViT box, SAM2 mask, depth deprojection;
`move_arm0/1`; the handover constants) and adds:

1. Observe from the home pose: one `open_gripper_arm0()` wait (1.5 s, the only "wait" the S3
   API has) so the spawned hammer has settled, then perceive every 1.5 s until a reversal has
   been seen with a sample after it, at least 5 samples (`observe_motion` in
   `heuristics/common.py`; 5-8 samples, 9-13.5 s). The tracked point is the HEAD END of the
   perceived bounding box (x of the box centre, -Y extreme): against ground truth it has a
   per-episode constant offset of -2.5..+2 cm (head size) and scatters by +-0.1 cm, whereas the
   handle-tip end is lost by up to 22 cm when the thin handle lies far from the camera, which
   makes the box centre (the static solver's reference) useless as a tracking point (2-3.5 cm
   scatter). The median x of the handle's own mask points was tried and dropped: the camera
   sees one side face of the handle and biases it by 1-3 cm; the box centre x is unbiased.
2. Fit the `MotionModel` (triangle wave, amplitude fixed to the prompted 10 cm): residuals
   under 1 mm, speed within 0.001 m/s in nearly every episode.
3. Intercept with Arm 0, fingers closing across the handle as in the static solver
   (`ARM0_GRASP_WXYZ`): the along-handle motion only moves the grip point along the handle,
   so only the lateral component has to be caught in the finger gap. Hover 8 cm above the
   predicted grip point (1.9 s), re-aim from the hover (0.7 s), descend (0.95 s) to where the
   hammer is at touchdown, close. The grip is aimed 30 % of the hammer's length from the head
   end (7-9 cm; the head occupies the first 4-5.5 cm and its top, 9 cm above the handle,
   blocks descending fingers); during the close the grip migrates along the handle by at
   most v x 0.3 s (measured <= 1.8 cm at 0.06 m/s), which only matters for where Arm 1 grasps.
   Fingertips 2.8 cm below the perceived top of the handle section (about 1 cm below the
   handle centre, where the static solver's grasp ends up); a hammer that has rolled onto the
   flat side of its head lies 2 cm lower than one propped on the head's edge, and a grasp
   2.5 cm higher on the handle leaves the hammer hanging 3 cm lower at the handover, where
   Arm 1 then closes above the handle (the first offline failure mode, 4/5).
   Re-perception from the hover and after the re-aim: the camera looks along the hammer from
   the head's side, so the head end stays visible with the hand over the grip point. The
   residual to the prediction becomes a time shift of the model (a phase error, valid across
   a reversal; 0.1-0.7 s in 8 of 10 fast episodes) plus a lateral offset; residuals beyond
   1 s / 3 cm (two detections of the gripper instead of the hammer) are ignored. Without it
   the fast prediction was off by 3-5 cm at touchdown in about a third of the episodes
   (descents take 0.85-1.2 s, the horizon from the last home sample is ~3.5 s).
   IK through `solve_ik_arm0` for the pose or its 180-degree twin, answers clear of the joint
   limits first (the wrist-flipped branch puts the hand centimetres off), then the twin used
   so far, then the smallest joint distance (a branch jump between neighbouring poses turns a
   0.8 s move into a 5 s one). A descent slower than 1.55 s is not closed on. A miss is
   detected without privileged state from the gripper opening after the close
   (`robot0_cartesian_pos[7]`: 0.28-0.58 on the handle; ~0 on nothing, >= 0.6 on the head top
   or pinching the head) and retried from the home pose with a fresh observation (the hammer
   may have been knocked off the carrier's line), up to 3 attempts.
4. Handover as in the static solver (lift to 0.19 m, carry to x = 0.81, turn the handle
   towards Arm 1, Arm 1 grasps 9-16 cm further out but at least 3 cm from the tip, Arm 0 lets
   go), with the lift and the quarter turn using the same twin orientation as the grasp (else
   the hand spins half a turn with the hammer and the handle ends up pointing at Arm 0), the
   handover y clipped to +-0.15 m (a moving hammer is grasped anywhere in a 40 cm window), and
   Arm 1 rising straight up at its home x before moving over the hammer (the static solver's
   direct home -> pregrasp move sweeps Arm 1's fingers through the handle tip when the handle
   is long: 2 of 4 baseline episodes offline, tilt jumping to -47 degrees; the hard solver's
   25 cm-above waypoint was tried and gave more collisions here).

Offline (harness, 10 episodes each, the k-th draws of one seeded env): slow 10/10 and 9/10
in the last two versions, fast 8/10 (the two failures: an episode whose hammer deviates from
the fitted line by 5-7 cm at touchdown in every version, and one whose descents are blocked
by the head after a 3 cm prediction error).

## Results (2026-12-07)

| two_arm_handover | static baseline | moving_target_slow (0.03 m/s) | moving_target_fast (0.06 m/s) |
|---|---|---|---|
| static S3 solver `solver_s3.py` (perceive once, open loop) | 60% (18/30) | 2/10 | 0/10 |
| tracking S3 solver `solver_s3_moving.py` (n=30) | - | 83% (25/30), 3 crashes | 67% (20/30), 3 crashes |
| tracking solver, offline harness (n=10, same code) | - | 10/10 | 8/10 |
| claude-code sonnet, single turn (n=10, high-level API) | 0% (0/20) | 0/10 | 0/10 |
| claude-code sonnet, multi-turn | - | not run | not run |

Static-baseline numbers are the existing sweeps in `outputs/current` (`heuristic_singles`,
`llm_camera`); the level-up solver `solver_s3_hard.py` is 97% (29/30) on `harder_handover`.
Dynamic runs: `outputs/current/two_arm_handover_moving/{heur_moving2,heur_static_moving,
claude_moving}_two_arm_handover_20261207_*`. `heur_moving_two_arm_handover_20261207_*` there
is the same solver before its detection filter (26/30 slow, 14/30 fast): OWL-ViT sometimes
returned a 155 x 190 px box over Arm 0 (score ~0.09) as its best "hammer", whose deprojected
"head end" 0.35 m up in the air wrecked the motion fit (speeds of 0.02-0.12 m/s, directions
the narrow table cannot produce); the filter rejects boxes larger than 110 px and point
clouds whose lowest point is not on the table. The multi-turn row is empty because
`env_configs/two_arm_handover/` has no `*_variants_multiturn.yaml`.

The 6 crashes are the same event: no plausible hammer detection in three consecutive frames
1.5 s apart (4 of them on the very first sample), where the solver now raises instead of
fitting garbage. Of the remaining failures, the slow ones are handovers that drop the hammer
after a good-looking grasp (opening 0.40-0.49), the fast ones are mostly grasps that closed on
nothing (opening ~0.02, 4 cases: a prediction error at 6 cm/s with the lateral tolerance of
+-2 cm) or descents blocked by the head top (5 s moves, 3 cases). Offline the same code made
10/10 slow and 8/10 fast on the harness's 10 draws; the sweep's 30 unseeded draws are harder
on the detector (hammers spawned far from the camera), which the harness draws happened not
to include.

Single-turn sonnet reads the prompt (two or more perceptions, a velocity estimate, aiming at
the arrival point) but no trial ever closes on the hammer: rewards 0.02-0.08, the shaped
approach reward. Its static-task baseline is 0/20 as well, so the moving presets add nothing
measurable for the LLM on this task; the hard-coded tracking number is the result.

## Known limits / open decisions

- Detection is the weakest link: OWL-ViT's best "hammer" is sometimes the arm or nothing
  plausible (6/60 sweep trials crash on it after 3 retries, 4 on the first frame). More
  retries, a depth-based fallback (the only thing above the table plane in the hammer's
  region) or SAM3 with a text prompt would remove most of those; not done.

- Perception only from the home pose: with Arm 0 over the hammer SAM2 cuts the arm into the
  mask, so the last ~3.5 s (hover, re-aim, descent, contact) run on the model alone. At
  0.06 m/s that is 21 cm of travel predicted from 5-8 samples; the reversal timing is what
  the fixed 20 cm amplitude buys.
- The grasp check only knows "something between the fingers": a grip on the head top that
  happens to pinch the head (4 cm wide) passes and Arm 1 still finds the handle 10 cm
  further out, which is fine; a grip on the last centimetres of the handle passes too and
  Arm 1 then closes on air. Aiming 7 cm from the head end (not the static 6) biases errors
  towards the head.
- `distractor_object` + moving: the distractor sits where the handle tip sweeps for some
  spawns; the carrier reports a negative clearance and the hammer may push it. Not handled
  beyond the obstacle radius.
- Harness episodes reuse one env (`seed` is only the robosuite rng at construction), so the
  offline "seeds" are the k-th draw of one stream; the sweeps are unseeded in the same way.
- `variant_dynamic.py` (not edited here, shared): `MovingTargetCarrier.install` assumes the
  table is centred at the world origin and `MovingTargetMixin._reset_internal` uses
  `table_full_size`; both are worked around in the handover env and should move into the
  mixin as hooks (`table_center_xy` for `install`, a `_moving_target_table()` override).
