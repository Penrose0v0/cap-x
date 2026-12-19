# cube_stack with a moving cube (`moving_target_slow` / `moving_target_fast`)

Status: implemented 2026-12-07 (two presets on cube_stack, hard-coded S3 tracking solver,
tests, sweeps). Second task on the carrier mechanism of
`capx/envs/simulators/variant_dynamic.py` (`MovingTargetMixin`); the mechanism itself, the
stale-image fix and the motion model are described in `docs/cube-lifting-moving.md` and are
not repeated here.

## Task

| | |
|---|---|
| Scene | cube_stack (StackVariants, `robosuite_cubes_variants.py`): the PICKED cube, cubeA (red, 4 cm), slides across the table while the robot acts; the base cube cubeB (green, 5 cm) stays where the placement sampler put it, as does cubeC under `stack_3_cubes` and any distractor. |
| Motion | As cube_lifting: straight line through cubeA's sampled start spot, random direction and start phase per episode (seeded), constant speed, back and forth over a 20 cm span. `moving_target_slow` 0.03 m/s, `moving_target_fast` 0.06 m/s. |
| Obstacles | The swept segment keeps clear of cubeB (and cubeC, and distractor cylinders): `StackVariants._moving_target_obstacles()` reports them with radius 4.5 cm (cubeB's half-diagonal 3.5 cm plus cubeA's 2.8 cm, both may be yawed; the carrier adds its 2 cm margin), 3.5 cm for a 2 cm distractor cylinder. Over the 36 x 24 cm sampling region a few directions are rejected per episode; a clear sweep is always found within the carrier's 64 draws (`clearance_m >= 0` on every seed tested). |
| Goal (prompt) | cube_stack's Goal line plus the moving-target sentence of `variant_prompts` ("The red cube is moving ... at roughly 3 (or 6) cm per second ... The green cube does not move."). `resolve_prompt("cube_stack", "moving_target_slow")`; the sweep scripts apply it. |
| Success | Unchanged: cubeA in contact with cubeB and not grasped (upstream `Stack._check_success`). A cube placed on cubeB stays there: the carrier slab only touches cubeA (contact bits), and cubeA on cubeB is 5 cm above the slab. `stack_3_cubes` composes (cubeA on cubeB on cubeC). |
| Horizon | 1500 control steps (75 s) as cube_stack. |
| Configs | The cube_stack variants yamls (`env_configs/cube_stack/franka_robosuite_cube_stack_variants.yaml`, `..._multiturn.yaml`) with `variation: moving_target_slow` / `moving_target_fast`; composable ("moving_target_slow+lighting_dim"). |

Env wiring (`robosuite_cubes_variants.py`): `StackVariants(MovingTargetMixin, VariantMixin,
Stack)`, `MOVING_TARGET_ATTR = "cubeA"`, `_install_moving_target()` last in `_load_model`,
`VARIATIONS.update(MOVING_TARGET_PRESETS)`; the low-level wrapper calls
`refresh_images_if_stale()` in `get_observation` and marks the images stale after its raw
settle loop in `reset`, as the cube_lifting wrapper does. Tests:
`tests/test_cube_stack_moving.py` (no carrier without the preset; cubeA follows the carrier
within 8 mm over 8 s at both speeds while cubeB does not move; the sweep clears cubeB over
two full periods on six seeds, and cubeC / a distractor; seeded direction; a cube teleported
onto cubeB stays and counts as success while the slab keeps sweeping; prompt text).

## Why it is harder than cube_lifting

The intercept is the same problem (capture window = the 8 cm finger gap minus the 4 cm cube,
so +-0.67 s at 3 cm/s and +-0.33 s at 6 cm/s, with the fingers closing along the motion so
a cube inside the gap gets trapped against the leading finger). What is new is the
perception: the static cube_stack solver tells the two cubes apart by footprint (5 cm vs
4 cm) from the depth blobs on the table, and from the home pose that ranking is fragile:

- the open fingers at the home pose are two small foreground blobs about 17 cm above the
  table, inside the solver's workspace band;
- whenever the sliding cubeA passes within a few cm of cubeB (the sweep keeps 6.5 cm
  between their centres, a few pixels from this camera) the two cubes merge into one
  non-square blob, which the static ranking rejects, and the two finger blobs become "the
  cubes";
- even with both cubes separate, the depth footprints overlap (5.2-5.8 cm measured for
  cubeA against 5.8-7.6 cm for cubeB) and the roles swapped in about one frame in ten.

A swapped or finger sample puts a wrong point into cubeA's track: the triangle-wave fit then
reports a 9-11 cm/s cube with a 2-4 cm residual and the hand descends about a second off.
Before these were handled the tracking solver was at 6/10 offline at 0.06 m/s.

## Hard-coded S3 solver (`heuristics/cube_stack/solver_s3_moving.py`, model `heuristic/cube_stack_moving`)

Reuses the static solver's depth pipeline, `move_pose` and `place_on_base`, and the
cube_lifting tracking solver's intercept; sweeps run it with `SOLVER_SUFFIX=moving`.

1. Observe from the home pose: both cubes are perceived every 1.5 s (`open_gripper()` on an
   open gripper is the wait) until cubeA's reversal has been seen with one sample after it
   (`observe_motion`, at least 5 samples). `perceive_cubes` keeps only blobs whose top is
   2.5-8 cm above the table (fingers out), assigns the roles by cubeB's fixed position once
   it has been seen (within 2 cm; the taller top before that, footprint only as the last
   fallback), and when the cubes are merged in a frame it waits and looks again instead of
   recording a sample (6-7 such skips per 15 episodes). cubeB's centre and top height are
   the medians over the samples; it is not looked at again.
2. Fit: `MotionModel` (triangle wave, amplitude fixed to the prompted 20 cm span). Residuals
   0.1-1.4 mm on every seed after the perception fixes.
3. Intercept: hover 6 cm above the predicted grasp point (home -> hover 1.1-1.8 s, up to
   4.4 s on the wrist-flipped IK branch), re-aim once from the hover (0.3-1.1 s), descend to
   the position predicted for touchdown 0.5 s later minus a 0.75 cm lead, close, lift 18 cm.
   Hand yawed so the fingers close along the motion. The IK twin (180 deg about the
   approach axis) with the better joint-limit margin is chosen from the predicted grasp
   pose before the hover and again at the preplace, as in `solver_s3_hard.py`, and kept
   through hover / re-aim / descent: the flipped branch lands centimetres off and takes
   3-4 s to reach, and a twin switch between the hover and the re-aim (a 180 deg wrist turn,
   3 s) costs the intercept (the two fast failures of a first sweep, 28/30, before the labels were
   made exact). Reach: a top-down grasp
   further than ~0.8 m from the base (the far end of a path that starts at the edge of the
   36 cm sampling region) comes back with q7 clamped and the hand short of the target, so
   when the planned touchdown lies beyond 0.78 m the solver waits (1.5 s steps, at most one
   period) until it lies within 0.74 m: the path is 20 cm long, so the cube always comes
   back.
4. Place: the static solver's `place_on_base` on the median cubeB detection, with the
   grasp-to-centre offset taken as zero (the fingers centre the cube along their closing axis,
   and the lateral prediction error is a few mm; cubeA ends 0-1.4 cm from cubeB's centre).

Timing constants: T_HOVER_S 3.0 (only used for the first aim, which is corrected at the
hover), T_SHIFT_S 0.65, T_DESC_S 0.5, TOUCHDOWN_LEAD_M 0.0075, HOVER_HEIGHT_M 0.06,
WAIT_S 1.5, MAX_REACH_M 0.78 / GOOD_REACH_M 0.74, MIN_IK_MARGIN_RAD 0.16. The descent is a first-order approach (the fingertips are within 1 cm of the
grasp height 0.5 s after the command, the joint-space move returns 0.65-1.05 s after it), so
the aim is for 0.5 s, not for the move's return. Aim-vs-truth at the aimed touchdown time
over 15 offline seeds per speed: along the motion -1.0 to +1.3 cm (the 0.75 cm lead
included), lateral under 0.3 cm.

Offline (harness): slow 26/26 seeds, fast 27/27 (the last 12 with the reach rule, among
them the seed that had failed at 0.83 m), static baseline 5/5.

## Results (2026-12-07)

| cube_stack | static baseline | moving_target_slow (0.03 m/s) | moving_target_fast (0.06 m/s) |
|---|---|---|---|
| static S3 solver (perceive once, open loop) | 25/30 | 0/10 | 1/10 (1 crash) |
| tracking S3 solver `solver_s3_moving.py` (n=30) | 5/5 offline | 30/30 | 30/30 |
| claude-code sonnet, single turn (n=10) | 12/20 | 2/10 | 0/10 |
| claude-code sonnet, multi-turn (n=10, last saved turn) | - | 3/10 (2 crash) | 1/10 |

Static baseline numbers are the existing sweeps in `outputs/current` (heuristic singles,
claude singles). Dynamic runs:
`outputs/current/cube_stack_moving/{heur_moving,heur_static_moving,claude_moving,claude_movingmt}_cube_stack_20261207_*`.

The static solver perceives once and grasps where cubeA was; at 3 cm/s the cube is a cube
width away before the hand arrives (its one fast success is a cube that came back). Single-turn
sonnet does what the prompt says (two perceptions for the direction, the prompted speed as the
magnitude since the elapsed time between perceptions is unknown to it, a lead) but guesses the
lead time (4 s for an approach that takes about 1 s) and never handles a reversal; every
failed trial ends with reward 0.000-0.004 (the hand came down on an empty table, nothing was
lifted). Multi-turn recovers less than on cube_lifting (7-8/10 there): the stacking task
needs a second placement phase after the grasp, the observation loops the model writes
(sleeping by repeated gripper commands) use up the 75 s horizon in 2-3 turns, and one slow
trial had stacked the cube on an earlier turn, kept going, and knocked the stack over
(counted as a failure: the last saved turn is what the trial ends with). Multi-turn crashes
are generated-code exceptions on the last turn.

## moving_all_slow / moving_all_fast: the green cube moves too (2026-12-14)

"Everything that rests on the table moves, each independently" (variant_dynamic.py,
`move_all`). Under these presets cubeB, cubeC (`stack_3_cubes`) and any distractor get their
own hidden carrier (contact bits 4, 8, 16; cubeA keeps 2), their own random direction and
phase, the same speed and span as cubeA.

| | |
|---|---|
| Wiring | `StackVariants._moving_secondary_objects()` = [cubeB, cubeC, distractors]. Footprint radii for the path-vs-path test: cubeA 2.5 cm (`MOVING_TARGET_RADIUS_M`), cubeB 3 cm, cubeC 2.5 cm, cylinder 2 cm; with the carrier's 2 cm margin cubeA's and cubeB's centre lines stay >= 7.5 cm apart (faces touch at 4.5, corners at 6.3). Under move_all cubeA's own obstacles are the secondaries' start spots with the same sums (else cubeB's start could lie closer to cubeA's path than its own path is allowed to), and each secondary also avoids the other secondaries' start spots (`_moving_secondary_obstacles`; the mixin only checks earlier movers' paths). 256 direction draws (`_MOVING_TARGET_ATTEMPTS`). moving_target_* is unchanged (same obstacles, same draws). |
| Unsatisfiable starts | When the sampler puts the two cubes closer than 7.5 cm no direction is clear; the carrier keeps the least bad (`clearance_m` down to -0.011 in the 2-cube scene, -0.02 with stack_3_cubes + distractor). No cube-cube contact seen in 8-13 s probes of ~20 scenes (2-4 movers). |
| Success | Unchanged. A red cube set on the moving green cube rides along (test: teleported on cubeB at 6 cm/s, 3 s, stays within 5 mm and counts). |
| Prompt | Goal line + moving sentence for the red cube + "The green cube is moving too, independently of the red cube: it slides back and forth along its own straight line (its own direction, over about 20 cm, at the same speed). Observe it the same way, and set the red cube down on the green cube where the green cube will be when the red cube touches it, not where it was seen; once the red cube rests on it, the red cube rides along. Any other object on the table may be moving too, each along its own path." |
| Tests | `tests/test_cube_stack_moving.py` (moving_all part): distinct bits and per-cube contact affinities, both cubes follow their carriers within 8 mm and never touch, path clearance over 6 seeds, cubeC / distractor secondaries, the riding red cube, prompt text. |

Hard-coded solver: `heuristics/cube_stack/solver_s3_movingall.py` (model
`heuristic/cube_stack_movingall`, sweep `SOLVER_SUFFIX=movingall`; one token, the stub
server splits model names at the last underscore). It imports `solver_s3_moving.py` and
changes three things: (1) both cubes are tracked from the home pose, sampling until both
MotionModels have seen a reversal; roles by the taller top (cubeB 1 cm higher in every
frame), predictions only as a fallback; frames with a cube cut by the image border are
skipped. (2) The grasp intercept is the moving_target solver's; reach waits are planned
(first start time whose arrival is within 0.74 m, else the smallest reach). (3) The place is
a second intercept with every move planned on its predicted duration: a blocking joint move
returns after 0.10 + 0.25 ln(|dq| / 0.02) s (within one control step over ~150 moves), so IK
is solved for a guessed arrival, the duration predicted from the joints, the aim re-timed,
the closest of 3 IK answers kept (the service warm-starts and alternates branches); release
1 cm above cubeB's top, the fingers closing across cubeB's motion (with the grasp yaw the
leading finger knocked the cube off in 5 of 8 fast trials), retract straight up.

Offline harness, final code, two rng streams, n = 25 per speed: slow 25/25, fast 24/25. The
fast failure is a tilted grasp (cube caught on a corner, wedged in the fingers at release,
dropped beside cubeB). Release offset to cubeB's centre 0-2.2 cm. The solver was not run on
moving_target_* (use `solver_s3_moving.py` there) or on the stack_3_cubes / distractor
compositions. Not yet swept through the CLI pipeline.

## Known limits / open decisions

- The static solver's offline baseline rate is noisy (4/8 to 7/8 on the same seeds in
  consecutive harness runs, with identical perception): the shared IK service warm-starts
  from its previous answer, so a trial's grasp depends on what ran before it. The tracking
  solver's twin selection removes most of that.
- Perception from the home pose only: as for cube_lifting, the hand over the cube is cut into
  the depth blob, so the last ~2 s run on the model alone.
- The merged-cubes skip costs 1.5 s per bad frame; with a slow cube parked next to cubeB
  (it dwells near the reversal) up to 6 frames are skipped before the solver gives up.
  Not seen in 30 offline episodes.
- `distractor_object` / `stack_3_cubes` + moving: the obstacles are avoided by the sweep
  and covered by the tests, but the solver was not run on these compositions (the
  distractor is dropped by the height filter only if it is not cube-height: the cylinder's
  top is 4 cm up, so it would pass the filter; the footprint fallback then decides).
- Same open items as cube_lifting: 0.09 m/s tier, curved trajectories, latency charge for
  perception calls; the multi-turn yaml's prompt patch drops the multi-turn instruction
  lines.
