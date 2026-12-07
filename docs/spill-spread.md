# spill_spread: the reverse of spill_wipe

Status: implemented 2026-12-07 (environment, prompts, yaml configs, hard-coded S3 solver,
tests). Follows the cube_unstack template (docs/cube-unstack.md, docs/reverse-tasks-brief.md).

Wiping has no physical reverse, so the stand-in inverts robosuite Wipe's marker mechanics:
spill_wipe hides a visible dirt marker when the sponge passes over it; spill_spread reveals
(deposits) a hidden one where the sponge is pressed on the table.

## Task

| | |
|---|---|
| Initial state | Clean table except a pale-yellow, visual-only rectangle (the marked region) drawn on it, 0.13-0.17 m x 0.18-0.24 m (about two footprints of the original spill), random position inside the original spill's coverage area and inside the camera's full view. Its 100 dirt markers (the arena's own `num_markers` discs, 4 cm, dirt material) sit on a 10 x 10 grid inside the outline, hidden. Sponge (WipingGripper) in the air at the home pose. |
| Goal (prompt) | Spread the brown stain over the whole yellow marked region with the sponge; stay inside the region, do not ram the sponge into the table; lift the sponge off the table at the end. |
| Deposit rule | A marker turns visible when its centre is under the pad footprint (robosuite Wipe's `_get_active_markers` geometry: pad plane within 2 cm, inside the corner rectangle) **while a pad geom is in contact with the table**. Hovering deposits nothing (spill_wipe's rule needs no contact). |
| Success | All of: >= 90% of the region markers deposited; sponge lifted at the end (no pad-table contact, pad underside >= 1 cm above the table); and over the whole episode no pad-table contact point more than 2.5 cm outside every region, pad-table normal force never above 400 N, no other robot geom ever touching the table. |
| Reward | 1.0 on success; otherwise 0.9 x deposited fraction, halved once an anti-cheat flag is raised. |
| Horizon | 4000 sim steps, as spill_wipe (each `move_to_joints` call is at most 10 steps). |

### Thresholds and how they were chosen

Measured on the baseline scene with the reduced API (flat pad, `DOWN_WXYZ`, TCP offset
-0.0158 m); the pad underside sits ~0.024 m below the commanded TCP.

| Commanded TCP above table top | Pad contact | Peak pad-table normal force | Pad |
|---|---|---|---|
| 0.025-0.03 m | none (1-6 mm above) | 0 | level |
| 0.016-0.02 m | 70 contact points | 80-185 N | level, deposits everything under it |
| 0.0-0.012 m | partial | 170-305 N | tilted, one edge lifts, deposits less |
| -0.05 m (ram) | partial | 330 N | tilted |
| -0.10 m (ram, also in the tests) | partial | 457-460 N | tilted |

- `SUCCESS_FRACTION = 0.9`: the solver deposits 95-98% on its first pass and 100% after its
  look-and-mop-up, so 90% leaves margin for an honest policy that misses a corner, while a
  region with a whole pad-width strip left out (~20-30% of the markers) fails.
- `OUTSIDE_TOL_M = 0.025` (contact points, i.e. the pad's collision boxes, 0.12 x 0.06 m):
  a pad kept inside the outline reads 0; IK tracking error near the robot base pushed the
  solver's pad up to ~2 cm out before its arm handling was fixed (now 0 on the 60 final offline seeds).
  Rubbing the table outside the outline by more than a few cm fails.
- `FORCE_MAX_N = 400`: robosuite Wipe's own limit (`pressure_threshold_max`, 600 N) is never
  reached here, since the joint controller saturates. 400 N lies above every honest press
  measured (<= ~370 N, incl. commanding the TCP 2 cm into the table) and below ramming
  10 cm into it (~460 N). It only catches crude ramming; see open decisions.
- `LIFT_MIN_M = 0.01`: anything clearly off the table.
- Arm-table contact: robosuite Wipe terminates the episode on it (`_check_terminated`, which
  the capx wrapper ignores); here it is tracked and fails the episode.

## Presets

Every spill_wipe preset carries over unchanged: colour tints (they tint the shared dirt
material, i.e. the deposited stain; the yellow region keeps its colour), object_position_shift
(the arena's biased start-position sampler places the region), robot_position_shift,
lighting, distractor (a fixed box off the region area), camera orbits, action_noise_* /
action_bias_*, language_paraphrase, compound_hard. Presets that set `two_clusters`
(target_object_swap, harder_spill) mark two separate regions (each 0.75x the size, at least
4 cm apart, markers split between them); harder_spill also uses 260 markers (denser grid).

Prompt fixes (`variant_prompts.py`): colour tints drop "brown" (as spill_wipe);
target_object_swap / harder_spill switch the prompt to "both yellow marked regions".

Observation leak closed: robosuite Wipe's `wipe_centroid` / `gripper_to_wipe_centroid` /
`wipe_radius` observations are the centroid of the not-yet-wiped markers, which here would
be the hidden region's ground-truth centre; SpreadVariants reports zeros instead.
(spill_wipe itself still exposes the remaining-dirt centroid in its observation dict.)

## Files

| Piece | Path |
|---|---|
| Simulator + success check | `capx/envs/simulators/robosuite_spill_spread_variants.py` (`SpreadVariants`, subclass of `WipeVariants`; wrapper `FrankaRobosuiteSpillSpreadVariantsLowLevel`) |
| Code env + prompt | `capx/envs/tasks/franka/franka_spill_spread.py` |
| Configs | `env_configs/spill_spread/franka_robosuite_spill_spread_variants.yaml`, `..._variants_multiturn.yaml` |
| Hard-coded S3 solver | `heuristics/spill_spread/solver_s3.py` |
| Tests | `tests/test_spill_spread_env.py` |

Shared-file edits: `robosuite_spill_wipe_variants.py` (wrapper builds `self.VARIANTS_ENV_CLS`,
default `WipeVariants`: backward compatible), both `__init__.py` (registration),
`variant_prompts.py` (TASK_PROMPTS entry + fixes), `variants_common.py` (S3 API class:
`FrankaControlSpillWipeApiReduced`), `scripts/sweep_lib.sh` (TASK_CONFIG_MAP, not TASK_ORDER).

Run it like any other task; it is in the sweep scripts' task map but not in the default
`all` list:

```
bash scripts/run_heuristic_sweep_parallel.sh 3 30 8123 spill_spread heur_spill_spread singles
bash scripts/run_claude_code_sweep_parallel.sh sonnet 3 10 8112 spill_spread claude_spill_spread singles
SWEEP_TASK_CONFIG_SUFFIX=_multiturn bash scripts/run_claude_code_sweep_parallel.sh sonnet 3 10 8112 spill_spread claude_spill_spread_mt singles
```

(Baseline only: pass a TSV plan, e.g. a file containing `spill_spread baseline 30`, as the
TOTAL_TRIALS argument.)

## Baseline

2026-12-07, full sweep pipeline (static-solver stub on port 8123, shared services; outputs
archived under `outputs/current/spill_spread/heur_spill_spread_baseline/`):

| Run | Success |
|---|---|
| Hard-coded `solver_s3.py`, baseline, n=30 | 30/30 (average reward 1.000) |

Offline with ground truth (scratch harness, final solver): baseline 60/60 seeds
(97-100% markers deposited, no pad contact outside the region, peak pad force 75-250 N),
target_object_swap (two regions) 15/15. The earlier solver versions' failures are in
"Lessons" below.

## Solver

`heuristics/spill_spread/solver_s3.py` reuses spill_wipe's table-height measurement and
heuristics/common.py. Perception: yellow = chroma (min(R, G) - B relative to brightness)
on the table plane from RGB-D, one connected component per region, base-frame bounding box.
Each region is rastered in strips along x with the whole pad footprint kept inside the
box (pad edge 6 mm / 12 mm inside it), pressing at TCP 2 cm above the table; then it looks
again from a pose that does not hide the table and re-presses any yellow patch at least
1.5 cm wide (a fully stained region still shows thin yellow slivers: the 5 mm tall stain
discs hide the far edge and expose the near one, and round discs leave the corners), and
lifts the sponge. ~25-60 moves, 230-700 sim steps of the 4000.

Lessons:

- One 10-step move does not finish a 6 cm descent: the first waypoint of each strip was
  never pressed (13-14% of the markers missing) until the strip start is commanded 3 times.
- Arm posture, not perception, caused every failure. The pad is symmetric under 180 deg, so
  each pose has two IK twins; close to the robot base both are near the wrist-flip boundary
  (q6 3.2-3.4), `solve_ik_symmetric`'s margin-first rule alternates between them, and the
  IK service also returns different null-space postures for the same target. A posture
  change with the pad pressed swings the wrist and drags the pad 2-7 cm, out of the region
  (first version: 6/70 failures, all `pressed_outside_region`). Fixes, in that order of
  effect: pick the twin closest to the previous joints (only the |q5| > 2.4 / q6 > 3.5
  answers count as the tilted branch); re-send the cached joints when settling on one target;
  any pressed move whose IK answer jumps > 0.6 rad on some joint lifts, reconfigures in the
  air and comes down again; after settling, a pad tilted > 4.5 deg (robot's own eef
  quaternion) gets a fresh IK answer.

## Open decisions

- Pressing just outside the outline (up to 2.5 cm, pad contact points) is tolerated; a
  policy that smears a little past the edge passes. Tighter means the solver/LLM must
  hold the pad edge within IK tracking error of the outline.
- A marker counts once deposited; nothing is ever "un-deposited", so a policy can spread
  the region in any order or press the same place repeatedly.
- The force limit (400 N) only catches ramming the sponge ~10 cm into the table; commanding
  it a few cm into the table (300-330 N) passes. The joint controller saturates, so force is
  a weak signal here; pad tilt or commanded-depth checks would be alternatives.
- Thin yellow slivers stay visible along the outline after a complete spread (rendering of
  the 5 mm tall discs): a policy that insists on "no yellow left" will keep pressing. The
  prompt says to cover the region, not to hide every yellow pixel.
- The region is axis-aligned with the table and never rotated; a random yaw would make the
  raster harder.
- harder_spill is not registered as spill_spread's DIFFICULTY_PRESETS level-up; a dedicated
  level-up preset (bigger / rotated / more regions) and `solver_s3_hard.py` are optional
  and not done.
