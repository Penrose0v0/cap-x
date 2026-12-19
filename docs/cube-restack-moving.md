# cube_restack and cube_unstack with a moving stack (`moving_target_slow` / `moving_target_fast`)

Status: implemented 2026-12-07 (presets on both tasks, carrier-aware unstack success check,
hard-coded S3 tracking solvers, tests, sweeps). Same mechanism as cube_lifting
(`docs/cube-lifting-moving.md`, `capx/envs/simulators/variant_dynamic.py`); this doc covers
what is specific to a stack of cubes riding the carrier.

## Tasks

| | cube_restack | cube_unstack |
|---|---|---|
| Scene | RestackVariants (`robosuite_cubes_restack_variants.py`): green cubeB starts on red cubeA. | UnstackVariants (`robosuite_cubes_unstack_variants.py`, built on RestackVariants): the same stack, or the red/green/blue tower of `unstack_3_cubes`. |
| What moves | The BOTTOM cube (red cubeA) is the carried object (`_moving_target_object`); the cube(s) on top ride along through their own friction. Straight line through the stack's sampled spot, random direction and phase per episode (seeded), 20 cm span, 0.03 / 0.06 m/s. Obstacles the sweep avoids: distractors and, under `stack_3_cubes`, the separately placed blue cube. | Same (inherited; the 3-cube tower rides along too). |
| Goal (prompt) | Restack's Goal line plus the moving sentence: the stack moves, both cubes together until one is lifted off, whatever is set down on the table stays where it is put. `resolve_prompt("cube_restack", "moving_target_slow")`. | Unstack's Goal line rewritten: put the green cube down well clear of the red cube's WHOLE path, do not push, lift or block the red cube. `resolve_prompt("cube_unstack", ...)`. |
| Success | Unchanged: red resting on green (contact, red more than 4 cm above the table, not grasped) and the stack not held in the air. The final stack sits on the carrier (green 2 mm higher than on the table), which no term notices. Verified by the test. | Changed, see below. |
| Horizon | 1500 control steps (75 s). | Same. |

Both presets compose with every other preset of the two tasks. `unstack_3_cubes +
moving_target_fast` works physically (tower slip under 2 mm); the moving solver handles it when
it sees a blue cube, it was not swept.

### Physics: the stack rides the carrier

Measured over 16 s with reversals (`tests/test_cube_restack_moving.py`): bottom cube vs
carrier 0.5 mm (slow) / 1.2 mm (fast); top cube vs bottom cube 0.1-0.6 mm (2 cubes), 1.5 mm
(top of the 3-cube tower at 0.06 m/s); no hop at the instantaneous reversals of the triangle
wave. The top cube does not slip off at either speed.

### Physics: a held cube anchors the cube under it

While the gripper holds the top cube at the stack, the bottom cube stops moving and the
carrier slides on underneath at full speed (`heuristics` traces: the bottom cube's lag grows at
5.5-6 cm/s the whole time the green cube is gripped, with the arm fully settled and the green
cube not pressed down). Cube-on-cube friction wins over carrier-on-cube friction for these
6 g cubes even though the carrier carries twice the normal force. The S3 `close_gripper()`
primitive steps 1.5 s; the fingers are physically closed after about 0.35 s, so every pick
from the stack costs the bottom cube about 1.15 s x speed of lag along the path (3.5 cm slow,
7 cm fast) even when nothing else touches it. For cube_restack this does not matter (the red
cube is re-observed before it is picked); for cube_unstack it is the reason the "leave the red
cube where it is" term had to change.

## Success-check changes (cube_unstack)

`UnstackVariants.unstack_status()` / `_check_success()`:

- `bottom_drift_m` is measured relative to the carrier: the bottom cube's xy against its start
  spot plus the carrier's current displacement (`moving_target_status()["displacement_xy"]`).
  Without the preset the displacement is zero and the check is the old one.
- The drift is split along the path direction and across it. Across: the static 3 cm
  (`BOTTOM_MAX_DRIFT_M`). Along: 3 cm plus `ANCHOR_HOLD_S` (1.5 s) x speed per cube taken off
  the tower (7.5 cm at 0.03 m/s, 12 cm at 0.06 m/s for the 2-cube task), the lag one gripper
  hold at the stack costs by the physics above. A tower pushed sideways still fails; one pushed
  along the path fails once it is further than a hold's lag.
- `off_path`: every upper cube's xy has to be at least `MIN_SEPARATION_M` (5 cm) from the
  bottom cube's whole swept segment (`bottom_swept_segment()`, from
  `MovingTargetCarrier.swept_segment`), not just from where the red cube is at the end: a cube
  left on the path is hit on the next pass. Static: the segment degenerates to the spawn spot
  and the term repeats `too_close`.
- `on_table` is unchanged (the 8 mm slack covers the carrier's 2 mm).

Everything else (resting flat, apart, not touching, not held) is as before.

## Hard-coded S3 solvers

`heuristics/cube_restack/solver_s3_moving.py` (model `heuristic/cube_restack_moving`) and
`heuristics/cube_unstack/solver_s3_moving.py` (`heuristic/cube_unstack_moving`, imports the
restack one). Perception and motions are the static solvers' (colour mask -> RGB-D points,
`move_pose` with the joint-limit twin, `place_cube`, `look_away`).

1. Observe from a pose that does not block the camera (the start pose, later the look pose):
   `perceive_cube` every 1.5 s (`open_gripper()` is the only wait) until a reversal has been
   seen with one sample after it (`heuristics/common.py`: `observe_motion` + `MotionModel`,
   triangle wave with the amplitude fixed to the prompted 20 cm span). Detections that are
   not a cube on the table (the red cube's path can leave the camera's view near the far
   table edge; the colour picker then returns a few stray red pixels) are skipped.
2. Park spot clear of the path: the swept segment is known from the fitted model; the put-down
   target is at least 10 cm from it (two half-diagonals plus the open fingers), 10 cm from any
   cube already on the table, on free table (depth points), inside the reachable workspace.
3. Intercept (both grasps of restack, the green grasp of unstack): hover 6 cm above the
   predicted grasp point, hand yawed so the fingers close ALONG the motion; align from the
   hover; descend vertically; close; lift. Grasp heights from the known tower geometry (table
   height from depth, 4 cm cubes, 2 mm carrier), TCP 1 cm below the cube's centre so the pads
   sit on the cube's middle.
4. Timing. With a yawed hand every joint-space move converges in 0.6-1.1 s whatever its length
   (0.15-0.6 s at zero yaw), so the END of a move is uncertain by +-0.3 s: 1.8 cm at 0.06 m/s,
   the whole finger-gap margin. What has to be right is the moment the pads reach the cube's
   top, and that is 0.25-0.3 s after the descent COMMAND, independent of how long the descent
   then takes to converge. The alignment shift at the hover is therefore followed by a wait of
   exactly 1.5 s, so the descent start is known in advance; the only error left is the shift's
   own duration jitter times the speed, and when the model says it is more than 1.2 cm the
   shift + wait is repeated (up to 3 times). The cube is aimed 3 mm behind the gap centre at
   pad level; a cube that is early slides against the leading pad and waits there for the
   squeeze.
5. Restack: observe green, park it clear of the path, look away, observe red (its own samples;
   the first pick has anchored it a few cm along the path), intercept red, stack it on the
   parked green (perceived from the look pose), look away. 40-60 s of the 75 s horizon.
   Unstack: observe, park clear of the path, intercept, put down, look away; 18-27 s.

Offline (harness, 30 seeds each, 2026-12-07): restack 28/30 slow, 27/30 fast; unstack 30/30 slow, 27/30 fast.

## Results (2026-12-07)

| | static baseline (existing sweeps) | moving_target_slow (0.03 m/s) | moving_target_fast (0.06 m/s) |
|---|---|---|---|
| **cube_restack** | | | |
| static S3 solver `solver_s3.py` (perceive once, open loop) | 21/30 (`heuristic_singles`) | 0/10 | 0/10 |
| tracking S3 solver `solver_s3_moving.py` | 28/30, 27/30 offline | 28/30 (1 crash) | 25/30 |
| claude-code sonnet, single turn (n=10) | 0/10 (`llm_camera/claude_camera_hi_20260930`) | 2/10 (1 crash) | 0/10 (1 crash) |
| claude-code sonnet, multi-turn | - | not run (no `*_variants_multiturn.yaml` for cube_restack) | - |
| **cube_unstack** | | | |
| static S3 solver `solver_s3.py` | 30/30 | 0/10 | 2/10 |
| tracking S3 solver `solver_s3_moving.py` | 30/30, 27/30 offline | 28/30 | 26/30 |
| claude-code sonnet, single turn (n=10) | 9/10 (`reverse_llm`) | 2/10 | 1/10 (2 crashes) |
| claude-code sonnet, multi-turn (n=10, last saved turn) | 8/10 (`reverse_llm`) | 4/10 | 5/10 |

Static-task numbers are the existing sweeps in `outputs/current` (cube_restack
`heuristic_singles` / `llm_camera`, cube_unstack `cube_unstack` / `reverse_llm`). Dynamic runs:
`outputs/current/cube_restack_moving/` and `outputs/current/cube_unstack_moving/`
(`{heur_moving,heur_static_moving,claude_moving,claude_movingmt}_<task>_20261207_<preset>`).
cube_restack has no `*_variants_multiturn.yaml`, so no multi-turn row for it.

- The static solvers fail the way the lifting one did: the first grasp lands where the stack
  was perceived (restack rewards 0.002-0.018 = nothing lifted). The static unstack solver's
  2/10 at 0.06 m/s are cubes that happened to come back under the hand.
- The tracking solvers' sweep numbers match the offline ones within the noise of the
  non-reproducible pipeline (restack 93% / 83%, unstack 93% / 87%). The one restack crash is
  `perceive_cube` finding no green mask at an observation sample (stack at the far edge of the
  view); the solver now waits and looks again instead of raising, which the unstack sweep
  already ran with.
- Single-turn sonnet reads the prompt (two perceptions for the direction, a lead of
  speed x guessed duration), but guesses the primitive durations, never models the reversal,
  and perceives with the hand over the stack. Its restack successes are stacks that came back
  under the hand. Unstack rewards of 0.5 are green cubes lifted off and dropped or put down
  on the path. Multi-turn recovers about half of the unstack trials (2-3 turns): the green cube
  is still on the stack after a miss, so the model re-perceives and tries again.
- Static reference caveats: the restack static S3 solver's 21/30 is the old `heuristic_singles`
  sweep (the solver was not retuned since); the 0/10 sonnet restack baseline is the camera
  sweep's baseline cell; unstack references are from docs/reverse-tasks.md.

## Known limits / open decisions

- The trial-to-trial pipeline is not bit-reproducible (PyRoKi IK warm start): the same seed
  can succeed in one run and fail in the next; the failures left are a hover that takes 4-5 s
  to converge (a far IK solution) followed by an alignment that runs out of attempts, and
  occasional knocks when the cube is at the edge of the gap at pad level.
- The red cube's path can leave `robot0_robotview` near the far edge of the table (base-frame
  x above about 0.8 m); the solver skips those samples. A placement region shifted towards the
  camera (`object_position_shift`) makes this more frequent.
- The anchoring allowance in unstack's check is per cube taken off and assumes one gripper
  hold per pick; a policy that holds the stack longer (a re-grasp, a hesitation) fails the
  along-path term, which is the intended reading of "leave the red cube where it is" under
  motion but is stricter than the static task.
- Not implemented: timing the squeeze about half a hold before a reversal, which would cancel
  most of the anchoring lag (the carrier goes out and comes back under the anchored cube); the
  env allowance made it unnecessary for the check and the extra waits cost time.
- `distractor_object` + moving: the distractor sits still 5-8 cm from the stack; the park-spot
  search avoids it through the depth occupancy, the carrier sweep avoids it at reset.
