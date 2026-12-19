# nut_disassembly: the reverse of nut_assembly

Status: implemented 2026-12-07 (environment, prompts, yaml configs, hard-coded S3 solvers,
tests). Follows the shape of [cube_unstack](cube-unstack.md).

## Task

| | |
|---|---|
| Initial state | The square nut sits on the square peg, resting on the table around it (nut_assembly's success state). Set at reset: nut centred on the peg, flat, handle pointing towards the robot within +-20 deg; the wrapper's 100 settle steps let it come to rest. |
| Goal (prompt) | Take the brown square nut off the square peg: grasp it, lift it straight up until it is clear above the top of the peg, gently put it down flat on the table at least 15 cm from the peg, open the gripper and move the gripper away. Nothing should be dropped from a height. |
| Success | Every scored nut: (1) off its peg: no contact with either peg, centre >= 10 cm from the peg axis; (2) resting on the table: in contact with the table, centre <= 1.5 cm above the table top (a flat nut sits at 1.0 cm); (3) flat: tilt <= 10 deg; (4) released: not grasped (robosuite `_check_grasp`), touching no robot/gripper geom and not the other nut, gripper site >= 8 cm from the nut centre; (5) never dropped: largest height lost while touching nothing <= 2 cm; (6) never flung: peak horizontal speed while touching no robot geom <= 0.3 m/s. (5) and (6) are tracked at every physics step from the end of reset. Under `distractor_object` the distractor nut must also stay within 3 cm of where it settled. |
| Reward | 1.0 on success; otherwise 0.5 x mean over scored nuts of (stages passed / 3), stages = off the peg; + resting flat on the table; + released with the gripper away. A clean put-down that broke (5), (6) or the distractor rule scores 0.5. |
| Horizon | 1000 control steps, as nut_assembly; 2000 under `both_nuts` (two lift-carry-place cycles; one takes ~500). |

### Thresholds and where they come from

| Threshold | Value | Measurement |
|---|---|---|
| Peg distance | 10 cm | Square ring outer half-side 4.4 cm (corner 6.2 cm), peg half-side 1.6 cm: 10 cm leaves a visible gap whichever way the nut lies. The solver puts it 16.4-17.7 cm away. |
| Resting height | centre <= table + 1.5 cm, plus table contact | A flat nut on the table: 1.00 cm in every run. A nut lying on the other nut or on the peg top is far higher. |
| Tilt | 10 deg | Flat nut: 0.0001 deg. |
| Gripper distance | 8 cm from nut centre | nut_assembly's own success needs r_reach < 0.6, i.e. > 6.9 cm; the handle centre is 5.4 cm out, so 8 cm means the fingers have left the handle. Solver ends at 13.7-14.2 cm. |
| Drop | 2 cm | Solver (40 offline seeds): 0-1.2 cm (release with the nut bottom 5 mm above the table). A nut released from 8 cm above the table: 8 cm. |
| Free horizontal speed | 0.3 m/s | Solver: <= 0.09 m/s. A nut flung at 1 m/s along the table: > 0.9 m/s. |
| Distractor drift | 3 cm | Same as cube_unstack's bottom-cube drift. |

## Presets

Every nut_assembly preset carries over (same `VARIATIONS` table): colour shifts, lighting,
robot_position_shift, distractor_object (the round nut lies on the table and must not be
pushed), target_object_swap (the round nut starts on the round peg), language_paraphrase,
compound_hard, camera orbits, action_noise_* / action_bias_*. Two differ in meaning:

- `object_position_shift`: the nut no longer starts in nut_assembly's drop zone, so the same
  biased offset (bias 0.6/0.6, scale 0.5 of the drop zone) is applied to the peg instead; the
  peg (with the nut on it) moves 0.6-6.3 cm towards +y each reset (`sim.model.body_pos`).
- `both_nuts` (difficulty preset, `DIFFICULTY_PRESETS["nut_disassembly"]`): both nuts start
  on their pegs and both must come off; horizon 2000. As in nut_assembly it does not compose
  with the colour / swap / distractor / position presets.

Prompt fixes (`variant_prompts.py`, `TASK_PROMPT_FIXES["nut_disassembly"]`): colour presets
drop "brown" (nut_assembly's fix); target_object_swap renames nut and peg to round;
`both_nuts` rewrites the Goal line for both nuts.

## moving_all_slow / moving_all_fast (moving pegs, 2026-12-14)

nut_disassembly inherits `moving_all_*` from nut_assembly but not `moving_target_*`. A carrier
under the seated nut would drag it off the peg. Under `moving_all_*` nothing carries the nut
(`_moving_target_object()` is None). Instead:

- Both pegs slide, each on its own straight ~20 cm path at 3 or 6 cm/s, driven the same way
  as in nut_assembly (slide joints on the peg bodies, peg/table contact excluded; see
  nut-assembly-moving.md). The square peg pushes the seated nut along. The ring has about
  6.7 mm of play around the peg, so the nut trails the peg by up to that much and does not
  turn. Measured lag: 7-19 mm.
- Under `distractor_object` the round nut rides on its own carrier. Under `both_nuts` each
  peg pushes its own nut.
- Reset order. NutAssemblyVariants' reset runs first, with the path draw deferred
  (`_seating`). Then the peg slide qpos is zeroed, `_shift_peg` runs, the nut is seated, and
  only then are the paths drawn (`_reset_moving_carriers`), starting from where the pegs
  actually are. A peg carrying a scored nut draws its path with the seated nut's footprint
  (6.5 cm), so the paths keep clear of each other and of the distractor.
- Success check (`nut_status`):
  - With moving pegs, `peg_distance_m` is the distance from the nut to the nearest point of
    either peg's path (`peg_paths()`), and the required distance is
    `MIN_PEG_PATH_DISTANCE_M` = 0.12 instead of 0.10 from the peg. A nut put down 20 cm from
    the peg but on its path would be hit later, so it fails.
  - `nut_status` reports the threshold as `peg_distance_required_m`.
  - The distractor's drift is measured relative to its carrier (`_carrier_offset`).
  - The other terms are unchanged: on the table, flat, released, not dropped or flung.
- Prompt (`_nut_dis_moving_fix`): the square peg "with the brown square nut seated on it, is
  moving: it pushes the nut along and slides …", the standard moving-target advice, "The
  other peg moves the same way along its own path", and "put the nut down at least 15 cm away
  from every point that either peg passes through (each peg's whole 20 cm path)". The
  `both_nuts` Goal gets its own variant.

### Solver `heuristics/nut_disassembly/solver_s3_movingall.py` (model suffix `movingall`)

Physics issue that shapes it: `close_gripper()` holds the arm still for 1.5 s, and the pads
have the handle from about 0.4 s in. The peg is driven kinematically, so while the arm is
held still the peg does not push the clamped ring: it passes through the ring bar. A few mm
are harmless. A few cm leave the ring hooked on the peg, and the lift then tears the nut out
of the pads. Clamping in the middle of a peg leg failed every time.

1. Observation. From the home pose, every 1.5 s:
   - Both pegs: brass square peg via R-B >= 40, steel round peg via R-B <= 20.
   - The seated nut around the square peg (`detect_seated_nut`).
   - This continues until the square peg's triangle-wave model has a reversal in the sampled
     window.
   - `SeatedNutModel` predicts the hole from the peg model plus the measured play
     (backlash): the nut trails the peg along its motion and stays put for the first 2 x
     backlash of peg travel after a reversal.
2. Grasp timed to a reversal (`intercept_at_reversal`):
   - The pads clamp `clamp_lead` before a peg reversal, so the peg crosses the ring's play
     while the arm is held still. The lead splits the remaining overrun evenly between the two
     ring bars: about 0.22 s at 3 cm/s, 0.29 s at 6 cm/s.
   - Reversal choice: hand within 0.78 m of the base first, then a feasible contact plan,
     then within 0.70 m, then earliest. No reversal later than 32 s, so the put-down fits in
     the 50 s horizon.
   - Fine timing at the hover: 1.5 s waits, then wrist-roll dithers (joint 7 out and back,
     no IK, so the `move_duration` model holds), then a descent timed with that model.
   - If the touchdown would be more than 0.45 s late, aim at the next reversal.
3. Tracking lift. Four steps up to 17.5 cm (ring above the peg top). Each step's hand target
   is the peg's predicted position plus the grasp's hand-to-hole offset, so the ring stays
   centred on the moving peg.
4. Put down at the grid spot nearest the hand that is at least 15 cm from every point either
   peg can reach. Each path is reconstructed from that peg's samples: the 20 cm path must
   contain the observed span. Then lower, release and retract.
5. One retry, only before 24 s. Without a nut in hand, the solver stops rather than carry
   air.

Offline results (scratch harness, a fresh env per seed, n=10 per speed, seeds 0-9):

| preset | success | failures |
|---|---|---|
| moving_all_slow | 8/10 | seed 6: the only reachable reversal leaves the grasp spot about 0.71-0.88 m from the base, the hover is late, and the replanned grasps miss. Seed 8: grasp spot 0.73 m out, the pads close on nothing. |
| moving_all_fast | 5/10 | The pads clamp on time, but at 6 cm/s the peg overruns the ring's play by 1-2.5 cm during the 1.1 s clamp. The nut slides about 1 cm along the handle in the pads, and the lift then loses it (tilt 3-4 deg, then it drops back onto the peg). The retries mostly find the nut knocked off the peg or start too late. |

baseline with the same solver (static fallback): 2/2. The static `solver_s3.py` on
moving_all_slow: 0/3.

Open issues:

- The kinematic peg drive passes through a clamped ring rather than pushing it or the arm.
  A force-limited peg actuator would be more physical, but it is a change to
  variant_dynamic's carrier drive.
- Fast is limited by close_gripper's fixed 1.5 s with the arm held still. The API has no
  way to keep tracking while the gripper closes.
- The solver handles only the square nut (no `both_nuts` or `target_object_swap` with
  moving pegs).

## Files

| Piece | Path |
|---|---|
| Simulator + success check | `capx/envs/simulators/robosuite_nut_disassembly_variants.py` (`NutDisassemblyVariants`, subclass of `NutAssemblyVariants`) |
| Code env + prompt | `capx/envs/tasks/franka/franka_nut_disassembly.py` |
| Configs | `env_configs/nut_disassembly/franka_robosuite_nut_disassembly_variants.yaml`, `..._variants_multiturn.yaml` |
| Hard-coded S3 solvers | `heuristics/nut_disassembly/solver_s3.py` (square nut), `solver_s3_hard.py` (both_nuts), `solver_s3_movingall.py` (moving_all_*) |
| Tests | `tests/test_nut_disassembly_env.py` |

Shared-file edits: registrations in `capx/envs/simulators/__init__.py` and
`capx/envs/tasks/__init__.py`, a `TASK_PROMPTS` entry and fix lists in `variant_prompts.py`,
`DIFFICULTY_PRESETS` entry, `TASK_CONFIG_MAP` entry in `scripts/sweep_lib.sh` (not in
`TASK_ORDER`), and a `VARIANTS_ENV_CLS` class attribute on
`FrankaRobosuiteNutAssemblyVariantsLowLevel` (same hook as cube_restack's; nut_assembly
behaviour unchanged).

```
bash scripts/run_heuristic_sweep_parallel.sh 3 30 8119 nut_disassembly heur_nutdis singles
bash scripts/run_heuristic_sweep_parallel.sh 3 30 8119 nut_disassembly heur_nutdis_hard hard_vs_base hard
bash scripts/run_claude_code_sweep_parallel.sh sonnet 3 10 8112 nut_disassembly claude_nutdis singles
```

(For baseline only, pass a TSV `nut_disassembly baseline 30` as TOTAL_TRIALS.)

## Baseline

2026-12-07, full sweep pipeline, outputs archived under `outputs/current/nut_disassembly/`:

| Run | Success |
|---|---|
| Hard-coded `solver_s3.py`, baseline, n=30 (`heur_nutdis_20261207_baseline`) | 30/30 |
| Offline with ground truth, `solver_s3.py`, baseline, seeds 0-39 | 40/40 |
| Hard-coded `solver_s3_hard.py`, both_nuts, n=30 (`heur_nutdishard_20261207_both_nuts`) | 29/30 |
| Offline with ground truth, `solver_s3_hard.py`, both_nuts, seeds 0-3 and 10-49 | 44/44 |

The one both_nuts failure (trial 16) scored 0.5: both nuts ended clean on the table, so the
drop or fling rule rejected one put-down. Its round nut had the handle at ~227 deg (the edge
of the 135-225 deg reset range; the grasp point 0.75 m from the base, near the reach limit),
most likely tipped in the fingers and fell more than 2 cm on release, as in the 2 cm-step
case below.

No LLM run (not in scope for this pass).

## Solver lessons

- Reach. The pegs stand 0.79-0.80 m from the robot base; a top-down grasp at table height
  is reachable only out to ~0.77 m (PyRoki IK misses by 1.1 cm at 0.79 m, 3.3 cm at 0.82 m).
  With the handle pointing sideways or away the fingers landed 1-2 cm short and high, closed
  on the handle's top edge and the nut slid back down the peg. This is why the reset only
  uses handle yaws towards the robot (+-20 deg; round nut +-45 deg); see open decisions.
- `move_to_joints` returns once the joint error is below 0.02 rad, which near the table
  leaves the fingers ~1 cm off. The solver calls `open_gripper()` on the already-open
  gripper (30 steps holding the target) before closing, and `close_gripper()` on the closed
  one before releasing, so the arm settles first.
- Handle direction from the handle tip. Only the outer end of the handle reaches past the
  ring's corners (6.2 cm; tip 7.9 cm): the median of depth points 6.6-9 cm from the peg
  axis gives the handle direction and the grasp point directly. PCA over the whole ring was
  10 deg off when the nut sat a few mm off the peg axis, and the fingers landed on the
  handle; the nut then dragged against the peg and slipped out during the lift.
- Lift in 2.5 cm steps (joint-space moves are near-straight when short; the ring has 6.75 mm
  of clearance around the peg) and approach the release height in 1 cm steps: a 2 cm step
  overshot, touched the ring to the table, tipped the nut ~7 deg in the fingers and it fell
  1 cm on release.

## Open decisions

- Seated yaw is restricted to "handle towards the robot" for reachability (above). A
  sideways handle is only graspable with a tilted approach; allowing it would make the task
  harder for LLM policies in a way that is about arm reach rather than disassembly.
- The nut is placed exactly centred on the peg; it never starts leaning against the peg.
- Still passes: sliding the nut along the table after setting it down, as long as it stays
  below 0.3 m/s while the robot is not touching it (a push with the gripper in contact is not
  limited); putting it down anywhere on the table >= 10 cm away, including near the table
  edge (no target region, as cube_unstack).
- Releasing from up to 2 cm passes. Tightening to ~1.5 cm would still pass the solver
  (max 1.2 cm) but leaves little margin for LLM policies that compute heights from depth.
- Drop/fling tracking starts after reset's settle steps, so the settle itself is never
  counted; every policy action is tracked.
- object_position_shift moving the peg is a reinterpretation; the alternative is a no-op.
