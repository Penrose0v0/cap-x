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

## Files

| Piece | Path |
|---|---|
| Simulator + success check | `capx/envs/simulators/robosuite_nut_disassembly_variants.py` (`NutDisassemblyVariants`, subclass of `NutAssemblyVariants`) |
| Code env + prompt | `capx/envs/tasks/franka/franka_nut_disassembly.py` |
| Configs | `env_configs/nut_disassembly/franka_robosuite_nut_disassembly_variants.yaml`, `..._variants_multiturn.yaml` |
| Hard-coded S3 solvers | `heuristics/nut_disassembly/solver_s3.py` (square nut), `solver_s3_hard.py` (both_nuts) |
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
