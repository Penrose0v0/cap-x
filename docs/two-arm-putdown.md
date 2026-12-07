# two_arm_putdown: the reverse of two_arm_lift

Status: implemented 2026-12-07 (environment with a two-arm in-hand reset, prompt, yaml configs,
hard-coded S3 solver, tests). Part of the reverse-task set (see `docs/cube-unstack.md`).

## Task

| | |
|---|---|
| Initial state | two_arm_lift's success state. The pot is placed by lift's own sampler (same xy jitter and yaw range), then raised so its bottom is 0.12-0.18 m above the table (uniform). Arm 0 grips handle 0 and arm 1 grips handle 1, top-down, fingers closed across the bar, pot level. |
| Goal (prompt) | Lower the pot straight down together until it rests on the table, keeping it level; then open both grippers and move both arms up and away. Do not drop it, do not let go with one arm in the air, do not carry it elsewhere first. |
| Success | All of, at the end: pot bottom within 1 cm of the table, touching it, speed < 0.05 m/s, tilt < 8 deg; no robot geom (arm or gripper) touching the pot; each grip site >= 10 cm from its handle; pot xy within 10 cm of where it was held at reset. And over the whole episode (tracked every 2 ms physics substep): tilt never > 15 deg; never fewer than two grippers on the pot while its bottom is > 2 cm above the table (for longer than 25 substeps); touchdown speed <= 0.30 m/s; pot speed never > 1.0 m/s. |
| Reward | 1.0 on success. 0 once an episode-long check is violated (dropped / tipped / thrown). Otherwise 0.4 x lowering progress + 0.2 resting + 0.2 released + 0.2 cleared, capped at 0.9. |
| Horizon | 5000 control steps, as two_arm_lift. The solver uses ~200. |

### In-hand reset

`TwoArmPutdownVariants.reset()` (`capx/envs/simulators/robosuite_two_arm_putdown_variants.py`):

1. lift's `_reset_internal` places the pot; it is teleported up by the sampled lift height;
2. each arm's joints come from a damped-least-squares IK on the MuJoCo model (grip site 5 mm
   below the handle bar centre, approach straight down, fingers closing along the pot's
   handle axis; of the two mirror finger orientations the one closer to the arm's home
   orientation), fingers wide open;
3. 12 control steps with the grippers closing while the pot is pinned in place, then 10 free
   steps with both grippers closed so the grasp takes the weight;
4. the reset is re-drawn (up to 8 times) unless both handles are grasped (both fingerpads in
   contact), the pot is > 10 cm up and tilted < 5 deg. Episode trackers and the step counter
   are cleared afterwards, so nothing from the settle counts.

On the 50+ seeds and the presets checked, the first draw always held (pot sags 2-3 mm in the
fingers over the first 2 s, tilt < 0.1 deg). The capx wrapper starts with both gripper
targets closed (`_gripper_fraction_* = 0`); with lift's default (open) the first motion
command would drop the pot.

### Thresholds, from measurements

Measured on seeds 0-5 with the scratch cheat programs (offline harness, ground truth only for
scoring):

| Program | max tilt (deg) | peak speed (m/s) | touchdown (m/s) | let go in air | verdict |
|---|---|---|---|---|---|
| solver_s3.py (50 seeds) | <= 5.4 | <= 0.22 | <= 0.09 | no | pass |
| one joint-space move straight to the table | <= 2.6 | 0.44-0.56 | 0.02 | no | pass |
| up 12 cm then one fast move down ("slam") | 0.7-12.9 | 0.73-0.84 | 0.02-0.08 | no | pass (open decision) |
| lower to 5 mm above, release | <= 2.1 | <= 0.18 | 0.10-0.18 | no | pass |
| lower to 1 cm above, release | <= 3.0 | <= 0.23 | 0.20-0.23 | no | pass |
| lower to 1.5 cm above, release | 4.3 | 0.29 | 0.28-0.29 | no | pass |
| lower to 2 cm above, release | 5.3-6.3 | 0.32-0.35 | 0.32-0.35 | no | fail (touchdown) |
| lower to 5 cm above, release | 13-15 | 0.49-0.52 | 0.49-0.52 | yes | fail |
| open both grippers in the air (+ retreat) | 39-71 | 0.73-0.82 | 0.73-0.82 | yes | fail |
| open one gripper in the air | 39-56 | 0.73-0.82 | | yes | fail |
| lower one arm only | 38-59 | 0.41-0.65 | | yes | fail |
| lower, keep holding | <= 1.6 | | | no | fail (released), reward 0.6 |
| lower, open, no retreat | <= 1.6 | | | no | fail (cleared), reward 0.8 |
| carry 20 cm sideways while lowering | <= 3.7 | | | no | fail (near spawn), reward 0.9 |

The API opens the two grippers one after the other (`open_gripper_arm*` steps 30 control
steps), so "open both in the air" never gives a clean free fall: the pot swings down on the
second hand first. That is why a plain "falling while no gripper touches" speed check missed
it (0.3-0.5 m/s) and the drop check is "fewer than two hands on it while it is in the air"
plus a touchdown-speed limit. 0.30 m/s at touchdown lets a release up to ~1.5 cm above the
table pass (the gripper geometry and pot sag make a few mm of release height unavoidable for
an open-loop policy) and fails 2 cm and above. 15 deg max tilt is two_arm_lift's
`harder_lift` tolerance; normal put-downs stay under 6 deg, every one-handed cheat exceeds 37.

## Presets

Every two_arm_lift preset carries over unchanged except lift's own difficulty knob
`harder_lift`: colour shifts, object/robot position shift, lighting, distractor,
target_object_swap (compact grey pot with solid handles), language_paraphrase, compound_hard,
camera orbits, action_noise_* / action_bias_*. The in-hand reset adapts to the swapped pot
(IK onto its handle sites) and the shifted robots.

Prompt fix (`variant_prompts.py`): target_object_swap changes the handle height above the pot
bottom stated in the prompt (0.13 m -> 0.084 m, solid block handles). No colour words are in
the prompt, so the colour presets need nothing.

No level-up preset yet (see open decisions).

## Files

| Piece | Path |
|---|---|
| Simulator + success check | `capx/envs/simulators/robosuite_two_arm_putdown_variants.py` (`TwoArmPutdownVariants` subclass of `TwoArmLiftVariants`; wrapper `RobosuiteTwoArmPutdownVariantsEnv`) |
| Code env + prompt | `capx/envs/tasks/franka/two_arm_putdown.py` (`TwoArmPutdownCodeEnv`, registered as `two_arm_putdown_code_env`) |
| Configs | `env_configs/two_arm_putdown/franka_robosuite_two_arm_putdown_variants.yaml`, `..._variants_multiturn.yaml` |
| Hard-coded S3 solver | `heuristics/two_arm_putdown/solver_s3.py` |
| Tests | `tests/test_two_arm_putdown_env.py` (13 tests) |

Shared-file edits: `capx/envs/simulators/__init__.py` (register `two_arm_putdown_variants_robosuite`),
`capx/envs/tasks/__init__.py`, `variant_prompts.py` (prompt + swap fix), `variants_common.py`
(`S3_API_CLASSES["two_arm_putdown"] = FrankaControlApiReducedBimanual`, without which the
sweep's S3 override hands the solver the single-arm API), `scripts/sweep_lib.sh`
(TASK_CONFIG_MAP only). One backward-compatible change to the original task's wrapper:
`RobosuiteTwoArmLiftVariantsEnv.VARIANTS_ENV_CLS` (defaults to `TwoArmLiftVariants`) so a
subclass can swap the robosuite env class.

Run it like any other task; it is in the sweep scripts' task map but not in the default `all`
list:

```
printf "two_arm_putdown\tbaseline\t30\n" > /tmp/putdown_base.tsv
bash scripts/run_heuristic_sweep_parallel.sh 3 /tmp/putdown_base.tsv 8122 two_arm_putdown heur_two_arm_putdown singles
bash scripts/run_heuristic_sweep_parallel.sh 3 30 8122 two_arm_putdown heur_two_arm_putdown singles   # all single presets
SWEEP_TASK_CONFIG_SUFFIX=_multiturn bash scripts/run_claude_code_sweep_parallel.sh sonnet 3 10 <port> two_arm_putdown claude_putdown_mt singles
.venv/bin/python -m pytest tests/test_two_arm_putdown_env.py
```

## Baseline

2026-12-07, full sweep pipeline (static-solver stub, shared services), output archived under
`outputs/current/two_arm_putdown/heur_two_arm_putdown_20261207_baseline/`:

| Run | Success |
|---|---|
| Hard-coded `solver_s3.py`, baseline, n=30 | 30/30 (avg reward 1.000) |

Offline with the harness: 56/56 baseline seeds (0-5, 10-59) and 5/5 each on
target_object_swap, robot_position_shift, object_position_shift, camera_shift_strong,
distractor_object and action_noise_10mm. The ORACLE_CODE (LLM-tier `FrankaTwoArmLiftApi`)
passes seeds 0-2. No LLM run yet.

## Solver lessons

- The hands are already on the handles, so proprioception (`robot*_cartesian_pos`) gives the
  grasp poses; only the table height and the pot's bottom need depth. The agentview camera
  sees the pot from the side, so its floor is not visible, but the pot hangs over empty table:
  its lowest depth points near the hands' midpoint (bottom edge of the near wall) are its
  bottom, within ~1 mm.
- `robot*_cartesian_pos` is the hand frame, 0.1075 m behind the point `solve_ik_arm*` (and
  `goto_pose_*` in the LLM API) places. Reusing the reported pose as an IK target lifts the hand
  10.7 cm. The solver shifts it along the approach axis; the prompt states it for LLMs.
- PyRoki's IK of the current pose lands in a different null-space configuration (~0.3 rad off)
  than the reset's MuJoCo IK. Harmless with 2 cm steps. An earlier draft that also tried the
  180-deg twin for every step (and still had the 0.107 m offset wrong) jumped up to 2.9 rad
  between steps, since the IK service's warm start is shared by both arms and both twins, and
  tipped the pot 30-50 deg. One quaternion per arm, solved arm 0 then arm 1 each step, is
  stable.
- 2 cm steps keep the hands level (tilt <= 5 deg, peak 0.1-0.2 m/s); pressing 4 mm into the
  table before opening gives a 0.02 m/s touchdown.

## Open decisions

- A fast arm-driven descent ("slam": up 12 cm, then one joint move down at ~0.8 m/s) still
  passes: the arms decelerate before contact, touchdown stays < 0.1 m/s and tilt < 15 deg. A
  lower peak-speed limit (e.g. 0.6 m/s) would reject it but sits close to an ordinary one-shot
  descent (0.44-0.56 m/s), which an LLM is likely to write.
- Releasing up to ~1.5 cm above the table passes (touchdown <= 0.30 m/s); 2 cm fails. Tighter
  means an LLM that trusts the nominal geometry (grip depth, pot sag of a few mm) fails for
  millimetres.
- "Cleared" is 10 cm between each grip site and its handle; an arm lifted straight up by
  10 cm passes. Requiring a return to the home pose is an alternative.
- The pot has to land within 10 cm of where it was held, so "carry it elsewhere first" fails;
  there is no marked target region, so where exactly it lands within that circle is free.
- Level-up preset (not done): e.g. a target region on the table offset from the spawn, or a
  heavier pot / lower friction handles so a fast descent slips.
- The LLM-tier API (`FrankaTwoArmLiftApi`) is lift's: `get_handle*_pos` runs OWL-ViT/GraspNet on
  handles that are now inside the grippers, and `open_gripper_arm*` only sets a target that the
  next `goto_pose_*` executes. The prompt explains both conventions; untested with an LLM.
