# two_arm_handback: the reverse of two_arm_handover

Status: implemented 2026-12-07 (environment, prompts, yaml configs, hard-coded S3 solver,
tests). Part of the reverse-task set (docs/cube-unstack.md has the plan,
docs/reverse-tasks-brief.md the shared brief).

## Task

| | |
|---|---|
| Initial state | The handover's end state: Arm 1 holds the hammer by its handle in the air between the arms (gripper down, closing across the handle, hammer along X, head toward Arm 0), handle centre ~0.29-0.32 m above the table; Arm 0 at home, open. Randomised: Arm 1's hold point x 0.92 +- 0.015, y = -0.6 x the hammer's sampled table x (+-0.06), z 0.18-0.21 (robot0 frame), hand yaw +-0.08 rad, grip point 4.5-7.5 cm past the handle centre (at least 3 cm inside the tip), hammer pitch in the fingers +-0.06 rad; hammer size as upstream (handle 0.15-0.25 m). |
| Goal (prompt) | Arm 0 grasps the handle (not the head) while Arm 1 still holds it, Arm 1 opens and moves away, Arm 0 puts the hammer down gently on the table, opens and moves clear. Take-back at least 0.10 m above the table; no dropping or throwing. |
| Success | All of: (1) **mutual** seen: at some control step Arm 0 grasped the *handle* (both fingers, pad or finger body, touching a handle geom; the head does not count) while Arm 1 grasped the handle the same way, hammer above the handover height threshold (0.10 m; 0.16 m under `harder_handover`); (2) **solo** seen after that: Arm 0 grasping the handle while no Arm 1 geom touches the hammer, still above the threshold; (3) no drop: the hammer never moved faster than 0.75 m/s while no robot geom had touched it for 0.02 s, and never touched nothing at all for more than 0.05 s; (4) now resting on the table: touching `table_collision`, handle centre <= 0.07 m above the table top, handle tilt <= 0.45 rad, speed <= 0.05 m/s; (5) no geom of either robot touches it; (6) both grip sites >= 0.08 m from the handle centre, the handle tip and the head. |
| Reward | 1.0 on success; otherwise 0.25 x [mutual] + 0.25 x [solo], plus 0.25 when the hammer is also resting on the table released, without a drop (i.e. only (6) is missing). |
| Horizon | 5000 sim steps (two_arm_handover's `max_steps`). |

Grasp and contact checks run every control step (`_post_action`); the drop guards run every
physics substep (`_pre_action`, after `mj_step1`, so contacts and velocities are current),
using MuJoCo's contact arrays directly (no per-substep Python contact loops).

### Thresholds and the measurements behind them

- Resting pose: after the forward task's own reset settles (seeds 0-3) the hammer lies with
  the handle centre 0.034-0.044 m above the table and 0.17-0.28 rad of tilt (the head props
  one end up). The solver's put-downs end at 0.032-0.045 m and 0.17-0.33 rad. Limits 0.07 m and
  0.45 rad leave room for a hammer lying on its other side; a hammer standing on its head is
  ~1.5 rad.
- Drop guards: a put-down that is released with the head on the table pivots onto its
  resting pose with the handle centre at up to ~0.35 m/s (0.05-0.53 m/s over 12 solver seeds;
  the hammer stays in contact with the table, longest airborne 0-0.016 s). Free fall reaches
  0.63 m/s after 2 cm, 0.77 m/s after 3 cm, 0.99 m/s after 5 cm; 0.05 s of free fall is a
  1.2 cm drop.
  Measured with the env's own guards (hammer settled on the table, lifted by h and released,
  seeds 0 and 1 agree within 0.01 m/s): h = 0.5 cm -> 0.29 m/s, 0.030 s airborne (passes);
  1 cm -> 0.43 m/s, 0.044 s (passes); 2 cm -> 0.63 m/s, 0.064 s (**drop**); 3 cm -> 0.76 m/s,
  0.078 s; 5 cm -> 0.98 m/s, 0.10 s; 10 cm -> 1.39 m/s, 0.14 s. Over 96 solver put-downs the
  unheld peak was at most 0.57 m/s and the longest airborne stretch 0.016 s. So a flat drop
  from 1.5 cm or more fails on the airborne guard, and a throw or a hammer flicked off the
  table fails on both.
- Grip-site clearance 0.08 m: the solver's retreat ends at 0.16-0.17 m; an open hand resting
  next to the hammer is at 0.04-0.06 m.

### In-hand reset

After the upstream reset (which samples the hammer, its size, distractors and the
object-position preset on the table), Arm 1's joints are solved with damped least-squares IK
on the MuJoCo model for the sampled hold pose, the hammer is put between its fingers with the
fingers at the handle radius, and both arms hold for 20 control steps while Arm 1's gripper
squeezes. A sample is accepted when the settled state is an Arm 1 handle grasp with Arm 0 not
touching, the hammer > threshold + 0.05 m above the table and still (< 0.05 m/s); otherwise it
is redrawn (up to 8 times; no redraw needed in any measured seed). The wrapper starts Arm 1's
gripper target closed, so the first API command does not open it.

One physics change, local to this task: the hammer handle gets MuJoCo `condim 4` and
torsional friction 0.5. Upstream it is condim 3 (no torsional friction), and a pinch grasp's
closing axis is exactly the axis gravity twists a horizontally held hammer about: the head
swung down in Arm 1's fingers from 0.16 to 1.1 rad tilt within 18 s. With condim 4 and the
finger pads' own torsional friction (0.05) the creep only halved (soft contacts); 0.5 on the
handle holds it (0.07 -> 0.09 rad in 16 s on the longest handle). The forward task has the same
slip, but its episode ends right after the handover.

## Presets

Every two_arm_handover preset carries over unchanged (colour, lighting, robot/object
position, distractor, target_object_swap (mallet), language_paraphrase, compound_hard, camera
orbits, action_noise_* / action_bias_*), including `harder_handover`, which here raises the
take-back height bar from 0.10 to 0.16 m (the hammer starts ~0.3 m above the table, so it is
not a real level-up for this task; no dedicated difficulty preset yet).
`object_position_shift` acts through the hammer's table sample, which sets Arm 1's hold y.
Distractors stay on the table, clear of the put-down area.

Prompt fixes (`variant_prompts.py`): target_object_swap renames hammer -> mallet (same fix as
two_arm_handover); harder_handover changes "at least 0.10 m above the table" to 0.16 m.

## Files

| Piece | Path |
|---|---|
| Simulator + success check | `capx/envs/simulators/robosuite_handback_variants.py` (`TwoArmHandbackVariants`, subclass of `TwoArmHandoverVariants`; wrapper `RobosuiteHandbackVariantsEnv`) |
| Wrapper hook (shared) | `RobosuiteHandoverVariantsEnv.VARIANTS_ENV_CLS` in `robosuite_handover_variants.py` (default unchanged) |
| Code env + prompt | `capx/envs/tasks/franka/two_arm_handback.py` (privileged oracle code included) |
| Configs | `env_configs/two_arm_handback/two_arm_handback_variants.yaml`, `..._variants_multiturn.yaml` |
| Hard-coded S3 solver | `heuristics/two_arm_handback/solver_s3.py` |
| Tests | `tests/test_two_arm_handback_env.py` |

Registered as low-level `two_arm_handback_variants_robosuite` and code env
`two_arm_handback_code_env`; S3 API `FrankaHandoverApiReduced` (`S3_API_CLASSES`). Run it like
any other task; it is in the sweep scripts' task map but not in the default `all` list:

```
printf "two_arm_handback\tbaseline\t30\n" > /tmp/handback_baseline.tsv
bash scripts/run_heuristic_sweep_parallel.sh 3 /tmp/handback_baseline.tsv 8121 two_arm_handback heur_handback
bash scripts/run_heuristic_sweep_parallel.sh 3 30 8121 two_arm_handback heur_handback singles
bash scripts/run_claude_code_sweep_parallel.sh sonnet 3 10 8112 two_arm_handback claude_handback singles
SWEEP_TASK_CONFIG_SUFFIX=_multiturn bash scripts/run_claude_code_sweep_parallel.sh sonnet 3 10 8112 two_arm_handback claude_handback_mt singles
```

## Baseline

2026-12-07, full sweep pipeline (static-solver stub on port 8121, shared services, `run_batch`),
archived under `outputs/current/two_arm_handback/heur_handback_20261207_baseline/`:

| Run | Success |
|---|---|
| Hard-coded `solver_s3.py`, baseline, n=30 | 30/30 (average reward 1.000) |

Offline with ground-truth status (unseeded-style seeds 100-147 and 200-247 through the real
reduced API and perception services): 45/48 on the first solver version, 47/48 on the second
(the one failure was the grasp-check flicker described under open decisions; it passes with
the final check). Spot checks of other presets with the same solver, 4 seeds each:
distractor_object, object_position_shift, robot_position_shift, compound_hard 4/4;
target_object_swap (mallet) 2/4: the mallet's thick cylinder handle sits higher in Arm 0's
fingers, the put-down pushed it toward the table's far edge and the retreating hand flicked it
off (caught as a drop). Not tuned; the sweep only covers baseline.

## Solver (heuristics/two_arm_handback/solver_s3.py)

Perception only (OWL-ViT + SAM2 hammer mask on agentview, depth, and Arm 1's reported hand
pose; no ground truth): the head end is the hammer's lowest-x end, the handle axis is Arm 1's
grip line, the visible handle top gives the radius, and the table top is the dominant depth
plane in front of Arm 0. Arm 0 rises on its own side, flies over the handle, descends on it
8.5 cm past the head end (at most 9 cm short of Arm 1's fingers), closes; Arm 1 opens, rises
12 cm and backs off; Arm 0 lifts, carries to the table, turns the hammer 90 degrees so it lies
along the table, lowers until the head is just above the table, opens and rises 20 cm.

Lessons:

- A direct joint move from Arm 0's home to the hover sweeps its fingers through the hammer
  head (knocked the hammer in Arm 1's hand); rise on Arm 0's own side first.
- Grasping 7 cm past the head end lets the open palm catch the head's claw/face on release:
  on the shortest handles the retreat lifted the hammer and dropped it (caught by the
  airborne guard). 8.5 cm, capped by a 9 cm gap to Arm 1's fingers.
- Right above the table centre, the down-facing hand near the table is at the edge of Arm 0's
  wrist range: PyRoki returned the wrist-flipped branch (margin -1) for the final descent and
  the wrist swing shook the hammer in the fingers. Placing 6 cm past the centre (still 9 cm
  from the far edge) keeps margin >= 0.5.
- The fingertip centre ends ~8 mm above the commanded TCP point, and depth reads the handle
  top a few mm high: aiming at the vision axis left the pads over the handle's top edge and
  Arm 0 never grasped (the hammer fell when Arm 1 opened). The take height now averages the
  vision axis with Arm 1's grip line (1.1 cm above the axis) and aims 6 mm below.
- Arm 1 moves away with its current hand orientation, so its wrist never turns next to the
  hammer.

## Open decisions

- What still passes: the hammer can end anywhere on the table in any resting pose (no target
  region, no required orientation), and Arm 0 may hold the handle anywhere (including right
  next to Arm 1's fingers). A hammer slid along the table at < 0.75 m/s after being put down
  passes.
- The drop guards are tuned against the natural pivot of a put-down (up to ~0.57 m/s): a flat
  release up to ~1.5 cm above the table, or one with the head already touching, passes.
  Tightening needs a lower speed bar (rejects some honest put-downs) or a requirement that
  the hammer touches the table before Arm 0 opens.
- "Grasp" for the handover stages is both fingers (pad or finger body) on the handle, not
  upstream's both-pads `_check_grasp`: Arm 1's firm grip sometimes rests on one pad and the
  other finger's body, which made the stricter check flicker off mid-handover (one solver
  seed failed on it before the change).
- `harder_handover` is inherited but is not a real difficulty step here; a level-up preset
  (e.g. a marked target zone on the table, or Arm 1 holding the hammer head-first so Arm 0
  must turn it) is not built.
- The handle's torsional friction (0.5) is a task-local physics change; the forward task keeps
  upstream physics.
