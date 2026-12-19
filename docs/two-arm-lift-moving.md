# two_arm_lift with a moving pot (`moving_target_slow` / `moving_target_fast`)

Status: implemented 2026-12-07 (presets on two_arm_lift, env wiring, tests, hard-coded S3
tracking solver, sweeps). Second task on the dynamic-task mechanism of
`capx/envs/simulators/variant_dynamic.py` (`MovingTargetMixin`, after LIBERO-Dynamic); the
cube_lifting write-up `docs/cube-lifting-moving.md` has the mechanism, this one the
bimanual specifics.

## Task

| | |
|---|---|
| Scene | two_arm_lift (TwoArmLiftVariants, `robosuite_two_arm_lift_variants.py`): the PotWithHandles pot slides across the table between the two opposed Panda arms while they act. |
| Motion | Straight line through the pot's sampled start spot, random direction and start phase per episode (seeded), constant speed, back and forth over a 20 cm span. `moving_target_slow` 0.03 m/s, `moving_target_fast` 0.06 m/s. The pot never stops and does not yaw (measured yaw drift 0.00 deg over 8 s at both speeds, slip under 1 mm). |
| Goal (prompt) | two_arm_lift's Goal line plus the moving-object sentence ("The pot is moving ... roughly 3 (6) cm per second ... aim the grasp at where it will be"): `variant_prompts.resolve_prompt("two_arm_lift", "moving_target_slow")`. |
| Success | Unchanged: pot bottom more than 0.10 m above the table (`harder_lift` still composes). The check has no tilt term, see the caveats. |
| Horizon | 5000 control steps as two_arm_lift. |

Env wiring (`robosuite_two_arm_lift_variants.py`): `TwoArmLiftVariants(MovingTargetMixin,
VariantMixin, TwoArmLift)`, `MOVING_TARGET_ATTR = "pot"`, the carrier installed at the end
of `_load_model` (after a pot-config swap), `VARIATIONS.update(MOVING_TARGET_PRESETS)`, a
distractor cylinder kept `0.02 + pot.horizontal_radius` away from the swept path, and the
wrapper's `get_observation` refreshing stale images (a no-op in practice: the bimanual
wrapper steps robosuite without `skip_render_images`, so its images are current). The
pot is a CompositeObject; every contact geom (walls, bottom, handle bars) gets the carrier
bit, so the slab under the bottom plate drags the whole pot. two_arm_putdown filters the
presets out (`is_moving_target_preset`): its pot starts in both hands. Tests:
`tests/test_two_arm_lift_moving.py`.

## Why it is hard

The static solver perceives once (close-up reset camera) and runs blocking moves; at
3 cm/s the pot has left the finger gaps before the hands arrive. The capture geometry is
tighter than the cube's: each handle is a 9 x 9 cm wire loop and the fingers close across
its outer bar, so the inner finger must land inside the loop (+-2 cm along the pot's axis,
+-2.4 cm across), and BOTH hands must do it at the same moment, because a pot held by one
clamped bar while the carrier keeps dragging its bottom tips about that bar (measured end
states: 70 deg, hanging from arm 0) and swings the other bar out of its finger gap.

Three measured facts shaped the solver (all in the scratch harness, ground truth from the
carrier):

- Perception after the first step comes from the wrapper's far video camera (world
  (1.5, 0, 2.5)); the close-up agentview only serves the reset frame. From the far camera
  the floor and both arms are in the depth image, the static solver's "lower half of the
  points is the table" fails, and an arm at home hides part of a handle in some frames.
- A blocking descent is an exponential approach: from 6 cm above the bar the fingertips
  pass the bar's top after 0.5 s and the move converges 0.5 s later. During that half
  second the fingers are beside a bar that moves 1.5-3 cm, a finger meets a side bar, and
  the move often runs to its 5 s cap while the pot is pushed off its line.
- The API's IK is warm-started from its last answer whichever arm it belonged to and
  carries a velocity cost towards it; for the grasp pose it sometimes answered a
  configuration 1.7-2.9 rad away from the hover 6 cm above (a 5 s swing of the arm
  through the pot).

## Hard-coded S3 solver (`heuristics/two_arm_lift/solver_s3_moving.py`, model `heuristic/two_arm_lift_moving`)

1. Perceive (`perceive_pot_far`): table = densest 1 cm z-band; pot centre from the body
   points in the handle-height band, refined from the handles' outer edges; the pot axis
   from the line through the two outer bars' midpoints on the first frame that shows both
   (0.9 deg mean error on the close-up frame) and kept for every later frame (the pot does
   not yaw; with one handle hidden the eigenvector of the remaining loop is its bar). A
   frame with one handle hidden places the centre from the visible outer bar.
2. Observe: one wait (`open_gripper_arm0()` on an open gripper, 1.5 s) so the far camera
   serves, then common.py's `observe_motion` every 1.5 s until a reversal lies inside the
   window (7-12 samples); triangle-wave `MotionModel` with the prompted 10 cm amplitude.
   The close-up reset frame anchors the line laterally.
3. Intercept both handles at once: hover 6 cm above the predicted bars (1.4 s), re-aim
   from the hover (0.5 s), then a step-limited descent: IK for a point 3 cm below each
   bar, the wrapper's `move_to_joints_blocking_both(..., max_steps=9)` (0.45 s) stops the
   hands with the fingertips ~1 cm below the bar centre and the pads centred on it, and
   the bar is aimed at where it is 0.35 s into that descent. Both grippers close in the
   same 30 steps (the wrapper's target for arm 1 is set, then `close_gripper_arm0`), lift
   20 cm. IK per move: the pose and its 180-deg twin, each solved with the API's warm
   start set to the arm's current joints, the closer answer kept.

Two of these steps use the wrapper beyond the bimanual S3 API (`env.get_current_time_s()`
as the cube solver does, plus `env._set_gripper_arm1`, `env.move_to_joints_blocking_both(max_steps=)`
and the API object's `cfg`): the API has no simultaneous close, no step-limited move and
no IK seed, and each was measured to be necessary. The blocking fallbacks are in the code.

Offline (harness, 10 episodes per speed, re-seeded per episode): slow 8/10 `task_completed`
(2 two-handed, reward 1.0), fast 8/10 (3 two-handed); the sweep below did better on the
two-handed count (its episodes are not re-seeded, so the arms' reset pose and the
occlusion of the handles differ).

## Results (2026-12-07)

| two_arm_lift | static baseline | moving_target_slow (0.03 m/s) | moving_target_fast (0.06 m/s) |
|---|---|---|---|
| static S3 solver `solver_s3.py` (perceive once, open loop), `task_completed` (n=10) | 100% (30/30) | 2/10 | 4/10 |
| tracking S3 solver `solver_s3_moving.py`, `task_completed` (n=30) | - | 29/30 | 24/30 |
| tracking S3 solver, two-handed lift (reward 1.0) (n=30) | - | 13/30 | 14/30 |
| claude-code sonnet, single turn, `task_completed` (n=10) | 10% (2/20, 10 crashes) | 1/10 (a one-handed hang, reward 0) | 0/10 (2 crashes) |
| claude-code sonnet, multi-turn | - | not run (no `*_variants_multiturn.yaml` for two_arm_lift) | - |

Static baseline numbers are the existing sweeps in `outputs/current` (`heuristic_singles`,
`llm_camera` for the sonnet high-level-API baseline). Dynamic runs:
`outputs/current/two_arm_lift_moving/{heur_moving,heur_static_moving,claude_moving}_two_arm_lift_20261207_*`.
The static solver's moving-pot successes are pots that happened to come back to where they
were seen (one leg of the triangle wave is 6.7 s at 3 cm/s, 3.3 s at 6 cm/s). Count the
heuristic runs with `--runs`: pooled over the directory the summarizer mixes the two solvers.

Single-turn sonnet (high-level API, `get_handle0_pos` / `goto_pose_both`) does what the prompt
says, two observations around a motion for a velocity, a lead for the next move, but it
guesses the durations, the sideways grasp the task prompt recommends gives the loop no cage,
and one miss is final; the trials end with reward 0.00-0.10 (hands near the handles, nothing
lifted).

## Caveats / open points

- `task_completed` counts a pot hanging from one hand: upstream's `_check_success` only
  tests the pot bottom's height (no tilt term; only the shaped reward has one), and a pot
  hanging from one clamped bar at ~70 deg has its centre site high enough. The "clean"
  rows above require both grippers on their bars and reward 1.0; the benchmark's own
  metric is the first row.
- The lateral aim error (1-2 cm: axis 2-6 deg from the oblique close-up frame in some
  episodes, far-camera centre bias ~1 cm) is the dominant residual; a finger meeting a side
  bar during the 0.2 s touchdown window is what separates a clean lift from a one-handed
  hang. A wrist camera or a less oblique scene camera would remove most of it.
- Two of ten offline episodes (seeds 2 and 8) have unusable motion fits (residual 45-80 mm)
  from frames where an arm at home hides most of one handle; moving the arms out of the
  camera's view before observing was not tried.
- Episode reproducibility: robosuite's placement rng is seeded once at env construction
  and the robots' init-joint noise draws from numpy's global rng, so the same seed is a
  different episode depending on its position in a run; the harness re-seeds both.
- Multi-turn: `env_configs/two_arm_lift/` has no `*_variants_multiturn.yaml`, so no
  multi-turn sweep was run.
