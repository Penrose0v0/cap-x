# cube_unstack: the reverse of cube_stack

Status: implemented 2026-12-06 (environment, prompts, yaml configs, hard-coded S3 solvers,
tests). Meeting action item "リバースタスクの検討": specification and implementation plan.

## Task

| | |
|---|---|
| Initial state | Green cube (4 cm) stacked on the red cube (4 cm), random position and yaw on the table. Same sampler as cube_restack. |
| Goal (prompt) | Take the green cube off the red cube and gently put it down on the table, clear of the red cube, then open the gripper. Leave the red cube where it is. |
| Success | All of: every tower cube rests on the table (centre within 2.8 cm of the table top); no two cubes touch; cube centres at least 5 cm apart; no cube held by the gripper; bottom (red) cube within 3 cm of where it spawned. |
| Reward | 1.0 on success; otherwise 0.5 x the fraction of tower contacts released (upper cube off the cube below it and not held). |
| Horizon | 1500 sim steps, as cube_stack / cube_restack. |

The bottom-cube drift limit rejects "push the whole tower over" solutions. A top cube swept
off sideways can still land flat and pass; requiring a marked target region would close
that, at the cost of a table marker the other cube tasks do not have. Left as an open
decision.

## Presets

Every cube_restack preset carries over unchanged (colour, lighting, robot/object position,
distractor, target_object_swap, language_paraphrase, compound_hard, camera orbits,
action_noise_* / action_bias_*), except restack's own `stack_3_cubes`. New difficulty preset:

- `unstack_3_cubes`: red / green / blue tower (blue on top). Blue and then green have to come
  off. Registered in `DIFFICULTY_PRESETS` as cube_unstack's level-up preset.

Prompt fixes (`variant_prompts.py`): a colour tint switches the prompt to position words
(top / bottom cube; both cubes are the same size, so restack's smaller / larger does not
apply); target_object_swap makes the bottom a cylinder; `unstack_3_cubes` rewrites the goal
for the tower. The three compose in any preset order.

## Files

| Piece | Path |
|---|---|
| Simulator + success check | `capx/envs/simulators/robosuite_cubes_unstack_variants.py` (`UnstackVariants`, subclass of `RestackVariants`) |
| Code env + prompt | `capx/envs/tasks/franka/franka_cube_unstack.py` |
| Configs | `env_configs/cube_unstack/franka_robosuite_cube_unstack_variants.yaml`, `..._variants_multiturn.yaml` |
| Hard-coded S3 solvers | `heuristics/cube_unstack/solver_s3.py` (2 cubes), `solver_s3_hard.py` (3-cube tower) |
| Tests | `tests/test_unstack_env.py` |

Run it like any other task; it is in the sweep scripts' task map but not in the default
`all` list:

```
bash scripts/run_heuristic_sweep_parallel.sh 3 30 8118 cube_unstack heur_unstack singles
bash scripts/run_claude_code_sweep_parallel.sh sonnet 3 10 8112 cube_unstack claude_unstack singles
SWEEP_TASK_CONFIG_SUFFIX=_multiturn bash scripts/run_claude_code_sweep_parallel.sh sonnet 3 10 8112 cube_unstack claude_unstack_mt singles
```

## Baseline

2026-12-06, full sweep pipeline (outputs archived under `outputs/current/cube_unstack/`):

| Run | Success |
|---|---|
| Hard-coded `solver_s3.py`, baseline, n=30 | 30/30 |
| Hard-coded `solver_s3_hard.py`, `unstack_3_cubes`, n=30 | 29/30 |
| claude-code sonnet, single turn, baseline, n=5 (smoke test) | 4/5 |

Offline with ground truth, the solvers also passed 70/70 (2 cubes) and 30/30 (3-cube tower)
seeds. The one hard-solver failure knocked the tower while taking the blue cube off and
pushed the red cube 4.7 cm. The one LLM failure grasped too low and dragged the whole tower
sideways; the bottom-drift rule is what rejects it.

Two solver lessons, both now in `solver_s3.py`: depth misreads the height of tower cubes
(the top cube of the 3-cube tower reads about 3 cm high, the middle one 1-1.5 cm low once
the top is gone), so tower cube heights come from the table plane plus the known 4 cm side;
and a descent whose IK lands on the wrist-flipped branch is re-solved with the 180-degree
twin, since the twisting arm otherwise tumbles the held cube.

## Reverse tasks for the other benchmark tasks (plan)

| Task | Reverse task | What it needs | Effort |
|---|---|---|---|
| cube_stack | cube_unstack (this document) | Done | - |
| cube_restack | Already "unstack, then restack the other way round"; its reverse is itself with the colours swapped | Nothing new | low value |
| nut_assembly | Disassembly: pull the nut off the peg and put it on the table | Spawn the nut on the peg (set its pose at reset); success = nut clear of the peg and resting on the table | medium |
| cube_lifting | Put down: start with the cube in the gripper in the air, set it down gently | A shared "start with an object in hand" reset | medium |
| two_arm_handover | Hand back: arm1 holds the hammer and hands it back to arm0 | The same in-hand reset | medium |
| two_arm_lift | Coordinated put-down of the lifted pot | In-hand reset for both arms at once | high |
| spill_wipe | No physical reverse. Possible stand-ins: spread a "spill" over a marked region, or return the sponge | Needs its own definition | open |

Recommended order: cube_unstack (done), then nut disassembly (object-pose reset only), then
decide whether the shared in-hand reset is worth building, since it unlocks three tasks at
once.
