# Reverse tasks

Each benchmark task has a reverse task that starts from the original task's goal state.
All of them are opt-in in the sweep scripts (in `TASK_CONFIG_MAP`, not in `TASK_ORDER`), keep
every preset of the original task (colour, lighting, positions, distractor, camera, paraphrase,
action noise / bias), and score with a success check built to reject the lazy solutions
(drops, throws, pushes, still holding, knocked-over neighbours).

| Original | Reverse | Start | Goal | Level-up preset | Doc |
|---|---|---|---|---|---|
| cube_stack | `cube_unstack` | green cube on the red cube | take green off, put it down on the table apart, leave red | `unstack_3_cubes` | cube-unstack.md |
| cube_lifting | `cube_putdown` | red cube held in the gripper in the air | set it down gently, release, move away | `putdown_target_zone` | cube-putdown.md |
| nut_assembly | `nut_disassembly` | nut seated on its peg | lift it off, put it flat on the table clear of the peg | `both_nuts` | nut-disassembly.md |
| spill_wipe | `spill_spread` | clean table with a marked region | press the sponge over the whole region (contact deposits the stain) | - | spill-spread.md |
| two_arm_handover | `two_arm_handback` | arm 1 holds the hammer in the air | arm 0 takes it back, arm 1 lets go, arm 0 puts it on the table | - | two-arm-handback.md |
| two_arm_lift | `two_arm_putdown` | both arms hold the pot in the air | lower it level onto the table, release, move away | - | two-arm-putdown.md |

cube_restack has no separate reverse task: its start (green on red) and goal (red on green)
mirror each other, so the reverse is the same task with the two colours swapped.

The in-hand starts (cube_putdown, two_arm_handback, two_arm_putdown) all pose the arm(s) with
damped-least-squares IK on the MuJoCo site Jacobian, close the gripper(s) on the object, settle,
and redraw the start unless the grasp holds. cube_putdown's version is the reusable
`capx/envs/simulators/in_hand_reset.py`; the two-arm tasks have their own copies in their env
files. Each original variants wrapper gained a `VARIANTS_ENV_CLS` class attribute so the
reverse wrapper can swap in its own robosuite env; the original tasks are unchanged.

## Hard-coded baseline (S3 solvers, real sweep, n=30, 2026-12-07)

| Task | Baseline | Level-up preset (`solver_s3_hard.py`) |
|---|---|---|
| cube_unstack | 30/30 | 29/30 |
| cube_putdown | 30/30 | 30/30 |
| nut_disassembly | 30/30 | 29/30 |
| spill_spread | 30/30 | - |
| two_arm_handback | 30/30 | - |
| two_arm_putdown | 30/30 | - |

Outputs: `outputs/current/<task>/`. Thresholds, cheat measurements and open decisions are in
each task's doc.

## LLM baseline (claude-code sonnet, n=10, 2026-12-07)

| Task | Single turn | Multi-turn | Multi-turn failures that are a protocol slip |
|---|---|---|---|
| cube_unstack | 9/10 | 8/10 | 0 |
| cube_putdown | 10/10 | 9/10 | 1 |
| nut_disassembly | 0/10 | 0/10 | 1 |
| spill_spread | 4/10 | 1/10 | 1 |
| two_arm_handback | 0/10 | 1/10 | 2 |
| two_arm_putdown | 10/10 | 6/10 | 4 |

Outputs: `outputs/current/reverse_llm/`. Multi-turn counts use each trial's last saved turn.

- nut_disassembly and two_arm_handback are 0/10 single turn, as their forward tasks are with the
  same model (nut_assembly and two_arm_handover both 0/10 in the llm_camera baseline). In
  nut_disassembly, 6 of 10 trials got a grasp sample on the round peg next to the nut; in
  two_arm_handback the hammer is dropped during the exchange.
- Protocol slip: the model answers the multi-turn decision prompt with bare code instead of
  "REGENERATE" plus code. `_parse_multi_turn_decision` (capx/utils/launch_utils.py) reads any
  reply without "REGENERATE" as FINISH, so the code never runs. It did not happen in the 100
  forward-task multi-turn trials of the noise sweep; on the reverse tasks the model tends to
  probe poses in turn 1 and act in turn 2, which is where it hits this. Not fixed: changing the
  parser changes every task's multi-turn numbers.
