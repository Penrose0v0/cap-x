"""Fixes the prompt/scene text conflicts documented in variants_common.py's module docstring.

Each affected task's real instruction text lives as a `PROMPT` class-attribute string on its
HIGH-level wrapper (capx/envs/tasks/franka/*.py) -- NOT on the low-level `*_variants.py` classes,
whose own CANONICAL_PROMPT/paraphrase-pool machinery is disconnected from what the model actually
sees (see the language_paraphrase note in variants_common.py's module docstring). That high-level
PROMPT is only overridable via `cfg.prompt` in a task's env_configs/*.yaml, which is unset by
default:

    # capx/envs/tasks/base.py:106-110
    # Prompt priority: YAML config (cfg.prompt) overrides the class attribute (self.prompt).
    self._task_prompt = cfg.prompt if cfg.prompt is not None else self.prompt

So the fix here is entirely additive and yaml-level: for each task with a known conflict, this
module defines a small set of word-level (find, replace) substitutions per conflicting preset.
`resolve_prompt(task, variation)` composes the right combination for a given `variation` (single
name or list, matching resolve_variation_config()'s signature); whoever builds a per-variant yaml
(a static env_configs/*.yaml default, or a sweep script's yaml-patching step) is expected to set
the result as `env.cfg.prompt`. No change to capx/envs/tasks/base.py or any *_variants.py file's
construction/reward logic -- this is a pure lookup table plus string substitution.

Two_arm_lift has no entry here: its prompt never names a color or handle shape (see
robosuite_two_arm_lift_variants.py's own note), so there's nothing to fix.

Fix-list design notes (why plain ordered find/replace, not a general templating engine):

- cube_stack: color_tint applies the SAME tint to both cubes, so a corrected description
  can't lean on color to tell them apart -- it switches to a SIZE-based description
  ("smaller"/"larger") instead, which stays true regardless of color_tint OR
  target_object_swap (cubeA's default half-size 0.02 stays smaller than cubeB's 0.025 even as
  the swapped cylinder, radius 0.021). Every color/shape-conflicting preset uses the same base
  color-fix, with target_object_swap layering an extra shape-word fix on top.
- cube_restack: its two cubes are the SAME size (both half-size 0.02), so size words would be
  false (an earlier version used them; SAM3 then returned the same cube for both). It uses the
  cubes' starting positions instead ("bottom cube"/"top cube"), as cube_unstack does.
- cube_lifting: single object, no disambiguation need -- color fix just drops the (now wrong)
  color adjective; shape fix swaps the now-wrong "cube" for a generic "object".
- nut_assembly: color_tint only affects the active nut, so "brown" (the peg's own
  "square peg" wording is untouched) is what needs dropping under color_tint;
  target_object_swap needs both "brown" and "square" fixed -- the round nut isn't brown by
  default either (round-nut.xml uses a steel/grey texture vs. square-nut.xml's brass texture),
  not just a target_object_swap + color_shift combination issue. This text appears 5 times in
  the base prompt, including as the literal vision-grounding query strings the model is told to
  pass to get_object_pose/sample_grasp_pose (e.g. "extruded handle of the brown square nut"),
  so a stale word here isn't just a readability nit -- it's the actual text sent to SAM3/
  OWL-ViT's open-vocabulary grounding.
- spill_wipe: the prompt is colour-neutral (the target is 'dirt'; "brown spill" went stale
  under tints, and dropping "brown" left bare "spill", for which SAM3 segments the floor), so
  its colour presets apply an empty fix list: resolve_prompt still returns the full prompt,
  which overwrites any stale prompt baked into a yaml.
- two_arm_handover: no color word at all in the prompt, so no color-related fix. The swap
  target's own docstring (robosuite_handover_variants.py) says the kwargs are chosen to "look
  like a visually-distinct tool (e.g. a mallet)" -- "mallet" is used here as the corrected noun
  (rather than a generic "tool") since that's literally the intended appearance, and it appears
  6 times across the Goal line and the Environment-details section, all fixed by one global
  substitution.

Fix lists are intentionally written to be safe in any order / any subset (including a
combination via resolve_variation_config()'s list support): each substitution's `find` text
matches either the pristine base prompt or an already-partially-fixed one, so applying an
inactive preset's fixes, or applying two together in either order, is idempotent rather than
double-transforming or silently missing a match.
"""

from __future__ import annotations

from capx.envs.tasks.franka.franka_cube_restack import PROMPT as _CUBE_RESTACK_PROMPT
from capx.envs.tasks.franka.franka_cube_putdown import PROMPT as _CUBE_PUTDOWN_PROMPT
from capx.envs.tasks.franka.franka_cube_unstack import PROMPT as _CUBE_UNSTACK_PROMPT
from capx.envs.tasks.franka.franka_lift import PROMPT as _CUBE_LIFTING_PROMPT
from capx.envs.tasks.franka.franka_nut_assembly import PROMPT as _NUT_ASSEMBLY_PROMPT
from capx.envs.tasks.franka.franka_nut_disassembly import PROMPT as _NUT_DISASSEMBLY_PROMPT
from capx.envs.tasks.franka.franka_pick_place import PROMPT as _CUBE_STACK_PROMPT
from capx.envs.tasks.franka.franka_spill_wipe import PROMPT as _SPILL_WIPE_PROMPT
from capx.envs.tasks.franka.franka_spill_spread import PROMPT as _SPILL_SPREAD_PROMPT
from capx.envs.tasks.franka.two_arm_handback import PROMPT as _TWO_ARM_HANDBACK_PROMPT
from capx.envs.tasks.franka.two_arm_handover import PROMPT as _TWO_ARM_HANDOVER_PROMPT
from capx.envs.tasks.franka.two_arm_lift import PROMPT as _TWO_ARM_LIFT_PROMPT
from capx.envs.tasks.franka.two_arm_putdown import PROMPT as _TWO_ARM_PUTDOWN_PROMPT
from capx.envs.simulators.variant_dynamic import moving_target_random_sentence, moving_target_sentence

TASK_PROMPTS: dict[str, str] = {
    "cube_stack": _CUBE_STACK_PROMPT,
    "cube_restack": _CUBE_RESTACK_PROMPT,
    "cube_unstack": _CUBE_UNSTACK_PROMPT,
    "cube_lifting": _CUBE_LIFTING_PROMPT,
    "cube_putdown": _CUBE_PUTDOWN_PROMPT,
    "nut_assembly": _NUT_ASSEMBLY_PROMPT,
    "nut_disassembly": _NUT_DISASSEMBLY_PROMPT,
    "spill_wipe": _SPILL_WIPE_PROMPT,
    "spill_spread": _SPILL_SPREAD_PROMPT,
    "two_arm_handover": _TWO_ARM_HANDOVER_PROMPT,
    "two_arm_lift": _TWO_ARM_LIFT_PROMPT,
    "two_arm_handback": _TWO_ARM_HANDBACK_PROMPT,
    "two_arm_putdown": _TWO_ARM_PUTDOWN_PROMPT,
}

_STACK_COLOR_FIX: list[tuple[str, str]] = [
    ("red cube", "smaller cube"),
    ("green cube", "larger cube"),
    ("green_center_z", "larger_center_z"),
    ("green_extent", "larger_extent"),
    ("red_extent", "smaller_extent"),
]
_STACK_SHAPE_FIX: list[tuple[str, str]] = [("smaller cube", "smaller object")]

# cube_restack's two cubes are the SAME size (half-size 0.02 each, unlike cube_stack), so a
# tint falls back to the cubes' starting positions, as cube_unstack does. The Goal line is
# rewritten first so "top"/"bottom" are defined as starting positions, not current ones.
_RESTACK_COLOR_FIX: list[tuple[str, str]] = [
    (
        "Goal: Gently place the red cube on top of the green cube",
        "Goal: The two cubes start stacked; below, `bottom cube` and `top cube` name the cube that "
        "starts underneath and the cube that starts on top. Gently place the red cube on top of the "
        "green cube",
    ),
    ("red cube", "bottom cube"),
    ("green cube", "top cube"),
]
_RESTACK_SHAPE_FIX: list[tuple[str, str]] = [
    ("`bottom cube` and `top cube` name the cube", "`bottom object` and `top cube` name the object"),
    ("bottom cube", "bottom object"),
    ("Both cubes are the same size, 4 cm on each side.",
     "The top cube is 4 cm on each side; the bottom object is a cylinder of about the same size."),
]

# cube_unstack: both cubes are the same size, so a tint falls back to position words
# (top/bottom) instead of restack's smaller/larger. The 3-cube tower rewrites the Goal line
# in position words with colours only in a parenthetical, which the colour fix drops; the
# fixes are applied in the order of TASK_PROMPT_FIXES["cube_unstack"] (tower, colour, shape).
_UNSTACK_GOAL = (
    "Goal: The green cube is stacked on top of the red cube. Take the green cube off the red "
    "cube and gently put it down on the table, clear of the red cube, then open the gripper. "
    "Leave the red cube where it is. Nothing should be dropped from a height."
)
_UNSTACK_TOWER_GOAL = (
    "Goal: Three cubes are stacked in a tower (red at the bottom, green in the middle, blue on "
    "top). Take the tower apart: lift the top cube off and gently put it down on the table, then "
    "do the same with the middle cube, so that all three cubes end up resting on the table apart "
    "from each other. Open the gripper at the end. Leave the bottom cube where it is. Nothing "
    "should be dropped from a height."
)
_UNSTACK_TOWER_FIX: list[tuple[str, str]] = [(_UNSTACK_GOAL, _UNSTACK_TOWER_GOAL)]
_UNSTACK_COLOR_FIX: list[tuple[str, str]] = [
    (" (red at the bottom, green in the middle, blue on top)", ""),
    ("green cube", "top cube"),
    ("red cube", "bottom cube"),
]
_UNSTACK_SHAPE_FIX: list[tuple[str, str]] = [
    ("red cube", "red cylinder"),
    ("bottom cube", "bottom cylinder"),
    (" (red at the bottom,", " (a red cylinder at the bottom,"),
    ("Three cubes are stacked", "Three blocks are stacked"),
    ("all three cubes", "all three blocks"),
]

_LIFT_COLOR_FIX: list[tuple[str, str]] = [("red ", "")]
_LIFT_SHAPE_FIX: list[tuple[str, str]] = [("cube", "object")]
# cube_lifting moving_target_* (variant_dynamic.py): the Goal line gains a description of
# the motion and of what costs simulated time. Listed before the colour/shape fixes in
# TASK_PROMPT_FIXES so those still edit the new text ("red cube" -> "cube"/"object").
_LIFT_GOAL = "Goal: pick up the red cube and lift it."


def _lift_moving_fix(cm_per_s: int) -> list[tuple[str, str]]:
    return [
        (
            _LIFT_GOAL,
            _LIFT_GOAL
            + f" The cube is moving: it slides across the table in a straight line, back and forth"
            f" over a span of about 20 cm, at roughly {cm_per_s} cm per second, and it keeps moving"
            " while the robot acts. Robot motions (goto_pose, open_gripper, close_gripper) take"
            " simulated time (up to a few seconds each) during which the cube keeps moving;"
            " perception calls (sample_grasp_pose) take no simulated time, so two perceptions with"
            " no motion in between see the same cube position. Observe the cube at two different"
            " times (for example before and after a robot motion) to estimate its direction and"
            " speed, perceive it again right before grasping, and aim the grasp at where the cube"
            " will be when the gripper arrives, not at where it was seen.",
        )
    ]
# cube_putdown reuses the lift colour/shape fixes; its target-zone preset adds the marker to
# the Goal line (applied first, table order, so the colour/shape fixes then edit it).
_PUTDOWN_ZONE_FIX: list[tuple[str, str]] = [
    (
        "Gently put the red cube down on the table: lower it until it rests on the table,",
        "Gently put the red cube down inside the green square marked on the table: lower it until it "
        "rests on the table with its centre inside the square,",
    )
]

_NUT_COLOR_FIX: list[tuple[str, str]] = [("brown square nut", "square nut")]
_NUT_SHAPE_FIX: list[tuple[str, str]] = [
    ("brown square nut", "round nut"),
    ("square nut", "round nut"),
    # nut_assembly's round nut goes on the round peg (robosuite_nut_assembly_variants.py
    # picks the peg by nut type), so its target name changes with it.
    ("`square peg`", "`round peg`"),
    ("'square peg'", "'round peg'"),
    ("tall square post", "tall round post"),
    ("flat square ring", "flat round ring"),
    ("'brown square pillar'", "'grey round pillar'"),
    ("There is also a grey round peg on the table, which is not the target.",
     "There is also a brown square peg on the table, which is not the target."),
]

# nut_disassembly: same nut words as nut_assembly, plus its peg is named "square peg", which
# the round-nut swap also has to fix; both_nuts rewrites the Goal line for both nuts.
_NUT_DIS_SHAPE_FIX: list[tuple[str, str]] = [
    ("brown square nut", "round nut"),
    ("square nut", "round nut"),
    ("square peg", "round peg"),
]
_NUT_DIS_GOAL = _NUT_DISASSEMBLY_PROMPT.strip().splitlines()[1]
_NUT_DIS_BOTH_FIX: list[tuple[str, str]] = [
    (
        _NUT_DIS_GOAL,
        "Goal: Two nuts are seated on their pegs: the `brown square nut` on the `square peg` and the "
        "`round nut` on the `round peg` (each peg sticks up through its nut's hole). Take both nuts off "
        "their pegs: for each nut, grasp it, lift it straight up until it is clear above the top of its "
        "peg, then gently put it down flat on the table at least 15 cm away from both pegs and from the "
        "other nut, and open the gripper. Move the gripper away from the nuts at the end. Nothing should "
        "be dropped from a height.",
    )
]

# spill_wipe: nothing to replace (the prompt names the target 'dirt', no colour); the empty list
# still makes resolve_prompt return the full prompt for the colour presets.
_WIPE_COLOR_FIX: list[tuple[str, str]] = []
# spill_spread: a tint recolours the deposited stain (the yellow region keeps its colour), so
# "brown" is dropped ("the stain" is only described, never sent to SAM3: the perceived target
# is the 'yellow marked region'); two_clusters presets mark two separate regions.
_SPREAD_COLOR_FIX: list[tuple[str, str]] = [("brown ", "")]
_SPREAD_TWO_REGIONS_FIX: list[tuple[str, str]] = [
    ("over the whole 'yellow marked region' on the table", "over both 'yellow marked regions' on the table (there are two separate regions)"),
    ("pressed onto the yellow marked region; cover all of the region.", "pressed onto a yellow marked region; cover all of both regions."),
    ("Stay inside the yellow marked region: do not press the sponge onto the table outside it,", "Stay inside the yellow marked regions: do not press the sponge onto the table outside them,"),
    # get_object_pose merges separate patches into one box (which spans the gap between the
    # regions) unless asked for them one by one.
    (
        "Use the region extents",
        "Get the regions one by one with get_object_pose(\"yellow marked region\", return_bbox_extent=True, "
        "separate_patches=True), which returns a list of (position, quaternion_wxyz, extent), one per region "
        "(the default merged result spans the gap between them). Use each region's extents",
    ),
]

_HANDOVER_SHAPE_FIX: list[tuple[str, str]] = [("hammer", "mallet")]
# two_arm_putdown: the compact swap pot (POT_CONFIG_SWAPS) has its handles 0.084 m above its
# bottom (body half-size 0.05, handle radius 0.016), not the default pot's 0.13 m.
_PUTDOWN_POT_SWAP_FIX: list[tuple[str, str]] = [
    ("The handle bars sit 0.13 m above the pot's bottom", "The (solid, block-shaped) handles sit 0.084 m above the pot's bottom"),
]

# ----------------------- moving_target_* (variant_dynamic.py) -----------------------
# Each task appends moving_target_sentence() to its Goal line (cube_lifting keeps the wording
# its first sweeps ran with). Listed before the colour/shape fixes in TASK_PROMPT_FIXES so
# those still edit the new text. Tasks whose start state cannot move (object in the hand,
# nut on its peg, spill tasks whose only table object is the stain) have no entry.
_STACK_GOAL = "Goal: Pick up the red cube and gently stack it on top of the green cube, then release it."
_RESTACK_GOAL = "Goal: Gently place the red cube on top of the green cube and then open the gripper. Nothing should be dropped from a height."
_NUT_GOAL = "Goal: grasp and insert the `brown square nut` onto the `square peg`."
_HANDOVER_GOAL = "Goal: Arm 0 should pick up the hammer, lift it, and hand it over to Arm 1."
_TWO_ARM_LIFT_GOAL = "Goal: The two arms should coordinate to lift a pot."


def _moving_fix(goal: str, subject: str, cm_per_s: int, extra: str = "") -> list[tuple[str, str]]:
    return [(goal, goal + moving_target_sentence(subject, cm_per_s, extra=extra))]


def _unstack_moving_fix(cm_per_s: int) -> list[tuple[str, str]]:
    moving = _UNSTACK_GOAL.replace(
        "clear of the red cube, then open the gripper. Leave the red cube where it is.",
        "well clear of the red cube's whole path, then open the gripper. Do not push, lift or block the red cube.",
    )
    return [(_UNSTACK_GOAL, moving + moving_target_sentence(
        "The stack is moving: the red cube, with the green cube riding on top of it,", cm_per_s,
        extra="Put the green cube down where the sliding red cube cannot reach it.").replace("is moving: it slides", "slides"))]


def _restack_moving_fix(cm_per_s: int) -> list[tuple[str, str]]:
    return [(_RESTACK_GOAL, _RESTACK_GOAL + moving_target_sentence(
        "The stack is moving: the red cube, with the green cube riding on top of it,", cm_per_s,
        extra="Both cubes move together until you lift one off; whatever you set down on the table stays where you put it.").replace("is moving: it slides", "slides"))]

def _random_fix(goal: str, subject: str, cm_per_s: int, extra: str = "") -> list[tuple[str, str]]:
    return [(goal, goal + moving_target_random_sentence(subject, cm_per_s, extra=extra))]


def _restack_random_fix(cm_per_s: int) -> list[tuple[str, str]]:
    return [(_RESTACK_GOAL, _RESTACK_GOAL + moving_target_random_sentence(
        "The stack (the red cube, with the green cube riding on top of it)", cm_per_s,
        extra="Both cubes move together until you lift one off; whatever you set down on the table stays where you put it."))]


# moving_all_random* (variant_dynamic.py): every object walks at random, each on its own path.
_STACK_ALL_RANDOM_EXTRA = (
    "The green cube is moving too, independently of the red cube and in the same unpredictable way"
    " (its own random path, same speed, within about 10 cm of where it started). Perceive it again"
    " right before placing, and set the red cube down on the green cube where the green cube is at"
    " that moment; once the red cube rests on it, the red cube rides along. "
    "Any other object on the table may be moving too, each along its own path."
)
_NUT_ALL_RANDOM_EXTRA = (
    "The pegs are moving too, independently of the nut and of each other and in the same"
    " unpredictable way (each on its own random path, same speed, within about 10 cm of where it"
    " started). Perceive the target peg again right before lowering the nut, and lower the nut over"
    " it where the peg is at that moment; once the nut is around the peg it moves along with it. "
    "Any other object on the table may be moving too, each along its own path."
)


# moving_all_* (variant_dynamic.py): everything on the table moves, each object on its own
# path. Single-object tasks: the moving_target text plus one sentence; cube_stack replaces
# "The green cube does not move." with the moving base cube. Keyed right after the
# moving_target entries (table order), so the colour/shape and latency fixes edit the result.
_MOVING_ALL_OTHERS = "Any other object on the table may be moving too, each along its own path."
_STACK_ALL_EXTRA = (
    "The green cube is moving too, independently of the red cube: it slides back and forth along"
    " its own straight line (its own direction, over about 20 cm, at the same speed). Observe it"
    " the same way, and set the red cube down on the green cube where the green cube will be"
    " when the red cube touches it, not where it was seen; once the red cube rests on it, the"
    " red cube rides along. " + _MOVING_ALL_OTHERS
)


def _moving_all_fix(fix: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(find, replace + " " + _MOVING_ALL_OTHERS) for find, replace in fix]


# nut_assembly moving_all_*: the nut moves as under moving_target_*, and both pegs move too.
_NUT_ALL_EXTRA = (
    "The pegs are moving too, independently of the nut and of each other: each peg slides back and"
    " forth along its own straight line (its own direction, over about 20 cm, at the same speed)."
    " Observe the target peg the same way, and lower the nut over it where the peg will be when"
    " the nut comes down onto it, not where it was seen; once the nut is around the peg it moves"
    " along with it. " + _MOVING_ALL_OTHERS
)


# nut_disassembly moving_all_*: no object slides on its own; the pegs move and push their
# seated nuts along. Listed after both_nuts in the table (both_nuts rewrites the Goal line),
# so this has a find/replace pair for either Goal line, then the colour/shape fixes edit it.
def _nut_dis_moving_fix(cm_per_s: int) -> list[tuple[str, str]]:
    extra = (
        "The other peg moves the same way along its own path. The pegs keep moving after the nut is"
        " off: put the nut down at least 15 cm away from every point that either peg passes through"
        " (each peg's whole 20 cm path), so that no peg can run into it. " + _MOVING_ALL_OTHERS
    )
    one = moving_target_sentence(
        "The square peg, with the brown square nut seated on it, is moving: it pushes the nut along, and it", cm_per_s, extra=extra
    ).replace("is moving: it pushes the nut along, and it is moving: it slides", "is moving: it pushes the nut along and slides")
    both = moving_target_sentence(
        "Both pegs are moving, each pushing its seated nut along: each peg", cm_per_s,
        extra="The pegs keep moving after the nuts are off: put each nut down at least 15 cm away from every"
        " point that either peg passes through (each peg's whole 20 cm path), so that no peg can run into it. "
        + _MOVING_ALL_OTHERS,
    ).replace("each peg is moving: it slides", "each peg slides along its own path").replace(" it keeps moving", " each keeps moving").replace("Observe it at", "Observe each peg at")
    both_goal = _NUT_DIS_BOTH_FIX[0][1]
    return [(_NUT_DIS_GOAL, _NUT_DIS_GOAL + one), (both_goal, both_goal + both)]


TASK_PROMPT_FIXES: dict[str, dict[str, list[tuple[str, str]]]] = {
    "cube_stack": {
        "moving_target_random": _random_fix(_STACK_GOAL, "The red cube", 6, "The green cube does not move."),
        "moving_target_random_fast": _random_fix(_STACK_GOAL, "The red cube", 10, "The green cube does not move."),
        "moving_target_slow": _moving_fix(_STACK_GOAL, "The red cube", 3, "The green cube does not move."),
        "moving_target_fast": _moving_fix(_STACK_GOAL, "The red cube", 6, "The green cube does not move."),
        "moving_all_random": _random_fix(_STACK_GOAL, "The red cube", 6, _STACK_ALL_RANDOM_EXTRA),
        "moving_all_random_fast": _random_fix(_STACK_GOAL, "The red cube", 10, _STACK_ALL_RANDOM_EXTRA),
        "moving_all_slow": _moving_fix(_STACK_GOAL, "The red cube", 3, _STACK_ALL_EXTRA),
        "moving_all_fast": _moving_fix(_STACK_GOAL, "The red cube", 6, _STACK_ALL_EXTRA),
        "color_shift_mild": _STACK_COLOR_FIX,
        "color_shift_strong": _STACK_COLOR_FIX,
        "compound_hard": _STACK_COLOR_FIX,
        "target_object_swap": _STACK_COLOR_FIX + _STACK_SHAPE_FIX,
    },
    "cube_restack": {
        "moving_target_random": _restack_random_fix(6),
        "moving_target_random_fast": _restack_random_fix(10),
        "moving_target_slow": _restack_moving_fix(3),
        "moving_target_fast": _restack_moving_fix(6),
        "moving_all_random": _moving_all_fix(_restack_random_fix(6)),
        "moving_all_random_fast": _moving_all_fix(_restack_random_fix(10)),
        "moving_all_slow": _moving_all_fix(_restack_moving_fix(3)),
        "moving_all_fast": _moving_all_fix(_restack_moving_fix(6)),
        "color_shift_mild": _RESTACK_COLOR_FIX,
        "color_shift_strong": _RESTACK_COLOR_FIX,
        "compound_hard": _RESTACK_COLOR_FIX,
        "target_object_swap": _RESTACK_COLOR_FIX + _RESTACK_SHAPE_FIX,
    },
    "cube_unstack": {
        "moving_target_slow": _unstack_moving_fix(3),
        "moving_target_fast": _unstack_moving_fix(6),
        "moving_all_slow": _moving_all_fix(_unstack_moving_fix(3)),
        "moving_all_fast": _moving_all_fix(_unstack_moving_fix(6)),
        "unstack_3_cubes": _UNSTACK_TOWER_FIX,
        "color_shift_mild": _UNSTACK_COLOR_FIX,
        "color_shift_strong": _UNSTACK_COLOR_FIX,
        "compound_hard": _UNSTACK_COLOR_FIX,
        "target_object_swap": _UNSTACK_SHAPE_FIX,
    },
    "cube_lifting": {
        "moving_target_random": _random_fix(_LIFT_GOAL, "The red cube", 6),
        "moving_target_random_fast": _random_fix(_LIFT_GOAL, "The red cube", 10),
        "moving_target_slow": _lift_moving_fix(3),
        "moving_target_fast": _lift_moving_fix(6),
        "moving_all_random": _moving_all_fix(_random_fix(_LIFT_GOAL, "The red cube", 6)),
        "moving_all_random_fast": _moving_all_fix(_random_fix(_LIFT_GOAL, "The red cube", 10)),
        "moving_all_slow": _moving_all_fix(_lift_moving_fix(3)),
        "moving_all_fast": _moving_all_fix(_lift_moving_fix(6)),
        "color_shift_mild": _LIFT_COLOR_FIX,
        "color_shift_strong": _LIFT_COLOR_FIX,
        "compound_hard": _LIFT_COLOR_FIX,
        "target_object_swap": _LIFT_SHAPE_FIX,
    },
    "cube_putdown": {
        "putdown_target_zone": _PUTDOWN_ZONE_FIX,
        "color_shift_mild": _LIFT_COLOR_FIX,
        "color_shift_strong": _LIFT_COLOR_FIX,
        "compound_hard": _LIFT_COLOR_FIX,
        "target_object_swap": _LIFT_SHAPE_FIX,
    },
    "nut_assembly": {
        "moving_target_random": _random_fix(_NUT_GOAL, "The brown square nut", 6, "The pegs do not move."),
        "moving_target_random_fast": _random_fix(_NUT_GOAL, "The brown square nut", 10, "The pegs do not move."),
        "moving_target_slow": _moving_fix(_NUT_GOAL, "The brown square nut", 3, "The pegs do not move."),
        "moving_target_fast": _moving_fix(_NUT_GOAL, "The brown square nut", 6, "The pegs do not move."),
        "moving_all_random": _random_fix(_NUT_GOAL, "The brown square nut", 6, _NUT_ALL_RANDOM_EXTRA),
        "moving_all_random_fast": _random_fix(_NUT_GOAL, "The brown square nut", 10, _NUT_ALL_RANDOM_EXTRA),
        "moving_all_slow": _moving_fix(_NUT_GOAL, "The brown square nut", 3, _NUT_ALL_EXTRA),
        "moving_all_fast": _moving_fix(_NUT_GOAL, "The brown square nut", 6, _NUT_ALL_EXTRA),
        "color_shift_mild": _NUT_COLOR_FIX,
        "color_shift_strong": _NUT_COLOR_FIX,
        "compound_hard": _NUT_COLOR_FIX,
        "target_object_swap": _NUT_SHAPE_FIX,
    },
    "nut_disassembly": {
        "both_nuts": _NUT_DIS_BOTH_FIX,
        "moving_all_slow": _nut_dis_moving_fix(3),
        "moving_all_fast": _nut_dis_moving_fix(6),
        "color_shift_mild": _NUT_COLOR_FIX,
        "color_shift_strong": _NUT_COLOR_FIX,
        "compound_hard": _NUT_COLOR_FIX,
        "target_object_swap": _NUT_DIS_SHAPE_FIX,
    },
    "spill_wipe": {
        "color_shift_mild": _WIPE_COLOR_FIX,
        "color_shift_strong": _WIPE_COLOR_FIX,
        "compound_hard": _WIPE_COLOR_FIX,
    },
    "spill_spread": {
        "color_shift_mild": _SPREAD_COLOR_FIX,
        "color_shift_strong": _SPREAD_COLOR_FIX,
        "compound_hard": _SPREAD_COLOR_FIX,
        "target_object_swap": _SPREAD_TWO_REGIONS_FIX,
        "harder_spill": _SPREAD_TWO_REGIONS_FIX,
    },
    "two_arm_handover": {
        "moving_target_random": _random_fix(_HANDOVER_GOAL, "The hammer", 6),
        "moving_target_random_fast": _random_fix(_HANDOVER_GOAL, "The hammer", 10),
        "moving_target_slow": _moving_fix(_HANDOVER_GOAL, "The hammer", 3),
        "moving_target_fast": _moving_fix(_HANDOVER_GOAL, "The hammer", 6),
        "moving_all_random": _moving_all_fix(_random_fix(_HANDOVER_GOAL, "The hammer", 6)),
        "moving_all_random_fast": _moving_all_fix(_random_fix(_HANDOVER_GOAL, "The hammer", 10)),
        "moving_all_slow": _moving_all_fix(_moving_fix(_HANDOVER_GOAL, "The hammer", 3)),
        "moving_all_fast": _moving_all_fix(_moving_fix(_HANDOVER_GOAL, "The hammer", 6)),
        "target_object_swap": _HANDOVER_SHAPE_FIX,
        "harder_handover": [
            ("at least 0.10 m above the table", "at least 0.16 m above the table"),
            ("keep the hammer above z = 0.03", "keep the hammer above z = 0.09"),
        ],
    },
    "two_arm_handback": {
        "target_object_swap": _HANDOVER_SHAPE_FIX,
        "harder_handover": [("at least 0.10 m above the table", "at least 0.16 m above the table")],
    },
    "two_arm_lift": {
        "moving_target_random": _random_fix(_TWO_ARM_LIFT_GOAL, "The pot", 6),
        "moving_target_random_fast": _random_fix(_TWO_ARM_LIFT_GOAL, "The pot", 10),
        "moving_target_slow": _moving_fix(_TWO_ARM_LIFT_GOAL, "The pot", 3),
        "moving_target_fast": _moving_fix(_TWO_ARM_LIFT_GOAL, "The pot", 6),
        "moving_all_random": _moving_all_fix(_random_fix(_TWO_ARM_LIFT_GOAL, "The pot", 6)),
        "moving_all_random_fast": _moving_all_fix(_random_fix(_TWO_ARM_LIFT_GOAL, "The pot", 10)),
        "moving_all_slow": _moving_all_fix(_moving_fix(_TWO_ARM_LIFT_GOAL, "The pot", 3)),
        "moving_all_fast": _moving_all_fix(_moving_fix(_TWO_ARM_LIFT_GOAL, "The pot", 6)),
    },
    "two_arm_putdown": {
        "target_object_swap": _PUTDOWN_POT_SWAP_FIX,
    },
}


# ----------------------- latency_* (variant_latency.py) -----------------------
# Under a latency preset perception and the model's own thinking take simulated time, so the
# moving-object sentence's "perception calls take no simulated time" is replaced. Added to
# every task with a moving preset, after its moving entries (table order), so the find text
# is the already-extended Goal line; a no-op for a static scene (nothing to replace).
_PERCEPTION_FREE_SENTENCES = [
    " perception calls (sample_grasp_pose, get_object_pose, get_observation) take no"
    " simulated time, so two perceptions with no motion in between see the same position.",
    " perception calls (sample_grasp_pose) take no simulated time, so two perceptions with"
    " no motion in between see the same cube position.",
]
_LATENCY_SENTENCES = {
    "latency_fixed": (
        " perception calls (sample_grasp_pose, get_object_pose, get_observation and the like)"
        " take simulated time too, about 0.5 s each, and their answer shows the scene as it was"
        " when the call started. Your own thinking takes simulated time as well: about 5 s pass"
        " between the moment the scene was observed for you and the moment the code you write"
        " starts running, so the image and printed positions you are given are already out of"
        " date when your code starts."
    ),
    "latency_wallclock": (
        " perception calls (sample_grasp_pose, get_object_pose, get_observation and the like)"
        " take simulated time too, as long as they take in real time (typically one to a few"
        " seconds each), and their answer shows the scene as it was when the call started. Your"
        " own thinking takes simulated time as well: all the time you spend writing a reply"
        " (often tens of seconds) passes before the code you write starts running, so the"
        " image and printed positions you are given are already out of date when your code"
        " starts."
    ),
}
for _task, _fixes in TASK_PROMPT_FIXES.items():
    if not any(name.startswith("moving_") for name in _fixes):
        continue
    for _preset, _sentence in _LATENCY_SENTENCES.items():
        _fixes[_preset] = [(old, _sentence) for old in _PERCEPTION_FREE_SENTENCES]


def resolve_prompt(task: str, variation: str | list[str]) -> str | None:
    """Returns the corrected prompt for `task` under `variation`, or None if `task` isn't
    registered (no known conflict) or none of the active preset(s) need a fix -- callers should
    treat None as "leave cfg.prompt unset, the class default is already correct."

    `variation` may be a single preset name or a list (matching resolve_variation_config's
    signature) to support the same preset-combination feature.
    """
    if task not in TASK_PROMPTS:
        return None

    names = [variation] if isinstance(variation, str) else list(variation)
    fixes = TASK_PROMPT_FIXES[task]
    # Table order, not preset-list order: cube_unstack's tower fix rewrites the Goal line
    # the colour/shape fixes then edit. Every other task's fixes are order-independent.
    active_fixes = [fixes[n] for n in fixes if n in names]
    if not active_fixes:
        return None

    base = TASK_PROMPTS[task]
    text = base
    for fix_list in active_fixes:
        for find, replace in fix_list:
            text = text.replace(find, replace)
    # A preset whose fixes did not apply (latency_* on a static scene) needs no corrected
    # prompt: keep the yaml's own (which may differ from the class prompt).
    return None if text == base else text
