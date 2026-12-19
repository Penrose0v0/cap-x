"""cube_unstack: the reverse of cube_stack. The cubes start stacked in a tower and have to be
taken apart onto the table.

Built on RestackVariants (robosuite_cubes_restack_variants.py), which already spawns the
cubes pre-stacked (green cubeB on red cubeA), so every robustness preset of cube_restack
(colour, lighting, distractor, swap, camera orbit, action noise, ...) applies unchanged.
What differs:

  - Success: every tower cube rests flat on the table, no two of them touch and their
    centres are at least `MIN_SEPARATION_M` apart, none is held by the gripper, and the
    bottom cube is still within `BOTTOM_MAX_DRIFT_M` of where it spawned. The last
    condition rejects solutions that bulldoze the whole tower over instead of lifting
    the upper cubes off it.
  - Reward: 0.5 x (fraction of tower contacts released, upper cube not held), 1.0 on success.
  - Difficulty preset `unstack_3_cubes`: a 3-cube tower (red bottom, green middle, blue top)
    instead of the 2-cube one; the top two have to come off, in order.
  - moving_target_* presets (inherited from cube_restack, variant_dynamic.py): the bottom
    cube is carried across the table and the tower rides on it. "Leave the red cube where
    it is" is then measured relative to the carrier (the bottom cube's start spot plus the
    carrier's displacement), split into a component across the path (`bottom_lateral_m`,
    the static BOTTOM_MAX_DRIFT_M) and one along it (`bottom_along_m`, BOTTOM_MAX_DRIFT_M
    plus ANCHOR_HOLD_S x speed per cube taken off): while the gripper holds a tower cube,
    the cube under it is anchored and the carrier slides on underneath (measured: at full
    carrier speed, the whole time the cube is held), so one `close_gripper()` (1.5 s)
    costs the bottom cube 1.5 s x speed of lag along the path even when nothing else
    touches it. A cube put down on the table has to be clear of the bottom cube's WHOLE
    swept path (`off_path`), not only of where it happens to be at the end: a cube left
    on the path gets hit on the next pass.

Known limitation: a top cube swept off sideways can still land flat and pass. Requiring a
marked target region on the table would close that, at the cost of a visual marker the
other cube tasks do not have.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject, CylinderObject
from robosuite.models.tasks import ManipulationTask
from robosuite.environments.manipulation.stack import Stack

from capx.envs.simulators.robosuite_cubes_restack_variants import (
    _DEFAULT_X_RANGE,
    _DEFAULT_Y_RANGE,
    SIMILAR_OBJECT_CLASSES,
    VARIATIONS as _RESTACK_VARIATIONS,
    FrankaRobosuiteCubesRestackVariantsLowLevel,
    RestackVariants,
    StackedObjectRandomSampler,
)
from capx.envs.simulators.variant_dynamic import MOVING_TARGET_PRESETS

CUBE_HALF_SIZE_M = 0.02
# A cube resting on the table has its centre at table + 0.02; one resting on another cube
# sits 4 cm higher. Small slack for a cube landing on an edge or penetration noise.
RESTING_SLACK_M = 0.008
# Side-by-side 4 cm cubes touching face to face are 4 cm apart; 5 cm leaves a visible gap.
MIN_SEPARATION_M = 0.05
BOTTOM_MAX_DRIFT_M = 0.03
# moving_target_*: how long one S3 close_gripper() holds a grasped tower cube at the stack
# (30 control steps), during which the carrier slides under the anchored cube below it.
ANCHOR_HOLD_S = 1.5

CANONICAL_PROMPT = (
    "Take the green cube off the red cube and put it down on the table. Quaternions are WXYZ."
)
PROMPT_PARAPHRASES = [
    CANONICAL_PROMPT,
    "Unstack the cubes: move the top cube from the bottom cube onto the table. Quaternions are WXYZ.",
    "Lift the upper block off the lower block and set it on the table. Quaternions are WXYZ.",
    "Remove the cube sitting on the other cube and place it on the table. Quaternions are WXYZ.",
]

# Every cube_restack preset except its stack_3_cubes knob (a side cube to build onto), plus
# this task's own difficulty knob. The moving_target_* presets come with the restack table
# (the bottom cube is the carried object, see RestackVariants._moving_target_object).
VARIATIONS: dict[str, dict[str, Any]] = {
    name: cfg for name, cfg in _RESTACK_VARIATIONS.items() if name != "stack_3_cubes"
}
VARIATIONS["unstack_3_cubes"] = {"tower_3_cubes": True}
assert all(name in VARIATIONS for name in MOVING_TARGET_PRESETS)


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom == 0.0 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


class TowerSampler(StackedObjectRandomSampler):
    """StackedObjectRandomSampler (second object on the first), plus an optional third
    object stacked on the second instead of placed independently. Objects beyond the tower
    (distractors) are still placed independently by the parent."""

    def __init__(self, *args: Any, tower_top: Any = None, **kwargs: Any) -> None:
        self.tower_top = tower_top
        super().__init__(*args, **kwargs)

    def sample(self, fixtures=None, reference=None, on_top=True):
        if self.tower_top is None:
            return super().sample(fixtures=fixtures, reference=reference, on_top=on_top)
        everything = self.mujoco_objects
        self.mujoco_objects = [obj for obj in everything if obj is not self.tower_top]
        try:
            placed = super().sample(fixtures=fixtures, reference=reference, on_top=on_top)
        finally:
            self.mujoco_objects = everything
        middle = self.mujoco_objects[1]
        (x, y, z), _, _ = placed[middle.name]
        z_gap = max(float(self.z_offset), 0.01)
        top = self.tower_top
        top_z = z + middle.top_offset[-1] - top.bottom_offset[-1] + z_gap
        placed[top.name] = ((x, y, top_z), self._sample_quat(), top)
        return placed


class UnstackVariants(RestackVariants):
    """RestackVariants with the unstack success/reward and an optional 3-cube tower."""

    PRESETS = VARIATIONS
    CANONICAL_PROMPT = CANONICAL_PROMPT
    PROMPT_PARAPHRASES = PROMPT_PARAPHRASES

    def __init__(
        self,
        variation: str | Sequence[str] = "baseline",
        variation_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.tower: list[Any] = []
        self.tower_initial_xy: list[np.ndarray] = []
        super().__init__(variation=variation, variation_overrides=variation_overrides, **kwargs)

    # ----------------------- Scene construction -----------------------

    def _load_model(self) -> None:
        """Same scene as RestackVariants._load_model; the only change is the optional blue
        cubeC stacked on top of the tower rather than placed beside it."""
        super(Stack, self)._load_model()

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        tint = self.variation_config.get("color_tint")
        rgba_a = list(tint) if tint is not None else [1, 0, 0, 1]
        rgba_b = list(tint) if tint is not None else [0, 1, 0, 1]
        rgba_c = list(tint) if tint is not None else [0, 0, 1, 1]

        swap_target = self.variation_config.get("swap_target")
        swap_cls = SIMILAR_OBJECT_CLASSES[swap_target] if swap_target else None
        if swap_cls is CylinderObject:
            self.cubeA = CylinderObject(
                name="cubeA", size=[self.cube_A_length, self.cube_A_length], rgba=rgba_a
            )
        else:
            self.cubeA = BoxObject(name="cubeA", size=[self.cube_A_length] * 3, rgba=rgba_a)
        self.cubeB = BoxObject(name="cubeB", size=[self.cube_B_length] * 3, rgba=rgba_b)
        self.tower = [self.cubeA, self.cubeB]
        if self.variation_config.get("tower_3_cubes"):
            self.cubeC = BoxObject(name="cubeC", size=[self.cube_A_length] * 3, rgba=rgba_c)
            self.tower.append(self.cubeC)
        else:
            self.cubeC = None

        self.placement_initializer = TowerSampler(
            name="ObjectSampler",
            mujoco_objects=list(self.tower),
            x_range=list(_DEFAULT_X_RANGE),
            y_range=list(_DEFAULT_Y_RANGE),
            rotation=None,
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.table_offset,
            z_offset=0.01,
            rng=self.rng,
            tower_top=self.cubeC,
        )

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=list(self.tower),
        )

        self._apply_lighting()
        self._apply_robot_offset()
        self._apply_object_position_bias()
        self._add_distractors()
        # Last (as in RestackVariants): the carrier under the bottom cube, cubeA; the tower
        # rides on it.
        self._install_moving_target()

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self.sim.forward()
        self.tower_initial_xy = [self._body_pos(obj)[:2].copy() for obj in self.tower]

    def bottom_swept_segment(self) -> tuple[np.ndarray, np.ndarray]:
        """World-xy end points of the path the bottom cube's centre sweeps over the episode
        (moving_target_*); a degenerate segment at its start spot when static."""
        start = self.tower_initial_xy[0] if self.tower_initial_xy else self._body_pos(self.tower[0])[:2]
        carrier = self.moving_target
        if carrier is None:
            return np.array(start, dtype=np.float64), np.array(start, dtype=np.float64)
        return carrier.swept_segment(np.asarray(start, dtype=np.float64), carrier.direction, carrier.phase0)

    # ----------------------- Success / reward -----------------------

    def _body_pos(self, obj: Any) -> np.ndarray:
        return np.asarray(self.sim.data.body_xpos[self.sim.model.body_name2id(obj.root_body)])

    def _held(self, obj: Any) -> bool:
        return bool(self._check_grasp(gripper=self.robots[0].gripper, object_geoms=obj))

    def unstack_status(self) -> dict[str, Any]:
        """Every term of the success check, for logging and tests."""
        table_z = float(self.table_offset[2])
        positions = [self._body_pos(obj) for obj in self.tower]
        on_table = [float(p[2]) - table_z <= CUBE_HALF_SIZE_M + RESTING_SLACK_M for p in positions]
        held = [self._held(obj) for obj in self.tower]
        touching = []
        too_close = []
        for i in range(len(self.tower)):
            for j in range(i + 1, len(self.tower)):
                touching.append(bool(self.check_contact(self.tower[i], self.tower[j])))
                too_close.append(float(np.linalg.norm(positions[i][:2] - positions[j][:2])) < MIN_SEPARATION_M)
        # Bottom cube still where it spawned: relative to the carrier under the moving_target_*
        # presets (its start spot plus the carrier's current displacement), else absolute. Along
        # the path the carrier is allowed the lag of one gripper hold per cube taken off (see
        # the module docstring); across it the static tolerance applies.
        status = self.moving_target_status()
        carried = np.array(status["displacement_xy"]) if status is not None else np.zeros(2)
        offset = positions[0][:2] - (self.tower_initial_xy[0] + carried) if self.tower_initial_xy else np.zeros(2)
        drift = float(np.linalg.norm(offset))
        if status is not None:
            direction = np.asarray(status["direction_xy"], dtype=np.float64)
            along = abs(float(np.dot(offset, direction)))
            lateral = abs(float(np.cross(direction, offset)))
            along_max = BOTTOM_MAX_DRIFT_M + ANCHOR_HOLD_S * float(status["speed_mps"]) * (len(self.tower) - 1)
        else:
            along, lateral, along_max = drift, 0.0, BOTTOM_MAX_DRIFT_M
        bottom_in_place = along <= along_max and lateral <= BOTTOM_MAX_DRIFT_M
        # Upper cubes clear of everywhere the bottom cube will pass, not just of where it is now.
        seg_a, seg_b = self.bottom_swept_segment()
        off_path = [
            _point_segment_distance(p[:2], seg_a, seg_b) >= MIN_SEPARATION_M for p in positions[1:]
        ]
        # Tower contacts released: upper cube no longer on the one below it and not held.
        released = [
            not self.check_contact(self.tower[i + 1], self.tower[i]) and not held[i + 1]
            for i in range(len(self.tower) - 1)
        ]
        return {
            "on_table": on_table,
            "held": held,
            "touching": touching,
            "too_close": too_close,
            "bottom_drift_m": drift,
            "bottom_along_m": along,
            "bottom_lateral_m": lateral,
            "bottom_along_max_m": along_max,
            "bottom_in_place": bottom_in_place,
            "off_path": off_path,
            "released": released,
        }

    def _check_success(self) -> bool:
        s = self.unstack_status()
        return (
            all(s["on_table"])
            and not any(s["held"])
            and not any(s["touching"])
            and not any(s["too_close"])
            and all(s["off_path"])
            and s["bottom_in_place"]
        )

    def reward(self, action=None) -> float:
        if self._check_success():
            return 1.0
        released = self.unstack_status()["released"]
        return 0.5 * sum(released) / max(1, len(released))


class FrankaRobosuiteCubesUnstackVariantsLowLevel(FrankaRobosuiteCubesRestackVariantsLowLevel):
    """Same control/observation interface as the cube_restack variants wrapper (cube poses
    "primary" = red bottom, "secondary" = green, "tertiary" = blue top of a 3-cube tower).
    Success already requires every cube to rest on the table, so restack's extra
    "not held mid-air" gate is not needed."""

    VARIANTS_ENV_CLS = UnstackVariants

    def compute_reward(self) -> float:
        return float(self.robosuite_env.reward(action=None))

    def task_completed(self) -> bool:
        return bool(self.robosuite_env._check_success())


__all__ = [
    "UnstackVariants",
    "FrankaRobosuiteCubesUnstackVariantsLowLevel",
    "VARIATIONS",
]
