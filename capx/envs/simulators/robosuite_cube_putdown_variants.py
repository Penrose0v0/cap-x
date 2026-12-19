"""cube_putdown: the reverse of cube_lifting. The episode starts with the cube already grasped
and lifted (cube_lifting's goal state); it has to be set down gently on the table, released,
and the hand moved away.

Built on LiftVariants (robosuite_cube_lift_variants.py), so every cube_lifting preset (colour
tint, lighting, object/robot position, distractor, cylinder swap, paraphrase, compound_hard,
camera orbits, action_noise_* / action_bias_*) applies unchanged; only cube_lifting's own
difficulty knob `lift_higher` is dropped. What differs:

  - Reset: after the normal Lift reset (which samples the cube on the table, so the position
    presets still shape where things are), the arm is teleported so its grip site is above
    that spot (xy jitter `HAND_XY_JITTER_M`, cube centre `HAND_HEIGHT_RANGE_M` above the
    table, hand pointing straight down with a random yaw), the cube is put between the open
    fingers and the gripper is closed on it (in_hand_reset.grasp_object_in_hand).
  - Success (`putdown_status`): the cube rests on the table (touching it, centre within
    `RESTING_SLACK_M` of its resting height), flat (a face down within `MAX_TILT_DEG`; a
    cylinder must stand on an end), at rest, not grasped and not touching the gripper, grip
    site at least `CLEARANCE_M` from the cube centre, and never dropped: over the whole
    episode the cube was never unsupported (touching nothing) more than `MAX_DROP_M` above its
    resting height, and never hit the table faster than `MAX_IMPACT_SPEED_MPS`. Both are
    tracked every physics substep, so "open the gripper in the air" fails however the cube
    lands.
  - Reward: 1.0 on success; 0.0 once the cube has been dropped; otherwise 0.25 x (fraction of
    the way down) + 0.25 (resting flat on the table) + 0.25 (and released).
  - Difficulty preset `putdown_target_zone`: a flat green square marker (visual only) on the
    table, away from the start; the cube has to be set down with its centre inside it.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from robosuite.models.objects import CylinderObject
from robosuite.utils.mjcf_utils import new_body, new_geom
import robosuite.utils.transform_utils as T

from capx.envs.simulators.in_hand_reset import grasp_object_in_hand, yaw_matrix
from capx.envs.simulators.variant_dynamic import is_moving_target_preset
from capx.envs.simulators.robosuite_cube_lift_variants import (
    VARIATIONS as _LIFT_VARIATIONS,
    FrankaRobosuiteCubeLiftVariantsLowLevel,
    LiftVariants,
)

# ----------------------- Reset distribution -----------------------
# Cube centre height above the table at the start. cube_lifting counts > 4 cm as lifted and
# its solver lifts ~18 cm; 10-20 cm keeps the cube clearly lifted and inside the camera view.
HAND_HEIGHT_RANGE_M = (0.10, 0.20)
# Hand xy = the cube's sampled table spot (Lift's +-3 cm bin, moved by object_position_shift)
# plus this uniform jitter, so the start is not always over the same square centimetre.
HAND_XY_JITTER_M = 0.04
# Hand yaw about the vertical, relative to the default top-down hand; the cube is squared up
# with the fingers.
HAND_YAW_RANGE_RAD = (-np.pi / 4, np.pi / 4)
# Keep the start clear of a distractor so a straight-down put-down cannot land on it.
DISTRACTOR_CLEARANCE_M = 0.07
# Top-down grip-site orientation of the Panda in this scene (site z axis pointing down, finger
# closing axis = site y = world -x at yaw 0).
TOP_DOWN_SITE_MAT = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FINGER_OPEN_QPOS = (0.04, -0.04)
IN_HAND_ATTEMPTS = 20

# ----------------------- Success thresholds -----------------------
# A resting cube's centre sits at table + half its height (1.0-1.1 cm for Lift's cube);
# penetration and settling stay under 2 mm, a cube on an edge sits ~ +0.8 cm.
RESTING_SLACK_M = 0.005
MAX_TILT_DEG = 10.0
REST_SPEED_MPS = 0.03
# Grip site to cube centre. Opened at the grasp pose it is ~0; fingertips clear the cube top
# once the site is ~4 cm above the centre.
CLEARANCE_M = 0.06
# Measured (2026-12-07, privileged put-downs, tracked every 2 ms physics substep):
#   release with the cube on the table / 2 mm above it: unsupported <= 0.4 cm, impact 0.27-0.29
#   m/s (the last few mm of free fall); held cube pushed into the table in one move: impact
#   0.02 m/s; opened 1 cm up: 1.2 cm / 0.48 m/s; 1.5 cm: 1.7 cm / 0.58; 2 cm: 2.2 cm / 0.66;
#   5 cm: 5.2 cm / 1.01; opened in the air at the start (9-17 cm): 1.3-1.8 m/s.
# Unsupported (touching nothing) height of the cube above its resting height: a release more
# than 1.5 cm above the table is a drop.
MAX_DROP_M = 0.015
# Downward speed of the cube when it first touches the table; 0.55 m/s = free fall from 1.5 cm,
# so the two limits agree for a plain drop and the speed one also catches a cube thrown down.
MAX_IMPACT_SPEED_MPS = 0.55

# ----------------------- Target zone (level-up) -----------------------
ZONE_HALF_SIZE_M = 0.04  # 8 cm square marker
ZONE_MIN_DIST_M = 0.12  # zone centre to the start hand xy
ZONE_X_RANGE = (-0.12, 0.12)  # zone centre, relative to the table centre
ZONE_Y_RANGE = (-0.20, 0.20)
ZONE_RGBA = (0.1, 0.8, 0.2, 1.0)

CANONICAL_PROMPT = (
    "Put the red cube in the gripper down on the table, release it and move the gripper away. "
    "Quaternions are WXYZ."
)
PROMPT_PARAPHRASES = [
    CANONICAL_PROMPT,
    "Gently set the held cube down on the table, open the gripper and retract. Quaternions are WXYZ.",
    "Place the cube you are holding onto the table without dropping it, then let go and back off. Quaternions are WXYZ.",
    "Lower the grasped cube onto the table surface, release it and lift the hand clear. Quaternions are WXYZ.",
]

# cube_lifting's own difficulty knobs are dropped: lift_higher, and the moving_target_*
# presets (the cube starts in the hand here, and the put-down check wants it on the table,
# not on the hidden carrier).
VARIATIONS: dict[str, dict[str, Any]] = {
    name: cfg
    for name, cfg in _LIFT_VARIATIONS.items()
    if name != "lift_higher" and not is_moving_target_preset(name)
}
VARIATIONS["putdown_target_zone"] = {"target_zone": True}


class PutdownVariants(LiftVariants):
    """LiftVariants with the in-hand start, drop tracking and the put-down success check."""

    PRESETS = VARIATIONS
    CANONICAL_PROMPT = CANONICAL_PROMPT
    PROMPT_PARAPHRASES = PROMPT_PARAPHRASES

    def __init__(
        self,
        variation: str | Sequence[str] = "baseline",
        variation_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._tracking = False
        self.track: dict[str, Any] = {}
        self.zone_xy: np.ndarray | None = None
        self.start_hand_xy: np.ndarray | None = None
        self.in_hand_info: dict[str, Any] = {}
        super().__init__(variation=variation, variation_overrides=variation_overrides, **kwargs)

    # ----------------------- Scene -----------------------

    def _load_model(self) -> None:
        super()._load_model()
        if self.variation_config.get("target_zone"):
            # Visual-only marker body (no collision), moved to a fresh spot at every reset.
            zone = new_body(name="putdown_zone", pos=(0, 0, self.table_offset[2] + 0.0005))
            zone.append(
                new_geom(
                    name="putdown_zone_g",
                    type="box",
                    size=(ZONE_HALF_SIZE_M, ZONE_HALF_SIZE_M, 0.0005),
                    rgba=ZONE_RGBA,
                    contype=0,
                    conaffinity=0,
                    group=1,
                )
            )
            self.model.worldbody.append(zone)

    def _setup_references(self) -> None:
        super()._setup_references()
        sim = self.sim
        self._cube_geom_ids = {sim.model.geom_name2id(g) for g in self.cube.contact_geoms}
        gripper = self.robots[0].gripper["right"]
        self._gripper_geom_ids = {sim.model.geom_name2id(g) for g in gripper.contact_geoms}
        self._table_geom_ids = {sim.model.geom_name2id("table_collision")}
        self._cube_joint = self.cube.joints[0]
        self._cube_qvel_addr = sim.model.get_joint_qvel_addr(self._cube_joint)[0]
        self._zone_body_id = (
            sim.model.body_name2id("putdown_zone") if self.variation_config.get("target_zone") else None
        )

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self._tracking = False
        self.track = {}

    # ----------------------- In-hand start -----------------------

    def _cube_half_sizes(self) -> np.ndarray:
        size = np.asarray(self.cube.size, dtype=np.float64)
        if isinstance(self.cube, CylinderObject):
            return np.array([size[0], size[0], size[1]])
        return size

    def start_in_hand(self, rng: np.random.Generator | None = None) -> dict[str, Any]:
        """Re-pose the arm with the cube grasped and lifted (call after reset()). Returns the
        final arm joints and the sampled start pose."""
        rng = self.rng if rng is None else rng
        robot = self.robots[0]
        sim = self.sim
        table_z = float(self.table_offset[2])
        spawn_xy = np.array(sim.data.body_xpos[self.cube_body_id][:2])
        arm_qpos = list(robot._ref_joint_pos_indexes)
        q_init = np.array(sim.data.qpos[arm_qpos])
        distractor_xy = [np.array(sim.data.body_xpos[b][:2]) for b in self._distractor_body_ids]
        site_id = robot.eef_site_id["right"]

        def step_closed(joints: np.ndarray) -> None:
            self.step(np.concatenate([joints, [1.0]]), skip_render_images=True)

        last = None
        for attempt in range(IN_HAND_ATTEMPTS):
            hand_xy = spawn_xy + rng.uniform(-HAND_XY_JITTER_M, HAND_XY_JITTER_M, size=2)
            for d in distractor_xy:  # push the start out of a distractor's way
                gap = hand_xy - d
                if np.linalg.norm(gap) < DISTRACTOR_CLEARANCE_M:
                    hand_xy = d + gap / max(np.linalg.norm(gap), 1e-6) * DISTRACTOR_CLEARANCE_M
            height = rng.uniform(*HAND_HEIGHT_RANGE_M)
            yaw = rng.uniform(*HAND_YAW_RANGE_RAD)
            hand_pos = np.array([hand_xy[0], hand_xy[1], table_z + height])
            hand_mat = yaw_matrix(yaw) @ TOP_DOWN_SITE_MAT
            cube_quat_wxyz = T.convert_quat(T.mat2quat(yaw_matrix(yaw)), to="wxyz")
            last = grasp_object_in_hand(
                sim,
                arm_qpos_indexes=arm_qpos,
                arm_dof_indexes=list(robot._ref_joint_vel_indexes),
                arm_joint_ids=list(robot.joint_indexes),
                finger_qpos_indexes=list(robot._ref_gripper_joint_pos_indexes["right"]),
                finger_open_qpos=FINGER_OPEN_QPOS,
                site_id=site_id,
                object_joint=self._cube_joint,
                object_body_id=self.cube_body_id,
                hand_pos=hand_pos,
                hand_mat=hand_mat,
                object_quat_wxyz=cube_quat_wxyz,
                q_init=q_init,
                step_closed=step_closed,
                is_grasped=lambda: self._check_grasp(gripper=robot.gripper, object_geoms=self.cube),
            )
            if last.ok:
                self.timestep = 0
                self.done = False
                self.start_hand_xy = hand_xy
                self._place_zone(rng, hand_xy)
                self.in_hand_info = {
                    "attempts": attempt + 1,
                    "hand_pos": hand_pos,
                    "yaw": float(yaw),
                    "height": float(height),
                    "object_offset_m": last.object_offset_m,
                }
                self.begin_tracking()
                # The settle steps skipped rendering: refresh every observable (camera included).
                self._update_observables(force=True)
                return {"joints": np.array(sim.data.qpos[arm_qpos]), **self.in_hand_info}
        raise RuntimeError(f"in-hand reset failed after {IN_HAND_ATTEMPTS} attempts: {last and last.reason}")

    def _place_zone(self, rng: np.random.Generator, hand_xy: np.ndarray) -> None:
        if self._zone_body_id is None:
            self.zone_xy = None
            return
        centre = np.array(self.table_offset[:2])
        for _ in range(100):
            xy = centre + np.array([rng.uniform(*ZONE_X_RANGE), rng.uniform(*ZONE_Y_RANGE)])
            if np.linalg.norm(xy - hand_xy) >= ZONE_MIN_DIST_M:
                break
        self.zone_xy = xy
        self.sim.model.body_pos[self._zone_body_id][:2] = xy
        self.sim.forward()

    # ----------------------- Drop tracking -----------------------

    def begin_tracking(self) -> None:
        self.track = {
            "start_height_m": self._height_above_rest(),
            "max_unsupported_height_m": 0.0,
            "max_impact_speed_mps": 0.0,
            "peak_down_speed_mps": 0.0,
            "touched_table": False,
        }
        self._prev_table = self._cube_contacts()[1]
        self._tracking = True

    def _cube_contacts(self) -> tuple[bool, bool, bool]:
        """(touching gripper, touching table, touching anything else)."""
        gripper = table = other = False
        data = self.sim.data
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self._cube_geom_ids:
                o = g2
            elif g2 in self._cube_geom_ids:
                o = g1
            else:
                continue
            if o in self._gripper_geom_ids:
                gripper = True
            elif o in self._table_geom_ids:
                table = True
            else:
                other = True
        return gripper, table, other

    def _support_half_height(self) -> tuple[float, float]:
        """(half-size along the cube axis closest to vertical, |cos| of that axis to z)."""
        rot = np.array(self.sim.data.body_xmat[self.cube_body_id]).reshape(3, 3)
        halves = self._cube_half_sizes()
        if isinstance(self.cube, CylinderObject):
            return float(halves[2]), float(abs(rot[2, 2]))
        axis = int(np.argmax(np.abs(rot[2, :])))
        return float(halves[axis]), float(abs(rot[2, axis]))

    def _height_above_rest(self) -> float:
        half, _ = self._support_half_height()
        return float(self.sim.data.body_xpos[self.cube_body_id][2] - self.table_offset[2] - half)

    def _pre_action(self, action, policy_step=False):
        super()._pre_action(action, policy_step)
        if self._tracking:
            self._track_substep()

    def _track_substep(self) -> None:
        gripper, table, other = self._cube_contacts()
        vz = float(self.sim.data.qvel[self._cube_qvel_addr + 2])
        tr = self.track
        tr["peak_down_speed_mps"] = max(tr["peak_down_speed_mps"], -vz)
        if not (gripper or table or other):
            tr["max_unsupported_height_m"] = max(tr["max_unsupported_height_m"], self._height_above_rest())
        if table and not self._prev_table:
            tr["max_impact_speed_mps"] = max(tr["max_impact_speed_mps"], -vz)
        if table:
            tr["touched_table"] = True
        self._prev_table = table

    # ----------------------- Success / reward -----------------------

    def putdown_status(self) -> dict[str, Any]:
        """Every term of the success check, for logging and tests."""
        sim = self.sim
        gripper_contact, table_contact, _ = self._cube_contacts()
        _, cos_up = self._support_half_height()
        height = self._height_above_rest()
        cube_pos = np.array(sim.data.body_xpos[self.cube_body_id])
        site_pos = np.array(sim.data.site_xpos[self.robots[0].eef_site_id["right"]])
        speed = float(np.linalg.norm(sim.data.qvel[self._cube_qvel_addr : self._cube_qvel_addr + 3]))
        tr = self.track or {}
        status = {
            "height_above_rest_m": height,
            "on_table": bool(table_contact and height <= RESTING_SLACK_M),
            "flat": bool(cos_up >= np.cos(np.deg2rad(MAX_TILT_DEG))),
            "at_rest": speed <= REST_SPEED_MPS,
            "held": bool(self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.cube)),
            "gripper_contact": bool(gripper_contact),
            "clearance_m": float(np.linalg.norm(site_pos - cube_pos)),
            "max_unsupported_height_m": float(tr.get("max_unsupported_height_m", 0.0)),
            "max_impact_speed_mps": float(tr.get("max_impact_speed_mps", 0.0)),
            "peak_down_speed_mps": float(tr.get("peak_down_speed_mps", 0.0)),
            "start_height_m": float(tr.get("start_height_m", 0.0)),
        }
        status["released"] = not status["held"] and not status["gripper_contact"]
        status["dropped"] = (
            status["max_unsupported_height_m"] > MAX_DROP_M
            or status["max_impact_speed_mps"] > MAX_IMPACT_SPEED_MPS
        )
        if self.zone_xy is not None:
            offset = np.abs(cube_pos[:2] - self.zone_xy)
            status["in_zone"] = bool(np.all(offset <= ZONE_HALF_SIZE_M))
        return status

    def _check_success(self) -> bool:
        s = self.putdown_status()
        return (
            s["on_table"]
            and s["flat"]
            and s["at_rest"]
            and s["released"]
            and s["clearance_m"] >= CLEARANCE_M
            and not s["dropped"]
            and s.get("in_zone", True)
        )

    def reward(self, action=None) -> float:
        if not self.track:
            return 0.0
        if self._check_success():
            return 1.0
        s = self.putdown_status()
        if s["dropped"]:
            return 0.0
        start = max(s["start_height_m"], 1e-6)
        lowered = float(np.clip((start - s["height_above_rest_m"]) / start, 0.0, 1.0))
        resting = s["on_table"] and s["flat"] and s.get("in_zone", True)
        return 0.25 * lowered + 0.25 * resting + 0.25 * (resting and s["released"])


class FrankaRobosuiteCubePutdownVariantsLowLevel(FrankaRobosuiteCubeLiftVariantsLowLevel):
    """cube_lifting's wrapper (same control/observation interface, cube pose "primary"), with
    the episode starting from the in-hand state: gripper closed on the lifted cube."""

    VARIANTS_ENV_CLS = PutdownVariants

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        _, info = super().reset(seed=seed, options=options)
        start = self.robosuite_env.start_in_hand()
        self._current_joints = np.array(start["joints"], dtype=np.float64)
        self._gripper_fraction = 0.0
        self._step_count = 0
        self._sim_step_count = 0
        obs = self.get_observation()
        self.gripper_link_wxyz_xyz = np.concatenate(
            [
                self.robosuite_env.sim.data.xquat[self.gripper_link_idx],
                self.robosuite_env.sim.data.xpos[self.gripper_link_idx],
            ]
        )
        return obs, info

    def compute_reward(self) -> float:
        return float(self.robosuite_env.reward(action=None))

    def task_completed(self) -> bool:
        return bool(self.robosuite_env._check_success())


__all__ = ["PutdownVariants", "FrankaRobosuiteCubePutdownVariantsLowLevel", "VARIATIONS"]
