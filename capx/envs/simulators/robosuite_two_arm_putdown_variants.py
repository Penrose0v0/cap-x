"""two_arm_putdown: the reverse of two_arm_lift. The episode starts in the lift task's success
state -- both arms grip the pot's two handles and hold it level in the air -- and the pot has
to be lowered level onto the table together, released by both grippers, and both arms moved
away from it.

Built on TwoArmLiftVariants (robosuite_two_arm_lift_variants.py), so every two_arm_lift preset
(colour, lighting, object/robot position, distractor, pot swap, language paraphrase,
compound_hard, camera orbits, action_noise_* / action_bias_*) applies unchanged; only lift's
own difficulty knob `harder_lift` is dropped (it changes lift's success check).

In-hand reset (`reset()`): the pot is placed by lift's own sampler, then raised by a random
lift height (pot bottom LIFT_HEIGHT_RANGE_M above the table) at the same xy and yaw. Each
arm's joints are solved with a damped-least-squares IK on the MuJoCo model so its grip site
sits on its handle's bar (arm 0 on handle 0, arm 1 on handle 1), top-down with the fingers
closing across the bar. The fingers close while the pot is pinned in place, then the pin is
released and the grasp settles under gravity; a reset is re-drawn if either grasp did not
take (both fingerpads touching the handle) or the pot sagged/tilted. Episode trackers are
cleared after the settle, so nothing from the reset counts.

Success (`putdown_status()` has every term):
  - resting: pot bottom within RESTING_HEIGHT_M of the table, touching the table, nearly
    still (speed < RESTING_SPEED_MPS), tilt < FINAL_TILT_MAX_DEG;
  - released: no robot geom (arm links or gripper) touches the pot;
  - cleared: each gripper's grip site at least CLEAR_DIST_M from its pot handle;
  - near its spawn spot: pot xy within MAX_XY_DRIFT_M of where it was held at reset
    (rejects carrying / sliding it across the table instead of putting it down);
  - over the whole episode (tracked every physics substep, 500 Hz):
      * not tipped: tilt never above MAX_TILT_DEG (rejects lowering one side first);
      * not dropped: never fewer than two grippers on the pot while its bottom is more than
        AIR_RELEASE_HEIGHT_M above the table (for longer than AIR_RELEASE_SUBSTEPS, a
        contact flicker), i.e. no letting go in the air with either hand; and the pot's
        speed when it touches the table never above MAX_TOUCHDOWN_SPEED_MPS;
      * not thrown: pot speed never above MAX_SPEED_MPS.

Reward: 1.0 on success. Otherwise 0 if an episode-long check is already violated
(dropped / tipped / thrown), else 0.4 x lowering progress (fraction of the reset lift
height removed) + 0.2 resting + 0.2 released + 0.2 cleared, capped at 0.9.
"""

from __future__ import annotations

from typing import Any, Sequence

import mujoco
import numpy as np
import robosuite.utils.transform_utils as T

from capx.envs.simulators.variant_dynamic import is_moving_target_preset
from capx.envs.simulators.robosuite_two_arm_lift_variants import (
    VARIATIONS as _LIFT_VARIATIONS,
    RobosuiteTwoArmLiftVariantsEnv,
    TwoArmLiftVariants,
)

# Pot bottom above the table at reset. two_arm_lift succeeds above 0.10 m.
LIFT_HEIGHT_RANGE_M = (0.12, 0.18)
# Grip site this far below the handle site (bar centre): a slightly deeper top-down grasp.
GRASP_DEPTH_M = 0.005
# Reset settle: control steps (20 Hz) with the pot pinned while the fingers close, then free.
CLOSE_STEPS = 12
SETTLE_STEPS = 10
MAX_RESET_ATTEMPTS = 8

# Success thresholds (measured, see docs/two-arm-putdown.md).
RESTING_HEIGHT_M = 0.01
RESTING_SPEED_MPS = 0.05
FINAL_TILT_MAX_DEG = 8.0
CLEAR_DIST_M = 0.10
MAX_XY_DRIFT_M = 0.10
MAX_TILT_DEG = 15.0
MAX_TOUCHDOWN_SPEED_MPS = 0.30
MAX_SPEED_MPS = 1.0
AIR_RELEASE_HEIGHT_M = 0.02
AIR_RELEASE_SUBSTEPS = 25

CANONICAL_PROMPT = (
    "Both Panda arms are holding the pot up by its handles. Lower it together onto the table, "
    "keep it level, then let go with both grippers and move both arms away."
)
PROMPT_PARAPHRASES = [
    CANONICAL_PROMPT,
    "Coordinate both arms to set the lifted pot back down on the table level, then release it and back off.",
    "The two arms hold the pot in the air: put it down gently on the table, open both grippers and retract.",
    "Lower the pot the arms are holding until it rests on the table, release both handles and move the arms clear.",
]

# two_arm_lift's own difficulty knobs are dropped: harder_lift (it changes lift's success
# check), and the moving_target_* presets (the pot starts in both hands here and cannot be
# carried by the hidden slab).
VARIATIONS: dict[str, dict[str, Any]] = {
    name: cfg
    for name, cfg in _LIFT_VARIATIONS.items()
    if name != "harder_lift" and not is_moving_target_preset(name)
}


def _tilt_deg(quat_xyzw: np.ndarray) -> float:
    z = T.quat2mat(quat_xyzw)[:, 2]
    return float(np.degrees(np.arccos(np.clip(z[2], -1.0, 1.0))))


class TwoArmPutdownVariants(TwoArmLiftVariants):
    """TwoArmLiftVariants starting with the pot held aloft by both arms; put-down success."""

    PRESETS = VARIATIONS
    CANONICAL_PROMPT = CANONICAL_PROMPT
    PROMPT_PARAPHRASES = PROMPT_PARAPHRASES

    def __init__(
        self,
        variation: str | Sequence[str] = "baseline",
        variation_overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._pin_pot_qpos: np.ndarray | None = None
        self._tracking = False
        self._held_joint_targets: list[np.ndarray] = []
        self.reset_info: dict[str, Any] = {}
        self._reset_trackers()
        super().__init__(variation=variation, variation_overrides=variation_overrides, **kwargs)

    # ----------------------- References -----------------------

    def _setup_references(self) -> None:
        super()._setup_references()
        model = self.sim.model
        self._pot_geom_ids = {model.geom_name2id(g) for g in self.pot.contact_geoms}
        self._handle_geom_ids = [
            {model.geom_name2id(g) for g in self.pot.handle0_geoms},
            {model.geom_name2id(g) for g in self.pot.handle1_geoms},
        ]
        self._gripper_geom_ids = []
        self._robot_geom_ids: set[int] = set()
        for robot in self.robots:
            gripper_ids = {model.geom_name2id(g) for g in robot.gripper["right"].contact_geoms}
            self._gripper_geom_ids.append(gripper_ids)
            self._robot_geom_ids |= gripper_ids
            self._robot_geom_ids |= {model.geom_name2id(g) for g in robot.robot_model.contact_geoms}
        self._table_geom_ids = {
            i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith("table")
        }
        self._pot_joint = self.pot.joints[0]
        self._pot_body_id = model.body_name2id(self.pot.root_body)

    # ----------------------- In-hand reset -----------------------

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self.sim.forward()
        pot_qpos = np.array(self.sim.data.get_joint_qpos(self._pot_joint), dtype=np.float64)
        lift = float(self.rng.uniform(*LIFT_HEIGHT_RANGE_M))
        pot_qpos[2] += lift
        self.sim.data.set_joint_qpos(self._pot_joint, pot_qpos)
        self.sim.data.set_joint_qvel(self._pot_joint, np.zeros(6))
        self.sim.forward()
        self._pin_pot_qpos = pot_qpos
        self._held_joint_targets = []
        ok = True
        for i, robot in enumerate(self.robots):
            q = self._grasp_joints(i)
            if q is None:
                ok = False
                q = np.array(robot.init_qpos, dtype=np.float64)
            self.sim.data.qpos[robot._ref_joint_pos_indexes] = q
            self.sim.data.qvel[robot._ref_joint_vel_indexes] = 0.0
            # Fingers wide open so they straddle the bar.
            self.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]] = [0.04, -0.04]
            self._held_joint_targets.append(q)
        self.sim.forward()
        self.reset_info = {"lift_height_m": lift, "ik_ok": ok, "spawn_xy": pot_qpos[:2].copy()}

    def _handle_target(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Grip-site target for arm i on handle i: bar centre, z down, fingers across the bar."""
        site = self.handle0_site_id if i == 0 else self.handle1_site_id
        pos = np.array(self.sim.data.site_xpos[site], dtype=np.float64)
        pos[2] -= GRASP_DEPTH_M
        pot_rot = np.array(self.sim.data.body_xmat[self._pot_body_id]).reshape(3, 3)
        axis = pot_rot[:, 1].copy()  # handles sit on the pot's local +-y
        axis[2] = 0.0
        axis /= np.linalg.norm(axis) + 1e-12
        z = np.array([0.0, 0.0, -1.0])
        # Grip-site frame: x = finger-closing axis, z = approach. Two mirror choices of x; pick
        # the one closer to the arm's current (init) hand orientation, the other is a 180 deg
        # wrist turn.
        robot = self.robots[i]
        cur = np.array(self.sim.data.site_xmat[robot.eef_site_id["right"]]).reshape(3, 3)
        x = axis if np.dot(axis, cur[:, 0]) >= 0 else -axis
        y = np.cross(z, x)
        return pos, np.column_stack([x, y, z])

    def _grasp_joints(self, i: int) -> np.ndarray | None:
        """Damped-least-squares IK of arm i's grip site onto its handle target."""
        robot = self.robots[i]
        m, d = self.sim.model._model, self.sim.data._data
        qpos_idx = np.array(robot._ref_joint_pos_indexes)
        dof_idx = np.array(robot._ref_joint_vel_indexes)
        jnt_ids = [self.sim.model.joint_name2id(n) for n in robot.robot_joints]
        lo, hi = self.sim.model.jnt_range[jnt_ids, 0], self.sim.model.jnt_range[jnt_ids, 1]
        site_id = robot.eef_site_id["right"]
        saved = d.qpos.copy()
        d.qpos[qpos_idx] = robot.init_qpos
        mujoco.mj_forward(m, d)
        target_pos, target_rot = self._handle_target(i)
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        q = np.array(robot.init_qpos, dtype=np.float64)
        result = None
        for _ in range(300):
            d.qpos[qpos_idx] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            cur_pos = d.site_xpos[site_id].copy()
            cur_rot = d.site_xmat[site_id].reshape(3, 3)
            err_p = target_pos - cur_pos
            err_r = 0.5 * sum(np.cross(cur_rot[:, k], target_rot[:, k]) for k in range(3))
            if np.linalg.norm(err_p) < 5e-4 and np.linalg.norm(err_r) < 5e-3:
                result = q.copy()
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, site_id)
            J = np.vstack([jacp[:, dof_idx], jacr[:, dof_idx]])
            e = np.concatenate([err_p, err_r])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo + 1e-3, hi - 1e-3)
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)
        return result

    def _hold_action(self, gripper: float) -> np.ndarray:
        return np.concatenate([np.concatenate([q, [gripper]]) for q in self._held_joint_targets])

    def reset(self):
        self._tracking = False
        for attempt in range(MAX_RESET_ATTEMPTS):
            super().reset()
            ok = self.reset_info.get("ik_ok", False)
            if ok:
                for _ in range(CLOSE_STEPS):
                    self.step(self._hold_action(1.0))
                self._pin_pot_qpos = None
                for _ in range(SETTLE_STEPS):
                    self.step(self._hold_action(1.0))
                ok = self._grasp_ok()
            self.reset_info["attempts"] = attempt + 1
            if ok:
                break
        self._pin_pot_qpos = None
        self.timestep = 0
        self.cur_time = 0
        self.done = False
        self._reset_trackers()
        self._tracking = True
        self.reset_info["start_xy"] = np.array(self.sim.data.body_xpos[self._pot_body_id][:2])
        self.reset_info["start_height_m"] = self._pot_elevation()
        self.reset_info["grasp_ok"] = bool(ok)
        return self._get_observations(force_update=True)

    def _grasp_ok(self) -> bool:
        grips = [
            self._check_grasp(gripper=self.robots[i].gripper, object_geoms=h)
            for i, h in enumerate((self.pot.handle0_geoms, self.pot.handle1_geoms))
        ]
        return all(grips) and self._pot_elevation() > 0.10 and self._pot_tilt() < 5.0

    # ----------------------- Episode tracking -----------------------

    def _reset_trackers(self) -> None:
        self.max_tilt_deg = 0.0
        self.peak_speed_mps = 0.0
        self.max_touchdown_speed_mps = 0.0
        self.released_in_air = False
        self._air_release_run = 0
        self._prev_table_contact = False
        self._prev_speed = 0.0

    def _pre_action(self, action, policy_step=False):
        super()._pre_action(action, policy_step)
        if self._pin_pot_qpos is not None:
            self.sim.data.set_joint_qpos(self._pot_joint, self._pin_pot_qpos)
            self.sim.data.set_joint_qvel(self._pot_joint, np.zeros(6))
        if self._tracking:
            self._track()

    def _pot_contacts(self) -> tuple[bool, bool, bool, bool]:
        """(touches table, gripper0 touches, gripper1 touches, any robot geom touches)."""
        table = g0 = g1 = robot = False
        data = self.sim.data
        for k in range(data.ncon):
            c = data.contact[k]
            a, b = c.geom1, c.geom2
            if a in self._pot_geom_ids:
                other = b
            elif b in self._pot_geom_ids:
                other = a
            else:
                continue
            if other in self._table_geom_ids:
                table = True
            if other in self._robot_geom_ids:
                robot = True
            if other in self._gripper_geom_ids[0]:
                g0 = True
            if other in self._gripper_geom_ids[1]:
                g1 = True
        return table, g0, g1, robot

    def _pot_velocity(self) -> np.ndarray:
        return np.array(self.sim.data.get_joint_qvel(self._pot_joint)[:3], dtype=np.float64)

    def _pot_tilt(self) -> float:
        return _tilt_deg(self._pot_quat)

    def _pot_elevation(self) -> float:
        bottom = self.sim.data.site_xpos[self.pot_center_id][2] - self.pot.top_offset[2]
        return float(bottom - self.sim.data.site_xpos[self.table_top_id][2])

    def _track(self) -> None:
        speed = float(np.linalg.norm(self._pot_velocity()))
        self.max_tilt_deg = max(self.max_tilt_deg, self._pot_tilt())
        self.peak_speed_mps = max(self.peak_speed_mps, speed)
        table, g0, g1, _ = self._pot_contacts()
        if table and not self._prev_table_contact:
            self.max_touchdown_speed_mps = max(self.max_touchdown_speed_mps, self._prev_speed, speed)
        self._prev_table_contact = table
        self._prev_speed = speed
        # Let go in the air: fewer than two grippers on the pot while it is clear of the table,
        # for longer than a contact flicker.
        if int(g0) + int(g1) < 2 and self._pot_elevation() > AIR_RELEASE_HEIGHT_M:
            self._air_release_run += 1
            if self._air_release_run >= AIR_RELEASE_SUBSTEPS:
                self.released_in_air = True
        else:
            self._air_release_run = 0

    # ----------------------- Success / reward -----------------------

    def putdown_status(self) -> dict[str, Any]:
        """Every term of the success check, for logging and tests."""
        table, _, _, robot = self._pot_contacts()
        elevation = self._pot_elevation()
        speed = float(np.linalg.norm(self._pot_velocity()))
        tilt = self._pot_tilt()
        grip_sites = [self.sim.data.site_xpos[r.eef_site_id["right"]] for r in self.robots]
        handles = [self._handle0_xpos, self._handle1_xpos]
        clear = [float(np.linalg.norm(g - h)) for g, h in zip(grip_sites, handles)]
        start_xy = self.reset_info.get("start_xy")
        pot_xy = np.array(self.sim.data.body_xpos[self._pot_body_id][:2])
        drift = float(np.linalg.norm(pot_xy - start_xy)) if start_xy is not None else 0.0
        resting = (
            elevation <= RESTING_HEIGHT_M and table and speed < RESTING_SPEED_MPS and tilt < FINAL_TILT_MAX_DEG
        )
        return {
            "elevation_m": elevation,
            "on_table_contact": table,
            "speed_mps": speed,
            "tilt_deg": tilt,
            "resting": bool(resting),
            "robot_touching": robot,
            "released": not robot,
            "gripper_handle_dist_m": clear,
            "cleared": all(c >= CLEAR_DIST_M for c in clear),
            "xy_drift_m": drift,
            "near_spawn": drift <= MAX_XY_DRIFT_M,
            "max_tilt_deg": self.max_tilt_deg,
            "peak_speed_mps": self.peak_speed_mps,
            "max_touchdown_speed_mps": self.max_touchdown_speed_mps,
            "released_in_air": self.released_in_air,
            "tipped": self.max_tilt_deg > MAX_TILT_DEG,
            "dropped": self.released_in_air or self.max_touchdown_speed_mps > MAX_TOUCHDOWN_SPEED_MPS,
            "too_fast": self.peak_speed_mps > MAX_SPEED_MPS,
        }

    def _check_success(self) -> bool:
        if not self._tracking:
            return False
        s = self.putdown_status()
        return (
            s["resting"]
            and s["released"]
            and s["cleared"]
            and s["near_spawn"]
            and not s["tipped"]
            and not s["dropped"]
            and not s["too_fast"]
        )

    def reward(self, action=None) -> float:
        if not self._tracking:
            return 0.0
        s = self.putdown_status()
        if s["tipped"] or s["dropped"] or s["too_fast"]:
            return 0.0
        if self._check_success():
            return 1.0
        start = max(float(self.reset_info.get("start_height_m", 0.15)), 1e-3)
        progress = float(np.clip(1.0 - max(s["elevation_m"], 0.0) / start, 0.0, 1.0))
        r = 0.4 * progress + 0.2 * s["resting"] + 0.2 * s["released"] + 0.2 * s["cleared"]
        return float(min(r, 0.9))


class RobosuiteTwoArmPutdownVariantsEnv(RobosuiteTwoArmLiftVariantsEnv):
    """Same bimanual control/observation interface as the two_arm_lift variants wrapper; the
    grippers start closed (they hold the pot), so the wrapper's gripper targets do too."""

    VARIANTS_ENV_CLS = TwoArmPutdownVariants

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self._gripper_fraction_0 = 0.0
        self._gripper_fraction_1 = 0.0
        return super().reset(seed=seed, options=options)

    def compute_reward(self) -> float:
        return float(self.robosuite_env.reward(action=None))

    def task_completed(self) -> bool:
        return bool(self.robosuite_env._check_success())


__all__ = [
    "TwoArmPutdownVariants",
    "RobosuiteTwoArmPutdownVariantsEnv",
    "VARIATIONS",
]
