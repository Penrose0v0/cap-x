"""two_arm_handback: the reverse of two_arm_handover. Arm 1 starts holding the hammer by its
handle in the air (the handover's end state); Arm 0 has to take it back, Arm 1 lets go, and
Arm 0 puts the hammer down on the table, after which both arms move clear.

Built on TwoArmHandoverVariants (robosuite_handover_variants.py), so every two_arm_handover
preset (colour, lighting, robot/object position, distractor, mallet swap, paraphrase,
compound_hard, camera orbits, action_noise_* / action_bias_*, harder_handover) applies
unchanged. What differs:

  - Reset: after the handover's own reset (which still samples the hammer, its size, the
    distractors and the object-position preset), Arm 1's joints are solved (damped
    least-squares IK on the MuJoCo model) for a randomised hold pose at the handover height,
    the hammer is put between its fingers with a randomised grip point along the handle, and
    the arm holds while the gripper closes and the hammer settles. A sample whose settled
    state is not a firm Arm-1 handle grasp in the air is redrawn.
  - Episode tracking (grasps every control step; contacts and speed every physics substep):
      * mutual: Arm 0 grasps the handle while Arm 1 still grasps the handle, hammer above
        the handover height threshold;
      * solo: after `mutual`, Arm 0 holds the handle alone (Arm 1 not touching the hammer),
        hammer still above the threshold;
      * peak speed of the hammer while no robot geom touches it (a drop or throw), and the
        longest stretch with the hammer touching nothing at all (free fall).
  - Success: mutual and solo were seen; the hammer now rests on the table (touching the
    table, handle centre low, tilt small, nearly still); no part of either robot touches it;
    both grippers are clear of it; and no drop was seen (unheld peak speed above
    `MAX_FREE_SPEED_MPS`, or the hammer touching nothing for longer than `MAX_AIRBORNE_S`).
  - Reward: 0.25 per stage reached (mutual, solo, put down on the table released without a
    drop), 1.0 on success.

The laziest program (Arm 1 opens its gripper) never produces `mutual`, and the hammer falls
into the gap between the arms. Thresholds and the measurements behind them are documented
in docs/two-arm-handback.md.
"""

from __future__ import annotations

from typing import Any, Sequence

import mujoco
import numpy as np
from robosuite.utils.mjcf_utils import find_elements

from capx.envs.simulators.robosuite_handover_variants import (
    VARIATIONS as _HANDOVER_VARIATIONS,
    RobosuiteHandoverVariantsEnv,
    TwoArmHandoverVariants,
)
from capx.envs.simulators.variant_dynamic import is_moving_target_preset

# ----------------------------- In-hand reset -----------------------------
# Arm 1's hold pose, in robot0's base frame (the frame of the task API). Centred on where
# heuristics/two_arm_handover/solver_s3*.py leaves the hammer (gripper1 eef body at
# x 0.91-0.93, z 0.195; handle centre ~0.32 m above the table top).
HOLD_X_M = 0.92
HOLD_X_JITTER_M = 0.015
HOLD_Z_RANGE_M = (0.18, 0.21)
# Hold y follows the hammer's sampled table position (world x -> base0 -y), scaled down so
# the object_position_shift preset still shifts the start; baseline gives y in +-0.06.
HOLD_Y_SCALE = 0.6
HOLD_YAW_JITTER_RAD = 0.08
# gripper1_right_eef orientation in base0 when gripping from above with the fingers closing
# along base0 Y (measured at the end of the forward solver; wxyz).
HOLD_EEF_WXYZ_B0 = np.array([0.0, 0.70710678, -0.70710678, 0.0])
# Hammer body pose relative to gripper1_right_eef: handle axis along the eef y axis, head
# toward Arm 0; translation = grip offset of the handle centre along that axis.
HAMMER_IN_EEF_WXYZ = np.array([0.5, -0.5, -0.5, -0.5])
GRIP_OFFSET_RANGE_M = (0.045, 0.075)  # forward solver ends at 0.046-0.079
GRIP_END_MARGIN_M = 0.03  # Arm 1's fingers stay this far inside the handle tip
HOLD_TILT_JITTER_RAD = 0.06  # hammer pitch in the fingers (about the closing axis)
# Nominal Arm 1 joints at the hold pose (forward solver end state, seed 0): the IK seed.
ARM1_HOLD_Q0 = np.array([0.0579, 0.6203, 0.0951, -1.5086, -0.065, 2.1231, 0.9551])
SETTLE_CONTROL_STEPS = 20
# Hammer handle contact. Upstream it is condim 3 (no torsional friction), and a pinch grasp's
# closing axis is exactly the axis gravity twists a horizontally held hammer about, so the
# head swings down in Arm 1's fingers (tilt 0.16 -> 1.1 rad in 18 s, measured). condim 4
# with the pads' torsional friction (0.05) only halves the creep (soft contacts); 0.5 on the
# handle holds it (0.07 -> 0.09 rad in 16 s, seed 0, the longest handle).
HANDLE_CONDIM = 4
HANDLE_TORSIONAL_FRICTION = 0.5
RESET_ATTEMPTS = 8

# ----------------------------- Success thresholds -----------------------------
# Hammer resting on the table, measured after the forward task's own reset settles
# (seeds 0-3): handle centre 0.034-0.044 m above the table top, tilt 0.17-0.28 rad (the
# head props one end up). Slack on both for a hammer put down on its other side.
REST_MAX_HANDLE_HEIGHT_M = 0.07
REST_MAX_TILT_RAD = 0.45
REST_MAX_SPEED_MPS = 0.05
# A gripper "moved away": its grip site at least this far from the handle centre, the
# handle tip and the head.
CLEAR_DISTANCE_M = 0.08
# Drop / throw guards (docs/two-arm-handback.md has the measurements):
#  - peak hammer speed while no gripper touches it. A put-down released with the head on the
#    table pivots onto its resting pose at up to ~0.35 m/s; free fall reaches 0.77 m/s after
#    3 cm and 0.99 m/s after 5 cm.
#  - longest stretch with the hammer touching nothing at all (checked every physics
#    substep). Held or resting it always touches something; 0.05 s of free fall is a 1.2 cm
#    drop.
MAX_FREE_SPEED_MPS = 0.75
# The speed guard starts counting once no robot geom has touched the hammer for this long
# (filters single-substep contact flicker while the hammer is carried fast in the fingers).
UNHELD_GRACE_S = 0.02
MAX_AIRBORNE_S = 0.05

CANONICAL_PROMPT = (
    "Arm 1 is holding the hammer by its handle. Arm 0 should take the hammer back by its "
    "handle, Arm 1 should let go, then Arm 0 should put the hammer down on the table and both "
    "arms should move away. Quaternions are WXYZ."
)
PROMPT_PARAPHRASES = [
    CANONICAL_PROMPT,
    "Hand the hammer back from Arm 1 to Arm 0: Arm 0 grips the handle, Arm 1 releases, and "
    "Arm 0 sets the hammer down on the table before both arms retreat. Quaternions are WXYZ.",
    "Arm 0 takes the hammer from Arm 1 by the handle, Arm 1 opens its gripper, and Arm 0 lays "
    "the hammer on the table and lets go; then move both arms clear. Quaternions are WXYZ.",
    "Transfer the hammer from Arm 1 back to Arm 0 (Arm 0 grasps the handle), then have Arm 0 "
    "place it gently on the table and move both arms away from it. Quaternions are WXYZ.",
]

# Every two_arm_handover preset except the moving_target_* ones (the hammer starts in Arm 1's
# hand, nothing on the table can move). harder_handover keeps its meaning: the handover height
# threshold (here: where the take-back has to happen) rises from 0.10 m to 0.16 m.
VARIATIONS: dict[str, dict[str, Any]] = {
    name: cfg for name, cfg in _HANDOVER_VARIATIONS.items() if not is_moving_target_preset(name)
}


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(q, dtype=np.float64))
    return mat.reshape(3, 3)


def _mat_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, dtype=np.float64).reshape(9))
    return q


class TwoArmHandbackVariants(TwoArmHandoverVariants):
    """TwoArmHandoverVariants with the hammer starting in Arm 1's hand and the handback
    success/reward."""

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
        self._reset_tracking()
        super().__init__(variation=variation, variation_overrides=variation_overrides, **kwargs)

    # ----------------------- Scene -----------------------

    def _load_model(self) -> None:
        super()._load_model()
        handle = find_elements(
            root=self.model.worldbody, tags="geom", attribs={"name": self.hammer.handle_geoms[0]}, return_first=True
        )
        handle.set("condim", str(HANDLE_CONDIM))
        friction = [float(v) for v in handle.get("friction", "1 0.005 0.0001").split()]
        friction[1] = HANDLE_TORSIONAL_FRICTION
        handle.set("friction", " ".join(str(v) for v in friction))

    # ----------------------- References -----------------------

    def _setup_references(self) -> None:
        super()._setup_references()
        model = self.sim.model
        self.hammer_head_geom_id = model.geom_name2id(self.hammer.head_geoms[0])
        self.grip_site_ids = [
            model.site_name2id(robot.gripper["right"].important_sites["grip_site"]) for robot in self.robots
        ]
        self.eef_body_ids = [model.body_name2id(f"gripper{i}_right_eef") for i in range(len(self.robots))]
        self.base0_body_id = model.body_name2id("fixed_mount0_base")
        self.hammer_geom_ids = np.array([model.geom_name2id(name) for name in self.hammer.contact_geoms])
        robot_geoms = []
        for robot in self.robots:
            robot_geoms += list(robot.robot_model.contact_geoms) + list(robot.gripper["right"].contact_geoms)
        self.robot_geom_ids = np.array([model.geom_name2id(name) for name in robot_geoms])

    # ----------------------- In-hand reset -----------------------

    def _reset_internal(self) -> None:
        self._tracking = False
        super()._reset_internal()  # hammer + distractors sampled on the table, presets applied
        # The handover sampler's hammer x (world) is the only randomness the object-position
        # presets act on; it becomes the hold y.
        table_xy = np.array(self.sim.data.body_xpos[self.hammer_body_id][:2])
        for attempt in range(RESET_ATTEMPTS):
            if self._place_hammer_in_arm1(table_xy, attempt):
                break
        else:
            raise RuntimeError("two_arm_handback: could not settle the hammer in Arm 1's grasp")
        self._reset_tracking()
        self._tracking = True

    def _base0_to_world(self, pos_b0: np.ndarray, quat_b0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        base_pos = np.array(self.sim.data.body_xpos[self.base0_body_id])
        base_mat = np.array(self.sim.data.body_xmat[self.base0_body_id]).reshape(3, 3)
        return base_pos + base_mat @ pos_b0, base_mat @ _quat_wxyz_to_mat(quat_b0)

    def _solve_arm_ik(
        self, robot_idx: int, target_pos: np.ndarray, target_mat: np.ndarray, q0: np.ndarray, iters: int = 300
    ) -> tuple[np.ndarray, float]:
        """Damped least-squares IK for robot `robot_idx`'s gripper eef body (world frame).
        Leaves the solution in sim.data.qpos. Returns (joints, final position error)."""
        robot = self.robots[robot_idx]
        m, d = self.sim.model._model, self.sim.data._data
        qadr = np.array(robot._ref_joint_pos_indexes)
        dadr = np.array(robot._ref_joint_vel_indexes)
        jids = np.array(robot._ref_joint_indexes)
        lo, hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
        body = self.eef_body_ids[robot_idx]
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        q = np.clip(np.array(q0, dtype=np.float64), lo, hi)
        err_pos = np.inf
        for _ in range(iters):
            d.qpos[qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            cur_pos = d.xpos[body]
            cur_mat = d.xmat[body].reshape(3, 3)
            e_pos = target_pos - cur_pos
            e_rot = 0.5 * sum(np.cross(cur_mat[:, k], target_mat[:, k]) for k in range(3))
            err_pos = float(np.linalg.norm(e_pos))
            if err_pos < 1e-4 and np.linalg.norm(e_rot) < 1e-3:
                break
            mujoco.mj_jacBody(m, d, jacp, jacr, body)
            jac = np.vstack([jacp[:, dadr], jacr[:, dadr]])
            err = np.concatenate([e_pos, e_rot])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        d.qpos[qadr] = q
        return q, err_pos

    def _place_hammer_in_arm1(self, table_xy: np.ndarray, attempt: int) -> bool:
        rng = self.rng
        sim = self.sim
        robot0, robot1 = self.robots
        # Hold pose in base0. World x of the hammer's table spawn -> base0 -y.
        hold_pos = np.array(
            [
                HOLD_X_M + rng.uniform(-HOLD_X_JITTER_M, HOLD_X_JITTER_M),
                -HOLD_Y_SCALE * float(table_xy[0]),
                rng.uniform(*HOLD_Z_RANGE_M),
            ]
        )
        yaw = rng.uniform(-HOLD_YAW_JITTER_RAD, HOLD_YAW_JITTER_RAD)
        yaw_quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        hold_quat = np.zeros(4)
        mujoco.mju_mulQuat(hold_quat, yaw_quat, HOLD_EEF_WXYZ_B0)
        eef_pos_w, eef_mat_w = self._base0_to_world(hold_pos, hold_quat)

        q0 = ARM1_HOLD_Q0 + (rng.normal(0.0, 0.05, 7) if attempt else 0.0)
        q1, err = self._solve_arm_ik(1, eef_pos_w, eef_mat_w, q0)
        if err > 0.005:
            return False

        # Hammer in the fingers: handle axis along the eef y axis, grip point along the handle.
        half_len = float(self.hammer.handle_length) / 2.0
        offset = float(np.clip(rng.uniform(*GRIP_OFFSET_RANGE_M), 0.02, half_len - GRIP_END_MARGIN_M))
        tilt = rng.uniform(-HOLD_TILT_JITTER_RAD, HOLD_TILT_JITTER_RAD)
        c, s_ = np.cos(tilt), np.sin(tilt)
        tilt_mat = np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])  # about the eef x (closing) axis
        rel_mat = tilt_mat @ _quat_wxyz_to_mat(HAMMER_IN_EEF_WXYZ)
        hammer_pos = eef_pos_w + eef_mat_w @ tilt_mat @ np.array([0.0, offset, 0.0])
        hammer_quat = _mat_to_quat_wxyz(eef_mat_w @ rel_mat)
        sim.data.set_joint_qpos(self.hammer.joints[0], np.concatenate([hammer_pos, hammer_quat]))
        sim.data.set_joint_qvel(self.hammer.joints[0], np.zeros(6))
        # Fingers just touching the handle (finger joint ~ handle radius, measured).
        fingers = np.array(robot1._ref_gripper_joint_pos_indexes["right"])
        r = float(self.hammer.handle_radius)
        sim.data.qpos[fingers] = [r + 0.001, -(r + 0.001)]
        sim.data.qvel[np.array(robot1._ref_joint_vel_indexes)] = 0.0
        sim.forward()

        # Hold both arms where they are, Arm 0 open, Arm 1 closed, and let the grip settle.
        q_arm0 = np.array(sim.data.qpos[robot0._ref_joint_pos_indexes])
        action = np.concatenate([q_arm0, [-1.0], q1, [1.0]])
        for _ in range(SETTLE_CONTROL_STEPS):
            policy_step = True
            for _ in range(int(self.control_timestep / self.model_timestep)):
                if self.lite_physics:
                    sim.step1()
                else:
                    sim.forward()
                TwoArmHandoverVariants._pre_action(self, action, policy_step)
                if self.lite_physics:
                    sim.step2()
                else:
                    sim.step()
                policy_step = False
        sim.forward()
        status = self.handback_status()
        return (
            status["arm1_grasp_handle"]
            and not status["arm0_touch"]
            and status["hammer_height"] > self.height_threshold + 0.05
            and status["speed"] < 0.05
        )

    # ----------------------- Episode tracking -----------------------

    def _reset_tracking(self) -> None:
        self.track: dict[str, Any] = {
            "mutual": False,
            "solo": False,
            "peak_free_speed": 0.0,
            "longest_airborne_s": 0.0,
            "drop_detected": False,
        }
        self._airborne_substeps = 0
        self._unheld_substeps = 0

    def _hammer_speed(self) -> float:
        return float(np.linalg.norm(self.sim.data.get_joint_qvel(self.hammer.joints[0])[:3]))

    def _hammer_contacts(self) -> tuple[bool, bool]:
        """(hammer touches anything, hammer touches a robot), from this substep's contacts."""
        d = self.sim.data._data
        n = d.ncon
        if n == 0:
            return False, False
        g1, g2 = np.asarray(d.contact.geom1[:n]), np.asarray(d.contact.geom2[:n])
        in1, in2 = np.isin(g1, self.hammer_geom_ids), np.isin(g2, self.hammer_geom_ids)
        others = np.concatenate([g2[in1], g1[in2]])
        return bool(len(others)), bool(np.isin(others, self.robot_geom_ids).any())

    def _pre_action(self, action, policy_step=False):
        super()._pre_action(action, policy_step)
        if not self._tracking:
            return
        # Contacts and velocities are current here (after mj_step1).
        touching, robot_touching = self._hammer_contacts()
        self._airborne_substeps = 0 if touching else self._airborne_substeps + 1
        self._unheld_substeps = 0 if robot_touching else self._unheld_substeps + 1
        airborne = self._airborne_substeps * self.model_timestep
        if airborne > self.track["longest_airborne_s"]:
            self.track["longest_airborne_s"] = airborne
        if self._unheld_substeps * self.model_timestep >= UNHELD_GRACE_S:
            speed = self._hammer_speed()
            if speed > self.track["peak_free_speed"]:
                self.track["peak_free_speed"] = speed
        self.track["drop_detected"] = bool(
            self.track["peak_free_speed"] > MAX_FREE_SPEED_MPS or self.track["longest_airborne_s"] > MAX_AIRBORNE_S
        )

    def _post_action(self, action):
        if self._tracking:
            self._update_tracking()
        return super()._post_action(action)

    def _update_tracking(self) -> None:
        s = self.handback_status()
        lifted = s["hammer_height"] > self.height_threshold
        if s["arm0_grasp_handle"] and s["arm1_grasp_handle"] and lifted:
            self.track["mutual"] = True
        if self.track["mutual"] and s["arm0_grasp_handle"] and not s["arm1_touch"] and lifted:
            self.track["solo"] = True

    # ----------------------- Success / reward -----------------------

    def _finger_grasp(self, robot_idx: int, object_geoms: list[str]) -> bool:
        """Both fingers (pad or finger body) touch `object_geoms`. Upstream's _check_grasp
        needs both *pads*; a firm grip on a box handle sometimes rests on one pad and the other
        finger's body, which flickered Arm 1's grasp off mid-handover (measured, seed 228)."""
        geoms = self.robots[robot_idx].gripper["right"].important_geoms
        return bool(self._check_grasp(gripper=[geoms["left_finger"], geoms["right_finger"]], object_geoms=object_geoms))

    def handback_status(self) -> dict[str, Any]:
        """Current-state terms of the success check (plus the episode track), for logging and tests."""
        handle = self.hammer.handle_geoms
        table_z = float(self.sim.data.site_xpos[self.table_top_id][2])
        handle_pos = np.array(self.sim.data.geom_xpos[self.hammer_handle_geom_id])
        handle_axis = np.array(self.sim.data.geom_xmat[self.hammer_handle_geom_id]).reshape(3, 3)[:, 2]
        head_pos = np.array(self.sim.data.geom_xpos[self.hammer_head_geom_id])
        half_len = float(self.hammer.handle_length) / 2.0
        tip_a, tip_b = handle_pos + half_len * handle_axis, handle_pos - half_len * handle_axis
        tip = tip_a if np.linalg.norm(tip_a - head_pos) > np.linalg.norm(tip_b - head_pos) else tip_b
        clearances = []
        for site in self.grip_site_ids:
            p = np.array(self.sim.data.site_xpos[site])
            clearances.append(float(min(np.linalg.norm(p - q) for q in (handle_pos, tip, head_pos))))
        arm_touch = [
            bool(self.check_contact(robot.robot_model, self.hammer))
            or bool(self.check_contact(robot.gripper["right"], self.hammer))
            for robot in self.robots
        ]
        _, _, hammer_height, table_height = self._get_task_info()
        return {
            "arm0_grasp_handle": self._finger_grasp(0, handle),
            "arm1_grasp_handle": self._finger_grasp(1, handle),
            "arm0_touch": arm_touch[0],
            "arm1_touch": arm_touch[1],
            "hammer_height": float(hammer_height - table_height),
            "handle_above_table": float(handle_pos[2] - table_z),
            "tilt": float(abs(self._hammer_angle)),
            "speed": self._hammer_speed(),
            "on_table": bool(self.check_contact(self.hammer, "table_collision")),
            "gripper_clearance": clearances,
            **self.track,
        }

    def _resting_released(self, s: dict[str, Any]) -> bool:
        return (
            s["on_table"]
            and s["handle_above_table"] <= REST_MAX_HANDLE_HEIGHT_M
            and s["tilt"] <= REST_MAX_TILT_RAD
            and s["speed"] <= REST_MAX_SPEED_MPS
            and not s["arm0_touch"]
            and not s["arm1_touch"]
        )

    def _check_success(self) -> bool:
        s = self.handback_status()
        return (
            s["mutual"]
            and s["solo"]
            and not s["drop_detected"]
            and self._resting_released(s)
            and min(s["gripper_clearance"]) >= CLEAR_DISTANCE_M
        )

    def reward(self, action=None) -> float:
        s = self.handback_status()
        if (
            s["mutual"]
            and s["solo"]
            and not s["drop_detected"]
            and self._resting_released(s)
        ):
            return 1.0 if min(s["gripper_clearance"]) >= CLEAR_DISTANCE_M else 0.75
        return 0.25 * float(s["mutual"]) + 0.25 * float(s["solo"])


class RobosuiteHandbackVariantsEnv(RobosuiteHandoverVariantsEnv):
    """Same control/observation interface as the two_arm_handover variants wrapper; the
    robosuite env is TwoArmHandbackVariants and Arm 1's gripper starts closed."""

    VARIANTS_ENV_CLS = TwoArmHandbackVariants

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # Arm 1 holds the hammer from the first command on; Arm 0 starts open.
        self._gripper_fraction_0 = 1.0
        self._gripper_fraction_1 = 0.0
        return super().reset(seed=seed, options=options)

    def compute_reward(self) -> float:
        return float(self.robosuite_env.reward())

    def task_completed(self) -> bool:
        return bool(self.robosuite_env._check_success())


__all__ = [
    "TwoArmHandbackVariants",
    "RobosuiteHandbackVariantsEnv",
    "VARIATIONS",
]
