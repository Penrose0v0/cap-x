"""Start an episode with an object already grasped: arm IK, object placement, grasp settle.

Reverse tasks start from the original task's goal state, and for a lift that is "the object
in the closed gripper, in the air". Robosuite has no such reset, so this module builds it on
the compiled sim directly:

  1. `solve_site_ik` puts a site (the gripper's grip_site) at a target pose with damped
     least squares on MuJoCo's own site Jacobian, inside the joint limits. No IK service.
  2. `grasp_object_in_hand` teleports the arm there with the fingers open, puts the object's
     free joint at the grip site, closes the gripper with gravity switched off (so the object
     cannot fall while the fingers travel), switches gravity back on and settles, then checks
     the grasp held.

Everything robot-specific is passed in (qpos indexes, finger joints and their open values,
the site, a `step` callback that advances the controller one control step with the arm held
and the gripper closed), so a two-arm env can call it once per arm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import mujoco
import numpy as np


def yaw_matrix(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Axis-angle vector (world frame) rotating `current` onto `target`."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (target @ current.T).reshape(-1))
    err = np.zeros(3)
    mujoco.mju_quat2Vel(err, quat, 1.0)
    return err


def solve_site_ik(
    sim: Any,
    qpos_indexes: Sequence[int],
    dof_indexes: Sequence[int],
    joint_ids: Sequence[int],
    site_id: int,
    target_pos: np.ndarray,
    target_mat: np.ndarray,
    q_init: np.ndarray,
    iters: int = 400,
    damping: float = 1e-3,
    pos_tol: float = 1e-4,
    rot_tol: float = 1e-3,
) -> tuple[np.ndarray, float, float]:
    """Joint positions that put `site_id` at (target_pos, target_mat).

    Runs on a scratch MjData copy, so the live sim is untouched. Returns
    (joints, position error m, rotation error rad)."""
    model = sim.model._model
    data = mujoco.MjData(model)
    data.qpos[:] = sim.data.qpos
    qpos_indexes = list(qpos_indexes)
    dof_indexes = list(dof_indexes)
    low = model.jnt_range[list(joint_ids), 0]
    high = model.jnt_range[list(joint_ids), 1]
    q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), low, high)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    pos_err = rot_err = np.inf
    for _ in range(iters):
        data.qpos[qpos_indexes] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        e_pos = np.asarray(target_pos) - data.site_xpos[site_id]
        e_rot = _rotation_error(data.site_xmat[site_id].reshape(3, 3), np.asarray(target_mat))
        pos_err, rot_err = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
        if pos_err < pos_tol and rot_err < rot_tol:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        jac = np.vstack([jacp[:, dof_indexes], jacr[:, dof_indexes]])
        err = np.concatenate([e_pos, e_rot])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
        step = np.linalg.norm(dq)
        if step > 0.2:
            dq *= 0.2 / step
        q = np.clip(q + dq, low, high)
    return q, pos_err, rot_err


@dataclass
class InHandGrasp:
    """Outcome of `grasp_object_in_hand`."""

    ok: bool
    joints: np.ndarray
    ik_pos_err: float
    ik_rot_err: float
    object_offset_m: float  # object centre to grip site after settling
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def grasp_object_in_hand(
    sim: Any,
    *,
    arm_qpos_indexes: Sequence[int],
    arm_dof_indexes: Sequence[int],
    arm_joint_ids: Sequence[int],
    finger_qpos_indexes: Sequence[int],
    finger_open_qpos: Sequence[float],
    site_id: int,
    object_joint: str,
    object_body_id: int,
    hand_pos: np.ndarray,
    hand_mat: np.ndarray,
    object_quat_wxyz: np.ndarray,
    q_init: np.ndarray,
    step_closed: Callable[[np.ndarray], None],
    is_grasped: Callable[[], bool],
    close_steps: int = 15,
    settle_steps: int = 25,
    max_ik_pos_err: float = 2e-3,
    max_ik_rot_err: float = 2e-2,
    max_object_offset: float = 0.015,
) -> InHandGrasp:
    """Teleport the arm so `site_id` is at (hand_pos, hand_mat), put the object there and
    close the gripper on it.

    `step_closed(joints)` must advance the env one control step commanding `joints` with the
    gripper closed (e.g. robosuite_env.step). The grasp is accepted when `is_grasped()` holds
    after settling with gravity, the object sits within `max_object_offset` of the site and
    is at rest. On failure the caller should resample the pose and try again."""
    q, pos_err, rot_err = solve_site_ik(
        sim, arm_qpos_indexes, arm_dof_indexes, arm_joint_ids, site_id, hand_pos, hand_mat, q_init
    )
    if pos_err > max_ik_pos_err or rot_err > max_ik_rot_err:
        return InHandGrasp(False, q, pos_err, rot_err, np.inf, reason="ik")

    sim.data.qpos[list(arm_qpos_indexes)] = q
    sim.data.qpos[list(finger_qpos_indexes)] = finger_open_qpos
    sim.data.qvel[:] = 0.0
    sim.forward()
    site_pos = np.array(sim.data.site_xpos[site_id])
    sim.data.set_joint_qpos(object_joint, np.concatenate([site_pos, object_quat_wxyz]))
    sim.data.set_joint_qvel(object_joint, np.zeros(6))
    sim.forward()

    gravity = np.array(sim.model.opt.gravity)
    try:
        sim.model.opt.gravity[:] = 0.0
        for _ in range(close_steps):
            step_closed(q)
    finally:
        sim.model.opt.gravity[:] = gravity
    for _ in range(settle_steps):
        step_closed(q)

    offset = float(np.linalg.norm(sim.data.body_xpos[object_body_id] - sim.data.site_xpos[site_id]))
    speed = float(np.linalg.norm(sim.data.get_joint_qvel(object_joint)[:3]))
    grasped = bool(is_grasped())
    ok = grasped and offset <= max_object_offset and speed < 0.02
    reason = "" if ok else ("not_grasped" if not grasped else f"offset={offset:.4f} speed={speed:.3f}")
    return InHandGrasp(ok, q, pos_err, rot_err, offset, reason=reason, extra={"speed": speed})


__all__ = ["InHandGrasp", "grasp_object_in_hand", "solve_site_ik", "yaw_matrix"]
