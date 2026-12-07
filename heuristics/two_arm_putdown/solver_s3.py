"""Hard-coded S3 heuristic for ``two_arm_putdown`` (reverse of two_arm_lift): lower the held
pot onto the table level, release both handles, lift both hands clear.

No ground truth. The episode starts with both hands closed on the pot's handles, so the
hands' own poses (proprioception: ``robot0_cartesian_pos`` / ``robot1_cartesian_pos`` in the
observation, arm-0 base frame) already say where the handles are. Depth gives the rest:

  - the table height, from the depth points around the pot (the lower half of them is
    table), as in the lift solver;
  - the pot's bottom: the pot hangs between the hands with nothing under it, so its
    lowest depth points near the hands' midpoint (the bottom edge of the wall facing the
    camera) are its bottom. The drop height is measured, not assumed from the grasp depth.

The descent is split into 2 cm Cartesian steps solved for both arms and executed together with
``move_to_joints_both``, so the two hands stay level with each other (one joint-space move
for the whole descent reaches ~0.5 m/s and tilts the pot a few degrees). The last step
presses the pot 4 mm into the table so it is resting when the fingers open; then both
grippers open and both hands rise straight up 18 cm.

Convention note: ``robot*_cartesian_pos`` is the hand frame, 0.1075 m behind the point that
``solve_ik_arm*`` places, so hand poses are shifted along the approach axis before reuse.

API surface (FrankaControlApiReducedBimanual): get_observation, solve_ik_arm0/arm1 (both
take arm0-base-frame poses), move_to_joints_both, open/close_gripper_arm0/arm1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server


CAMERA_NAME = "robot0_robotview"

POT_SEARCH_RADIUS_M = 0.10
TABLE_SEARCH_RADIUS_M = 0.45
DESCENT_STEP_M = 0.02
PRESS_M = 0.004
RETREAT_M = 0.18
CART_TO_IK_TCP_M = 0.1075
MAX_JOINT_JUMP_RAD = 0.6
TRACE: list[dict[str, Any]] = []

record = make_recorder("two_arm_putdown", TRACE, json_lines=True)


def deproject(depth: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    height, width = depth.shape
    rows, cols = np.mgrid[0:height, 0:width]
    K = np.asarray(intrinsics, dtype=np.float64)
    x = (cols - K[0, 2]) * depth / K[0, 0]
    y = (rows - K[1, 2]) * depth / K[1, 1]
    return np.stack([x, y, depth], axis=-1)


def hand_poses(observation: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Both hands' poses as solve_ik_arm* targets (arm0 base frame, quaternion wxyz).

    ``robot*_cartesian_pos`` reports a point CART_TO_IK_TCP_M behind the point solve_ik_arm*
    places (measured: IK of the reported pose lands the hand 0.1075 m further back along the
    approach axis), so shift it forward along the gripper's z axis."""
    poses = []
    for key in ("robot0_cartesian_pos", "robot1_cartesian_pos"):
        c = np.asarray(observation[key], dtype=np.float64)
        quat = c[3:7].copy()
        approach = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()[:, 2]
        poses += [c[:3] + CART_TO_IK_TCP_M * approach, quat]
    return poses[0], poses[1], poses[2], poses[3]


def perceive(observation: dict, mid_xy: np.ndarray, hands_z: float) -> tuple[float, float]:
    """(table_z, pot_bottom_z) in arm0's base frame from the depth image."""
    camera = observation[CAMERA_NAME]
    depth = depth_2d(camera["images"]["depth"])
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    points = transform_points(camera["pose_mat"], deproject(depth, camera["intrinsics"])[valid])
    points = points[np.isfinite(points).all(axis=1)]

    radius = np.linalg.norm(points[:, :2] - mid_xy, axis=1)
    near = points[radius < TABLE_SEARCH_RADIUS_M]
    below = near[near[:, 2] < hands_z - 0.12]
    lower_half = below[below[:, 2] < np.quantile(below[:, 2], 0.5)]
    table_z = float(np.median(lower_half[:, 2]))

    # The pot hangs in the air with nothing below it: its lowest visible points (the bottom
    # edge of the near wall, seen from the side-on camera) are its bottom.
    pot = points[(radius < POT_SEARCH_RADIUS_M) & (points[:, 2] > table_z + 0.01) & (points[:, 2] < hands_z)]
    if len(pot) < 200:
        raise RuntimeError(f"only {len(pot)} depth points on the pot")
    bottom_z = float(np.quantile(pot[:, 2], 0.002))
    record("perceive", table_z=table_z, pot_bottom_z=bottom_z, pot_points=len(pot), table_points=len(lower_half))
    return table_z, bottom_z


def solve(solve_fn, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    j = np.asarray(solve_fn(np.asarray(pos, dtype=np.float64), quat), dtype=np.float64).reshape(7)
    if not np.isfinite(j).all():
        raise RuntimeError(f"IK non-finite for {pos}")
    return j


def move_both(pos0, quat0, pos1, quat1, label: str) -> None:
    observation = get_observation()  # noqa: F821
    cur0 = np.asarray(observation["robot0_joint_pos"], dtype=np.float64)
    cur1 = np.asarray(observation["robot1_joint_pos"], dtype=np.float64)
    j0 = solve(solve_ik_arm0, pos0, quat0)  # noqa: F821
    j1 = solve(solve_ik_arm1, pos1, quat1)  # noqa: F821
    jump = max(float(np.abs(j0 - cur0).max()), float(np.abs(j1 - cur1).max()))
    if jump > MAX_JOINT_JUMP_RAD:
        record("ik_jump", label=label, jump=jump)
    move_to_joints_both(j0, j1)  # noqa: F821


def main() -> None:
    record("pipeline_start", mode="S3", llm_calls=0, privileged_state=False, strategy="proprio_hands_depth_pot_bottom")
    observation = get_observation()  # noqa: F821
    p0, q0, p1, q1 = hand_poses(observation)
    mid_xy = 0.5 * (p0[:2] + p1[:2])
    hands_z = 0.5 * (p0[2] + p1[2])  # finger-centre height: the pot top is just above it
    table_z, bottom_z = perceive(observation, mid_xy, hands_z)
    drop = bottom_z - table_z
    record("plan", hand0=p0, hand1=p1, table_z=table_z, pot_bottom_z=bottom_z, height_above_table=drop)

    descent = max(drop + PRESS_M, 0.0)
    steps = max(1, int(np.ceil(descent / DESCENT_STEP_M)))
    for k in range(1, steps + 1):
        dz = np.array([0.0, 0.0, -descent * k / steps])
        move_both(p0 + dz, q0, p1 + dz, q1, label=f"lower_{k}")
    record("lowered", descent=descent, steps=steps)

    open_gripper_arm0()  # noqa: F821
    open_gripper_arm1()  # noqa: F821
    record("released")

    observation = get_observation()  # noqa: F821
    r0, _, r1, _ = hand_poses(observation)
    up = np.array([0.0, 0.0, RETREAT_M])
    for frac in (0.3, 1.0):
        move_both(r0 + frac * up, q0, r1 + frac * up, q1, label=f"retreat_{frac}")
    record("retreated", retreat_m=RETREAT_M)


if __name__ == "__main__":
    main()
