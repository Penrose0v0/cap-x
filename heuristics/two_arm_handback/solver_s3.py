"""Deterministic visual S3 heuristic for two_arm_handback (reverse of two_arm_handover).

Arm 1 starts holding the hammer by the handle in the air, head toward Arm 0. Pipeline:

  1. Perception (no ground truth): OWL-ViT + SAM2 hammer mask on agentview, deprojected to
     robot0's base frame. The head end is the hammer's lowest-x end (toward Arm 0); the
     handle line comes from the mask points and Arm 1's own grip point (its reported pose).
     The table top is the dominant depth plane in front of Arm 0.
  2. Arm 0 hovers above the handle just past the head and descends onto it (gripper down,
     closing across the handle), closes; Arm 1 opens, rises and backs off.
  3. Arm 0 carries the hammer over the table centre, turns it 90 degrees so it lies along
     the table, lowers it until the head and handle are just above the table, opens and
     rises clear. One IK twin is kept for the whole carry so the wrist never flips.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.two_arm_handover.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


ARM0_TAKE_WXYZ = np.array([0.0, 1.0, 0.0, 0.0])  # down, fingers closing across a handle along X
ARM0_PLACE_WXYZ = np.array([0.0, 0.70710678, 0.70710678, 0.0])  # down, handle along Y
GRASP_PAST_HEAD_M = 0.085  # head end -> grasp point along the handle (head is <= 2 x 0.031 long)
MIN_PAST_HEAD_M = 0.06
ARM1_GRIP_ABOVE_AXIS_M = 0.011
TAKE_BELOW_AXIS_M = 0.006
MIN_GAP_TO_ARM1_M = 0.09
HOVER_ABOVE_M = 0.08
APPROACH_ABOVE_M = 0.18
CARRY_Z_M = 0.12  # carry height above the table top
PLACE_CLEARANCE_M = 0.004
PLACE_PAST_CENTER_M = 0.06
PLACE_EDGE_MARGIN_M = 0.09
RETREAT_ABOVE_M = 0.20
TCP_FROM_HAND_M = 0.107
TRACE: list[dict[str, Any]] = []

record = make_recorder("two_arm_handback", TRACE, json_lines=True)


def scene_points(camera: dict[str, Any]) -> np.ndarray:
    depth = depth_2d(camera["images"]["depth"])
    height, width = depth.shape
    rows, cols = np.mgrid[0:height, 0:width]
    matrix = np.asarray(camera["intrinsics"], dtype=np.float64)
    z = depth.reshape(-1)
    x = (cols.reshape(-1) - matrix[0, 2]) * z / matrix[0, 0]
    y = (rows.reshape(-1) - matrix[1, 2]) * z / matrix[1, 1]
    points = transform_points(camera["pose_mat"], np.column_stack([x, y, z]))
    valid = np.isfinite(points).all(axis=1) & (z > 0.05) & (z < 4.0)
    return points[valid]


def table_geometry(camera: dict[str, Any], exclude_y: float | None = None) -> dict[str, Any]:
    """Table top plane and its x-centre in front of Arm 0 (the only table in the scene)."""
    points = scene_points(camera)
    box = (points[:, 0] > 0.0) & (points[:, 0] < 0.75) & (np.abs(points[:, 1]) < 0.45)
    box &= (points[:, 2] > -0.40) & (points[:, 2] < 0.05)
    candidates = points[box]
    if len(candidates) < 200:
        raise RuntimeError(f"only {len(candidates)} table candidate points")
    hist, edges = np.histogram(candidates[:, 2], bins=np.arange(-0.40, 0.05, 0.005))
    peak = int(np.argmax(hist))
    table_z_guess = 0.5 * (edges[peak] + edges[peak + 1])
    plane = candidates[np.abs(candidates[:, 2] - table_z_guess) < 0.008]
    table_z = float(np.median(plane[:, 2]))
    x_low, x_high = (float(v) for v in np.quantile(plane[:, 0], [0.02, 0.98]))
    geometry = {"table_z": table_z, "x_low": x_low, "x_high": x_high, "x_center": 0.5 * (x_low + x_high)}
    record("table", **geometry, points=int(len(plane)))
    return geometry


def arm1_grip_point(observation: dict[str, Any]) -> np.ndarray:
    pose = np.asarray(observation["robot1_cartesian_pos"], dtype=np.float64)
    rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
    return pose[:3] + rotation.apply(np.array([0.0, 0.0, TCP_FROM_HAND_M]))


def held_hammer_geometry() -> dict[str, Any]:
    observation = get_observation()  # noqa: F821
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
    arm1_grip = arm1_grip_point(observation)
    detection = detect_hammer(rgb)
    masks = segment_sam2(rgb, box=detection["box"])  # noqa: F821
    masks = [result for result in masks if "mask" in result]
    if not masks:
        raise RuntimeError("SAM2 returned no hammer mask")
    mask = np.asarray(max(masks, key=lambda item: float(item.get("score", 0.0)))["mask"], dtype=bool)
    points = transform_points(camera["pose_mat"], deproject_mask(camera["images"]["depth"], camera["intrinsics"], mask))
    points = points[np.isfinite(points).all(axis=1)]
    # Keep the held hammer: near Arm 1's grip line, on Arm 0's side of the grip.
    near = (np.abs(points[:, 1] - arm1_grip[1]) < 0.06) & (np.abs(points[:, 2] - arm1_grip[2]) < 0.07)
    near &= points[:, 0] < arm1_grip[0] + 0.01
    points = points[near]
    if len(points) < 40:
        raise RuntimeError(f"hammer mask has only {len(points)} points near Arm 1's grip")

    head_end_x = float(np.quantile(points[:, 0], 0.02))
    # Far enough past the head that the palm clears the head's claw/face, but keep the
    # 8-9 cm gap to Arm 1's fingers on short handles.
    grasp_x = min(head_end_x + GRASP_PAST_HEAD_M, float(arm1_grip[0]) - MIN_GAP_TO_ARM1_M)
    grasp_x = max(grasp_x, head_end_x + MIN_PAST_HEAD_M)
    band = np.abs(points[:, 0] - grasp_x) < 0.02
    handle_points = points[band] if band.sum() >= 10 else points
    # Arm 1's fingers close on the upper part of the handle: its grip point sits ~1.1 cm above
    # the handle axis. The visible handle top near the grasp point (one radius, 1.5-2.6 cm,
    # above the axis) catches a pitched hammer; depth reads it a few mm high, so the two are
    # averaged and the result kept within 1.2 cm of Arm 1's line.
    top_z = float(np.median(handle_points[:, 2]))
    axis_from_arm1 = float(arm1_grip[2]) - ARM1_GRIP_ABOVE_AXIS_M
    # Put-down height parameter (tuned on the put-downs): handle top above Arm 1's grip point.
    radius = float(np.clip(top_z - float(arm1_grip[2]), 0.012, 0.028))
    axis_z = float(np.clip(0.5 * (top_z - 0.02 + axis_from_arm1), axis_from_arm1 - 0.012, axis_from_arm1 + 0.012))
    # The fingertip centre ends up ~8 mm above the commanded TCP point; aim below the axis so
    # the pads close across the handle, not over its top edge.
    axis_z_vision = axis_z - TAKE_BELOW_AXIS_M
    grasp = np.array([grasp_x, float(np.median(handle_points[:, 1])), axis_z_vision])
    if abs(grasp[1] - arm1_grip[1]) > 0.03:
        grasp[1] = arm1_grip[1]
    geometry = {
        "arm1_grip": arm1_grip,
        "arm1_wxyz": np.asarray(observation["robot1_cartesian_pos"], dtype=np.float64)[3:7],
        "head_end_x": head_end_x,
        "grasp": grasp,
        "handle_radius": radius,
        "points": int(len(points)),
    }
    record("held_hammer", **geometry)
    return geometry, camera


class Arm:
    """Arm 0 / Arm 1 moves through one IK twin, chosen at the first move."""

    def __init__(self, solve_fn, move_fn, name: str) -> None:
        self.solve_fn, self.move_fn, self.name = solve_fn, move_fn, name
        self.twin: int | None = None

    def move(self, position: np.ndarray, quaternion: np.ndarray, label: str) -> None:
        joints, twin, margin = solve_ik_symmetric(
            self.solve_fn, np.asarray(position, dtype=np.float64), quaternion, preferred=self.twin or 0
        )
        if self.twin is None:
            self.twin = twin
        elif twin != self.twin:
            # Keep the wrist on the same branch as the previous moves if that answer is sane.
            alt = np.asarray(self.solve_fn(np.asarray(position, dtype=np.float64),
                                           quaternion if self.twin == 0 else quaternion_wxyz_flipped(quaternion)),
                             dtype=np.float64).reshape(7)
            if franka_ik_margin(alt) > 0.0:
                joints, twin, margin = alt, self.twin, franka_ik_margin(alt)
        record("motion", arm=self.name, label=label, position=position, twin=twin, margin=margin)
        self.move_fn(joints)


def main() -> None:
    record("pipeline_start", mode="S3", llm_calls=0, privileged_state=False)
    hammer, camera = held_hammer_geometry()
    table = table_geometry(camera)
    grasp = hammer["grasp"]
    arm0 = Arm(solve_ik_arm0, move_to_joints_arm0, "arm0")  # noqa: F821
    arm1 = Arm(solve_ik_arm1, move_to_joints_arm1, "arm1")  # noqa: F821

    # Take the hammer by the handle just past the head while Arm 1 still holds it.
    open_gripper_arm0()  # noqa: F821
    # Rise on Arm 0's own side first: a direct joint move to the hover sweeps the fingers
    # through the hammer head.
    arm0.move(np.array([grasp[0] - 0.20, grasp[1], grasp[2] + APPROACH_ABOVE_M]), ARM0_TAKE_WXYZ, "rise")
    arm0.move(grasp + np.array([0.0, 0.0, APPROACH_ABOVE_M]), ARM0_TAKE_WXYZ, "over_take")
    arm0.move(grasp + np.array([0.0, 0.0, HOVER_ABOVE_M]), ARM0_TAKE_WXYZ, "hover_take")
    arm0.move(grasp + np.array([0.0, 0.0, 0.03]), ARM0_TAKE_WXYZ, "pre_take")
    arm0.move(grasp, ARM0_TAKE_WXYZ, "take")
    close_gripper_arm0()  # noqa: F821

    # Arm 1 lets go and backs off: straight up first so its fingers clear the handle, keeping
    # its current hand orientation (no wrist turn next to the hammer).
    arm1_grip, arm1_wxyz = hammer["arm1_grip"], hammer["arm1_wxyz"]
    open_gripper_arm1()  # noqa: F821
    arm1.twin = 0
    arm1.move(arm1_grip + np.array([0.0, 0.0, 0.12]), arm1_wxyz, "release_up")
    arm1.move(arm1_grip + np.array([0.15, 0.0, 0.15]), arm1_wxyz, "retreat")

    # Carry over the table, turn the hammer along the table, lower it and let go.
    table_z = float(table["table_z"])
    carry_z = table_z + CARRY_Z_M + 0.10
    # Past the table centre: right above the centre the down-facing hand is at the edge of
    # Arm 0's wrist range (IK lands on the flipped branch below ~table + 0.05 m).
    place_xy = np.array([min(table["x_center"] + PLACE_PAST_CENTER_M, table["x_high"] - PLACE_EDGE_MARGIN_M), grasp[1]])
    arm0.move(np.array([grasp[0], grasp[1], carry_z]), ARM0_TAKE_WXYZ, "lift")
    arm0.move(np.array([place_xy[0], place_xy[1], carry_z]), ARM0_TAKE_WXYZ, "carry")
    arm0.move(np.array([place_xy[0], place_xy[1], carry_z]), ARM0_PLACE_WXYZ, "turn")
    # Head half-thickness is at most 1.2 x the handle radius: lower the axis to just above that.
    place_z = table_z + 1.2 * float(hammer["handle_radius"]) + PLACE_CLEARANCE_M
    arm0.move(np.array([place_xy[0], place_xy[1], place_z + 0.06]), ARM0_PLACE_WXYZ, "above_place")
    arm0.move(np.array([place_xy[0], place_xy[1], place_z]), ARM0_PLACE_WXYZ, "place")
    open_gripper_arm0()  # noqa: F821
    arm0.move(np.array([place_xy[0], place_xy[1], place_z + RETREAT_ABOVE_M]), ARM0_PLACE_WXYZ, "retreat")
    record("handback_complete", place=np.array([place_xy[0], place_xy[1], place_z]))


if __name__ == "__main__":
    main()
