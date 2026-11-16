"""Deterministic S3 solver for ``nut_assembly`` under the ``both_nuts`` level-up preset.

both_nuts is upstream NutAssembly's single_object_mode=0: the square nut and the round nut
both spawn (y > 0 and y < 0 of the source region) and each has to end up on its own peg
(square peg at y = +0.10, round peg at y = -0.10). The base solver (solver_s3.py, inlined by
the stub server) handles one nut/peg pair described by a NutSpec; this file runs it for the
square pair and then for the round pair. The round nut is a ring of eight bars (outer
radius 0.054 m, hole radius 0.031 m) with the same handle bar as the square nut, 6 mm
further out; its peg is a 2 cm radius cylinder, so any insertion yaw fits and the base
solver's square-symmetric yaw choice is just one of them.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.nut_assembly.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


# The round nut's sampler mirrors the square nut's in y ([-0.225, -0.11] vs [0.11, 0.225]
# around the table centre) and its peg mirrors the square peg (y = -0.10 vs +0.10).
ROUND_NUT = NutSpec(
    name="round",
    source_x_range=SOURCE_X_RANGE_M,
    source_y_range=(-SOURCE_Y_RANGE_M[1], -SOURCE_Y_RANGE_M[0]),
    peg_x_range=PEG_X_RANGE_M,
    peg_y_range=(-PEG_Y_RANGE_M[1], -PEG_Y_RANGE_M[0]),
    handle_center_offset=0.060,
    handle_x_range=(0.033, 0.088),
    handle_half_width=NUT_HANDLE_HALF_WIDTH_M,
    # Silhouette spans -0.0537 (ring) .. +0.0853 (handle tip) along +X.
    obb_center_offset=0.0158,
    artifact_prefix="round_",
)

record = make_recorder("nut_assembly_hard", TRACE, ARTIFACT_DIR)

# --- IK branch selection ----------------------------------------------------------------
# The IK service warm-starts from its previous solution and, for some top-down yaws, settles
# on a wrist-flipped branch (see franka_ik_margin in heuristics/common.py) whose hand sits
# 3 cm short of the target and 40 deg off vertical, which is why the nut landed on the peg's
# rim instead of over it. Every pose here has equivalents (the gripper is symmetric under
# 180 deg about its approach axis; the nut fits the peg at 4 (square) or 8 (round) yaws), so
# the first equivalent whose solution keeps clear of the joint limits is used.
MIN_JOINT_MARGIN_RAD = 0.10
IK_ATTEMPTS = 2  # re-solving re-seeds from the last answer, which sometimes leaves the bad branch
# Fly to the handle at this height first: the joint-space path from the home or camera-clear
# pose straight to a low pregrasp near the base can sweep the fingers through the nut.
HOVER_ABOVE_TABLE_M = 0.20


def solve_ik_candidates(label: str, poses: list[tuple[str, np.ndarray]]) -> tuple[np.ndarray, int, float]:
    """IK for the first of the equivalent ``poses`` (tag, 4x4) that solves clear of the joint
    limits; otherwise the best-margin solution seen. Returns (joints, index, margin)."""
    best: tuple[np.ndarray, int, float] | None = None
    for index, (tag, pose) in enumerate(poses):
        transform = np.asarray(pose, dtype=np.float64).reshape(4, 4)
        quaternion = matrix_to_quaternion_wxyz(transform[:3, :3])
        for attempt in range(IK_ATTEMPTS):
            joints = np.asarray(solve_ik(transform[:3, 3], quaternion), dtype=np.float64).reshape(7)
            if not np.isfinite(joints).all():
                continue
            margin = franka_ik_margin(joints)
            if best is None or margin > best[2]:
                best = (joints, index, margin)
            if margin >= MIN_JOINT_MARGIN_RAD:
                record("ik_choice", label=label, candidate=tag, attempt=attempt, margin=margin)
                return joints, index, margin
    if best is None:
        raise RuntimeError(f"IK returned non-finite joints for every {label} candidate")
    record("ik_choice", label=label, candidate=poses[best[1]][0], margin=best[2], fallback=True)
    return best


def move_pose(label: str, pose: np.ndarray) -> None:  # overrides the base solver's
    transform = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    record("motion", label=label, position=transform[:3, 3], quaternion=matrix_to_quaternion_wxyz(transform[:3, :3]))
    joints, _, _ = solve_ik_candidates(label, [("as_planned", transform)])
    move_to_joints(joints)


def ranked_target_handle_axes(scene: dict[str, Any], spec: NutSpec) -> list[np.ndarray]:
    """The handle directions the nut can be inserted with (4 for the square ring, 8 for the
    round one), best first by the base solver's criterion: handle reachable, little
    in-gripper rotation from the observed source yaw, handle near the table's centre."""
    axis = np.asarray(scene["peg"]["axis"], dtype=np.float64).reshape(2)
    axis /= np.linalg.norm(axis)
    base_angle = math.atan2(axis[1], axis[0])
    count = 8 if spec.name == "round" else 4
    candidates = [
        np.array([math.cos(base_angle + k * 2 * math.pi / count), math.sin(base_angle + k * 2 * math.pi / count)])
        for k in range(count)
    ]
    peg_xy = np.asarray(scene["peg"]["center"], dtype=np.float64)[:2]
    source = np.asarray(scene["nut"]["handle_axis"], dtype=np.float64).reshape(2)
    source /= np.linalg.norm(source)

    def cost(candidate: np.ndarray) -> float:
        handle_xy = peg_xy + spec.handle_center_offset * candidate
        invalid = not (0.25 < handle_xy[0] < 0.83 and abs(handle_xy[1]) < 0.35)
        yaw_change = math.acos(float(np.clip(np.dot(source, candidate), -1.0, 1.0)))
        return (100.0 if invalid else 0.0) + yaw_change + 0.20 * abs(handle_xy[0] - 0.55) + 0.05 * abs(handle_xy[1])

    return sorted(candidates, key=cost)


def insert_nut_hard(spec: NutSpec) -> dict[str, Any]:
    """The base solver's insert_nut with the hover approach and IK branch selection."""
    record("insertion_start", nut=spec.name, segmentation="task_known_rgbd_roi", nut_handle_offset_m=spec.handle_center_offset)
    scene = perceive_initial_scene(spec)
    grasp = plan_handle_grasp(scene)
    save_grasp_overlay(scene, grasp)

    position = np.asarray(grasp["position"], dtype=np.float64)
    rotation = np.asarray(grasp["rotation"], dtype=np.float64)
    flipped = rotation @ np.diag([-1.0, -1.0, 1.0])
    _, which, _ = solve_ik_candidates(
        "grasp_handle_plan", [("as_planned", pose_matrix(position, rotation)), ("flipped", pose_matrix(position, flipped))]
    )
    if which == 1:
        rotation = flipped
        grasp = {**grasp, "rotation": rotation, "quaternion": matrix_to_quaternion_wxyz(rotation), "pose": pose_matrix(position, rotation), "approach_axis": rotation[:, 2]}
    nut_to_grasp = compute_nut_to_grasp_transform(scene["nut"], grasp)
    axes = ranked_target_handle_axes(scene, spec)
    peg_top_z = float(scene["peg"]["top_z"])
    peg_xy = np.asarray(scene["peg"]["center"], dtype=np.float64)[:2]
    centers = {
        "preinsert": np.array([peg_xy[0], peg_xy[1], peg_top_z + PREINSERT_CLEARANCE_M]),
        "engage": np.array([peg_xy[0], peg_xy[1], peg_top_z + ENGAGE_CLEARANCE_M]),
        "insert": np.array([peg_xy[0], peg_xy[1], peg_top_z - INSERT_DEPTH_M]),
    }

    if os.environ.get("CAPX_HEURISTIC_PERCEPTION_ONLY", "0") == "1":
        return {"mode": "S3_perception_only", "llm_calls": 0, "nut_center": scene["nut"]["center"], "peg_top_center": scene["peg"]["center"], "grasp_source": grasp["source"]}

    open_gripper()
    grasp_pose = pose_matrix(position, rotation)
    pregrasp_pose = grasp_pose.copy()
    pregrasp_pose[:3, 3] -= APPROACH_DISTANCE_M * np.asarray(grasp["approach_axis"])
    hover_pose = grasp_pose.copy()
    hover_pose[2, 3] = float(scene["table_height"]) + HOVER_ABOVE_TABLE_M
    move_pose("hover_handle", hover_pose)
    move_pose("pregrasp_handle", pregrasp_pose)
    move_pose("grasp_handle", grasp_pose)
    close_gripper()
    lift_pose = grasp_pose.copy()
    lift_pose[:3, 3] += np.array([0.0, 0.0, LIFT_DISTANCE_M])
    move_pose("lift_nut", lift_pose)

    # Insertion yaw: the first candidate (best first) whose preinsert pose the IK reaches on
    # the good branch, solved from the lift configuration it will actually move from.
    preinsert_candidates = [
        (f"handle_axis_{index}", desired_grasp_pose(centers["preinsert"], axis, nut_to_grasp)) for index, axis in enumerate(axes)
    ]
    joints, index, _ = solve_ik_candidates("preinsert", preinsert_candidates)
    target_axis = axes[index]
    target_centers = [(label, centers[label]) for label in ("preinsert", "engage", "insert")]
    record(
        "rigid_transform",
        nut_to_grasp=nut_to_grasp,
        target_handle_axis=target_axis,
        target_yaw_change_deg=math.degrees(math.acos(float(np.clip(np.dot(scene["nut"]["handle_axis"], target_axis), -1.0, 1.0)))),
        target_centers={label: center for label, center in target_centers},
    )
    save_trajectory_schematic(scene, grasp, target_axis, target_centers)
    preinsert_pose = preinsert_candidates[index][1]
    record("motion", label="preinsert", position=preinsert_pose[:3, 3], quaternion=matrix_to_quaternion_wxyz(preinsert_pose[:3, :3]))
    move_to_joints(joints)
    for label in ("engage", "insert"):
        move_pose(label, desired_grasp_pose(centers[label], target_axis, nut_to_grasp))
    open_gripper()
    retract_pose = desired_grasp_pose(centers["insert"], target_axis, nut_to_grasp)
    retract_pose[:3, 3] += np.array([0.0, 0.0, RETRACT_DISTANCE_M])
    move_pose("retract", retract_pose)
    # Back over the now-empty source region so the camera sees the pegs without the arm.
    move_pose("camera_clear", pregrasp_pose)

    diagnostics: dict[str, Any] = {}
    try:
        final_observation = get_observation()
        final_camera = final_observation[CAMERA_NAME]
        final_rgb = np.asarray(final_camera["images"]["rgb"], dtype=np.uint8)
        _, final_points_base, final_valid = deproject_depth_image(
            final_camera["images"]["depth"], final_camera["intrinsics"], final_camera["pose_mat"]
        )
        diagnostics = save_final_overlay(
            final_rgb, final_camera, final_points_base, final_valid, scene["table_height"], scene["peg"]["center"],
            target_axis, handle_offset=spec.handle_center_offset, artifact_prefix=spec.artifact_prefix,
        )
        record("final_diagnostics", nut=spec.name, **diagnostics)
    except Exception as exc:
        diagnostics = {"verification_error": repr(exc)}
        record("verification_warning", nut=spec.name, error=repr(exc))

    return {
        "mode": "S3",
        "llm_calls": 0,
        "segmentation": "task_known_rgbd_roi",
        "grasp_source": grasp["source"],
        "grasp_flipped": bool(which == 1),
        "nut_center_initial": scene["nut"]["center"],
        "peg_top_center": scene["peg"]["center"],
        "target_handle_axis": target_axis,
        "nut_to_grasp": nut_to_grasp,
        **diagnostics,
    }


def main() -> None:
    global RESULT

    np.random.seed(0)
    specs = (SQUARE_NUT, ROUND_NUT)
    record("pipeline_start", mode="S3", llm_calls=0, nuts=[spec.name for spec in specs])
    results: dict[str, Any] = {}
    for spec in specs:
        results[spec.name] = insert_nut_hard(spec)
    RESULT = _jsonable(
        {
            "mode": results[specs[0].name]["mode"],
            "llm_calls": 0,
            "segmentation": "task_known_rgbd_roi",
            "nuts": results,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
