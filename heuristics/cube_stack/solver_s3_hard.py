"""Deterministic S3 solver for ``cube_stack`` under the ``stack_3_cubes`` level-up preset.

The preset adds cubeC (blue, 4 cm, same size as cubeA) and asks for the tower
cubeA on cubeB on cubeC. The base solver (solver_s3.py, inlined by the stub server) only
ever stacks the smaller of two blobs on the larger; this file reuses its perception,
grasp planning and place motion and changes the plan:

1. From the three workspace blobs: cubeB = largest footprint (5 cm); of the two 4 cm
   cubes, cubeC = the bluer one (the colour-tint presets retint cubeA and cubeB, never
   cubeC); cubeA = the other.
2. Pick cubeB, place it on cubeC.
3. Look again: the B-on-C tower is the tallest blob and cubeA the blob nearest its initial
   position. Pick cubeA, place it on the tower.

Grasps are analytic rather than Contact-GraspNet's: a three-cube tower tolerates far less
placement error than a two-cube stack, and GraspNet's tilted, off-centre candidates (the base
solver accepts up to 56 degrees of tilt) let the cube swing in the fingers. Each cube is
grasped top-down at its centre with the fingers aligned to its faces.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.cube_stack.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


CUBE_C_SIDE_M = 0.040
MAX_SQUARE_ASPECT = 1.6
# robot0_robotview looks at the robot from across the table, so a gripper hovering over a
# freshly placed cube hides the cubes behind it. Before looking again the arm is parked
# high over the base, where it only covers the robot's own body in the image.
LOOK_POSE_XY = np.array([0.30, 0.0], dtype=np.float64)
LOOK_HEIGHT_ABOVE_TABLE_M = 0.30
MAX_CUBE_TOP_ABOVE_TABLE_M = 0.15  # taller blobs are the arm, never a cube or the tower
# Grasp this far below the cube's centre: the depth-derived top of a lone cube reads up to
# ~1 cm high, and a grasp that lands at the true top edge slips (the GraspNet grasps the base
# solver succeeds with sit about this much below the centre too).
GRASP_BELOW_CENTER_M = 0.010

record = make_recorder("cube_stack_hard", TRACE, ARTIFACT_DIR)


def square_top_down_grasp(geometry: dict[str, Any], side_m: float) -> dict[str, Any]:
    """Top-down grasp at the cube's centre with the fingers' closing axis along the cube's
    faces: yaw from the OBB of the cube's points, folded to the 90-degree-equivalent nearest
    the wrist's neutral yaw."""
    obb = get_oriented_bounding_box_from_3d_points(np.asarray(geometry["points_base"], dtype=np.float64))
    axes = np.asarray(obb["R"], dtype=np.float64)
    horizontal = axes[:2, int(np.argmax(np.linalg.norm(axes[:2, :], axis=0)))]
    yaw = math.atan2(horizontal[1], horizontal[0])
    yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    rotation = Rotation.from_euler("z", yaw).as_matrix() @ Rotation.from_quat([0.0, 1.0, 0.0, 0.0]).as_matrix()
    position = np.asarray(geometry["center"], dtype=np.float64).copy()
    position[2] = float(geometry["top_z"]) - 0.5 * side_m - GRASP_BELOW_CENTER_M
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    grasp = {
        "index": -1,
        "pose": pose,
        "position": position,
        "quaternion": matrix_to_quaternion_wxyz(rotation),
        "approach_axis": rotation[:, 2],
        "score": 0.0,
        "downness": 1.0,
        "center_distance": 0.0,
        "rank": 0.0,
        "source": "square_top_down",
        "yaw_deg": math.degrees(yaw),
    }
    record("grasp_selected", source=grasp["source"], yaw_deg=grasp["yaw_deg"], position=position, quaternion=grasp["quaternion"])
    return grasp


def look_away(table_height: float, quaternion: np.ndarray) -> None:
    move_pose(
        "look_pose",
        np.array([LOOK_POSE_XY[0], LOOK_POSE_XY[1], table_height + LOOK_HEIGHT_ABOVE_TABLE_M]),
        quaternion,
    )


def perceive_blobs(phase: str) -> dict[str, Any]:
    """Every workspace-foreground blob with its fitted geometry, footprint, aspect ratio and
    mean blueness (the base solver's perceive_pair without the pair selection)."""
    observation = get_observation()
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
    depth = _depth_2d(camera["images"]["depth"])

    points_camera, valid = deproject_depth_image(depth, camera["intrinsics"])
    height, width = valid.shape
    points_base = transform_points(camera["pose_mat"], points_camera.reshape(-1, 3)).reshape(
        height, width, 3
    )
    flat_points = points_base.reshape(-1, 3)
    finite = np.isfinite(flat_points).all(axis=1)
    if int(finite.sum()) < 1000:
        raise RuntimeError("insufficient finite depth points to estimate table")
    table_height = estimate_table_height(flat_points[finite])
    fg_mask = workspace_foreground_mask(points_base, valid, table_height)

    blobs: list[dict[str, Any]] = []
    for det in component_detections(fg_mask, points_base, MIN_MASK_PIXELS):
        interior = erode_mask(det["mask"], iterations=1)
        try:
            geometry = estimate_object_geometry(
                points_camera, interior, camera["pose_mat"], CUBE_A_SIDE_M
            )
        except RuntimeError:
            continue
        extent_xy = np.sort(geometry["obb_extent"][:2])
        pixels = rgb[det["mask"]].astype(np.float64)
        blobs.append(
            {
                **det,
                "interior": interior,
                "geometry": geometry,
                "footprint": float(np.sqrt(extent_xy[0] * extent_xy[1])),
                "aspect": float(extent_xy[1] / max(extent_xy[0], 1e-6)),
                "blueness": float(np.mean(pixels[:, 2] - np.maximum(pixels[:, 0], pixels[:, 1]))),
            }
        )
    record(
        "blobs",
        phase=phase,
        count=len(blobs),
        footprints=[blob["footprint"] for blob in blobs],
        top_z=[blob["top_z"] for blob in blobs],
        blueness=[blob["blueness"] for blob in blobs],
    )
    return {
        "phase": phase,
        "observation": observation,
        "camera": camera,
        "rgb": rgb,
        "depth": depth,
        "table_height": table_height,
        "blobs": blobs,
    }


def _summary(blob: dict[str, Any]) -> dict[str, Any]:
    return {
        "center_xy": blob["geometry"]["center"][:2],
        "top_z": blob["top_z"],
        "footprint": blob["footprint"],
        "aspect": blob["aspect"],
        "blueness": blob["blueness"],
        "pixels": blob["pixels"],
    }


def select_tower_cubes(blobs: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """(cubeA, cubeB, cubeC) from the initial blobs: B is the largest, C the bluer of the two
    4 cm cubes, A the remaining one -- a distractor cylinder (4 cm wide, like cubeA) is
    separated from cubeA by its smaller top-face mask."""
    if len(blobs) < 3:
        raise RuntimeError(f"stack_3_cubes needs >=3 workspace blobs, got {len(blobs)}")
    squareish = [blob for blob in blobs if blob["aspect"] <= MAX_SQUARE_ASPECT]
    pool = sorted(squareish if len(squareish) >= 3 else blobs, key=lambda b: b["footprint"], reverse=True)
    cube_b = pool[0]
    rest = pool[1:]
    cube_c = max(rest, key=lambda b: b["blueness"])
    cube_a = max((b for b in rest if b is not cube_c), key=lambda b: b["pixels"])
    cube_b["geometry"]["center"][2] = cube_b["geometry"]["top_z"] - 0.5 * CUBE_B_SIDE_M
    record("tower_cubes", cubeA=_summary(cube_a), cubeB=_summary(cube_b), cubeC=_summary(cube_c), rejected=len(blobs) - 3)
    return cube_a, cube_b, cube_c


def select_tower_and_cube_a(
    blobs: list[dict[str, Any]], cube_a_initial_xy: np.ndarray, table_height: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    """After B is on C: the tower is the tallest cube-height blob, cubeA the blob nearest
    where it was."""
    blobs = [b for b in blobs if b["top_z"] < table_height + MAX_CUBE_TOP_ABOVE_TABLE_M]
    if len(blobs) < 2:
        raise RuntimeError(f"need the tower and cubeA, got {len(blobs)} cube-height blobs")
    tower = max(blobs, key=lambda b: b["top_z"])
    cube_a = min(
        (b for b in blobs if b is not tower),
        key=lambda b: float(np.linalg.norm(b["geometry"]["center"][:2] - cube_a_initial_xy)),
    )
    record("tower_and_cube_a", tower=_summary(tower), cubeA=_summary(cube_a))
    return tower, cube_a


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, tower=["cubeA", "cubeB", "cubeC"])

    # Stage 1: cubeB onto cubeC.
    initial = perceive_blobs("initial")
    cube_a, cube_b, cube_c = select_tower_cubes(initial["blobs"])
    save_detection_overlay("initial", initial["rgb"], [cube_a, cube_b, cube_c])
    cube_a_initial_xy = np.asarray(cube_a["geometry"]["center"][:2], dtype=np.float64).copy()

    grasp_b = square_top_down_grasp(cube_b["geometry"], CUBE_B_SIDE_M)
    quaternion_b = np.asarray(grasp_b["quaternion"], dtype=np.float64)
    offset_b = pick_object(cube_b, grasp_b)
    place_on_base(cube_c, CUBE_B_SIDE_M, offset_b, quaternion_b)

    # Stage 2: cubeA onto the B-on-C tower.
    look_away(initial["table_height"], quaternion_b)
    after_base = perceive_blobs("after_base")
    tower, cube_a = select_tower_and_cube_a(after_base["blobs"], cube_a_initial_xy, after_base["table_height"])
    save_detection_overlay("after_base", after_base["rgb"], [cube_a, tower])
    grasp_a = square_top_down_grasp(cube_a["geometry"], CUBE_A_SIDE_M)
    quaternion_a = np.asarray(grasp_a["quaternion"], dtype=np.float64)
    offset_a = pick_object(cube_a, grasp_a)
    place_on_base(tower, CUBE_A_SIDE_M, offset_a, quaternion_a)
    look_away(initial["table_height"], quaternion_a)

    diagnostics: dict[str, Any] = {
        "cubeC_center_xy": cube_c["geometry"]["center"][:2].tolist(),
        "tower_top_z_after_base": tower["top_z"],
    }
    try:
        final = perceive_single("final")
        stack_height = float(final["top_z"] - initial["table_height"])
        diagnostics.update(
            {
                "final_top_center_xy": final["top_center_xy"],
                "stack_height_m": stack_height,
                "expected_stack_height_m": CUBE_C_SIDE_M + CUBE_B_SIDE_M + CUBE_A_SIDE_M,
                "final_blob_count": final["blob_count"],
            }
        )
        record("final_diagnostics", stack_height_m=stack_height, final_blob_count=final["blob_count"])
    except Exception as exc:
        diagnostics["verification_error"] = repr(exc)
        record("verification_warning", error=repr(exc))

    RESULT = _jsonable(
        {
            "mode": "S3",
            "llm_calls": 0,
            "grasp_sources": [grasp_b["source"], grasp_a["source"]],
            "table_height_m": initial["table_height"],
            **diagnostics,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
