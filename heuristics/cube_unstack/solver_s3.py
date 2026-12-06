"""Deterministic S3 solver for ``cube_unstack`` (reverse of cube_stack).

The green cube starts on top of the red cube. Lift it off and put it down on a free spot of
the table, leaving the red cube where it is. Same pipeline as the cube_restack solvers
(colour mask -> RGB-D points -> square top-down grasp -> IK with the joint-limit-clear twin,
hover before every pick); only the task state machine and the choice of where to put the
cube down are new. ``solver_s3_hard.py`` reuses all of it for the 3-cube tower.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.cube_restack.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.cube_restack.solver_s3_hard import *  # noqa: F401,F403 -- inlined by static_solver_server

record = make_recorder("cube_unstack", TRACE, ARTIFACT_DIR)  # noqa: F405

# Cubes to take off, top first; the last tower cube (red) stays.
TOWER_TOP_DOWN = ["green"]
BOTTOM_COLOUR = "red"

# Where a cube may be put down: within reach, inside the camera's view of the table, at
# least PARK_MIN_FROM_CUBE_M from every cube already on the table (the success check wants
# >= 5 cm between centres), and with nothing standing within PARK_FREE_RADIUS_M of it.
PARK_RADII_M = (0.13, 0.17)
PARK_ANGLES_DEG = tuple(range(0, 360, 30))
PARK_X_RANGE_M = (0.32, 0.70)
PARK_Y_LIMIT_M = 0.22
PARK_MIN_FROM_CUBE_M = 0.10
PARK_FREE_RADIUS_M = 0.05
OCCUPIED_ABOVE_TABLE_M = 0.012
OCCUPIED_MIN_POINTS = 25


def move_pose(label: str, position: np.ndarray, quaternion: np.ndarray) -> None:  # overrides cube_restack hard's
    """cube_restack hard's twin logic (re-chosen only at hover/pregrasp/preplace/... labels,
    sticky through a descent), plus a guard it lacks: a descent step whose IK comes back on
    the wrist-flipped branch (margin -1) is re-solved with either twin. Otherwise the arm
    twists through the flipped branch on the way down and can tumble the held cube."""
    global GRIPPER_TWIN_INDEX
    target_position = np.asarray(position, dtype=np.float64).reshape(3)
    target_quaternion = np.asarray(quaternion, dtype=np.float64).reshape(4)
    index = GRIPPER_TWIN_INDEX
    if label.startswith(TWIN_SWITCH_LABELS):  # noqa: F405
        joints, index, margin = solve_ik_symmetric(solve_ik, target_position, target_quaternion, preferred=index, min_margin=MIN_IK_MARGIN_RAD)  # noqa: F405,F821
    else:
        used = target_quaternion if index == 0 else quaternion_wxyz_flipped(target_quaternion)  # noqa: F405
        joints = np.asarray(solve_ik(target_position, used), dtype=np.float64).reshape(7)  # noqa: F821
        margin = franka_ik_margin(joints)  # noqa: F405
        if margin < 0.0:
            joints, index, margin = solve_ik_symmetric(solve_ik, target_position, target_quaternion, preferred=index, min_margin=0.0)  # noqa: F405,F821
            record("flipped_branch_resolved", label=label, twin=index, margin=margin)
    if index != GRIPPER_TWIN_INDEX:
        record("gripper_twin_switch", label=label, twin=index, margin=margin)
        GRIPPER_TWIN_INDEX = index
    record("motion", label=label, position=target_position, quaternion=target_quaternion, twin=index, ik_margin=margin)
    move_to_joints(joints)  # noqa: F821


def table_obstacle_points(observation: dict[str, Any], table_height: float) -> np.ndarray:
    """Base-frame XY of every depth point standing clearly above the table: cubes,
    distractors, anything a cube must not be put down on."""
    camera = observation[CAMERA_NAME]  # noqa: F405
    depth = _depth_2d(camera["images"]["depth"])  # noqa: F405
    points_camera, _ = deproject_mask(depth, camera["intrinsics"], np.ones(depth.shape, dtype=bool))  # noqa: F405
    points = transform_points(camera["pose_mat"], points_camera)  # noqa: F405
    keep = (
        (points[:, 2] > table_height + OCCUPIED_ABOVE_TABLE_M)
        & (points[:, 2] < table_height + 0.20)
        & (points[:, 0] > 0.15)
        & (points[:, 0] < 0.90)
        & (np.abs(points[:, 1]) < 0.45)
    )
    return points[keep, :2]


def choose_park_spot(
    cubes_xy: list[np.ndarray],
    obstacle_xy: np.ndarray,
    tower_xy: np.ndarray,
    table_height: float,
) -> np.ndarray:
    """Free table spot near the tower for the next cube, as a cube-centre target."""
    best: tuple[float, np.ndarray] | None = None
    for radius in PARK_RADII_M:
        for angle in PARK_ANGLES_DEG:
            xy = tower_xy + radius * np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
            if not (PARK_X_RANGE_M[0] < xy[0] < PARK_X_RANGE_M[1] and abs(xy[1]) < PARK_Y_LIMIT_M):
                continue
            if any(np.linalg.norm(xy - np.asarray(c)[:2]) < PARK_MIN_FROM_CUBE_M for c in cubes_xy):
                continue
            near = int(np.sum(np.linalg.norm(obstacle_xy - xy, axis=1) < PARK_FREE_RADIUS_M)) if len(obstacle_xy) else 0
            if near >= OCCUPIED_MIN_POINTS:
                continue
            # Prefer the middle of the reachable workspace and the shorter move.
            cost = abs(xy[0] - 0.50) + 0.35 * abs(xy[1]) + 0.5 * (radius - PARK_RADII_M[0])
            if best is None or cost < best[0]:
                best = (cost, xy)
    if best is None:
        raise RuntimeError(f"No free spot to put a cube down near the tower at {tower_xy}")
    xy = best[1]
    return np.array([xy[0], xy[1], table_height + 0.5 * CUBE_SIDE_M + RELEASE_CLEARANCE_M])  # noqa: F405


# The cube heights in the tower are known: table + (level + 0.5) sides. Depth reads the
# middle cube of a 3-cube tower 1-1.5 cm low once the top cube is gone (the camera sees
# mostly its side face), and a grasp that low closes on the joint with the cube below.
# cube_restack hard's square_top_down_grasp grasps GRASP_BELOW_CENTER_M under the given
# centre (tuned for its high-reading depth); this offset puts the grasp 5 mm above the true
# centre instead, where the restack grasps that work sit.
TOWER_GRASP_ABOVE_CENTER_M = 0.005


def take_off(colour: str, level: int, table_height: float, on_table_xy: list[np.ndarray], tower_xy: np.ndarray) -> dict[str, Any]:
    """Perceive ``colour`` (tower level ``level``, 0 = bottom), pick it and put it down on a
    free spot."""
    moving = perceive_cube(colour, f"take_off_{colour}")  # noqa: F405
    perceived_z = float(moving["center"][2])
    true_center_z = table_height + (level + 0.5) * CUBE_SIDE_M  # noqa: F405
    moving["center"] = np.array([moving["center"][0], moving["center"][1], true_center_z + GRASP_BELOW_CENTER_M + TOWER_GRASP_ABOVE_CENTER_M])  # noqa: F405
    record("tower_height", cube=colour, level=level, perceived_center_z=perceived_z, known_center_z=true_center_z)
    obstacles = table_obstacle_points(moving["observation"], table_height)
    park = choose_park_spot(on_table_xy, obstacles, tower_xy, table_height)
    record("park_target", cube=colour, center=park)
    grasp = square_top_down_grasp(  # noqa: F405
        moving, obstacles_xy=[], place_xy=park[:2], place_obstacles_xy=list(on_table_xy)
    )
    choose_twin(np.asarray(grasp["position"]), np.asarray(grasp["quaternion"]), f"grasp_plan_{colour}")  # noqa: F405
    offset = pick_cube(moving, grasp)  # noqa: F405
    # Cube centre relative to the grasp point, from the known height (not the shifted one).
    offset[2] = true_center_z - float(grasp["position"][2])
    choose_twin(park - offset, np.asarray(grasp["quaternion"]), f"place_plan_{colour}")  # noqa: F405
    place_cube(colour, park, offset, np.asarray(grasp["quaternion"]))  # noqa: F405
    look_away(table_height)  # noqa: F405
    return {"grasp_source": grasp["source"], "park_center": park}


def main() -> None:
    global RESULT, TABLE_HEIGHT_M

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, cube_side_m=CUBE_SIDE_M, take_off=TOWER_TOP_DOWN)  # noqa: F405

    bottom = perceive_cube(BOTTOM_COLOUR, "initial")  # noqa: F405
    table_height = estimate_table_height(  # noqa: F405
        bottom["observation"], fallback=float(bottom["center"][2] - 0.5 * CUBE_SIDE_M)  # noqa: F405
    )
    TABLE_HEIGHT_M = table_height
    tower_xy = np.asarray(bottom["center"][:2], dtype=np.float64)
    on_table_xy: list[np.ndarray] = [tower_xy]
    moves = []
    for i, colour in enumerate(TOWER_TOP_DOWN):
        move = take_off(colour, len(TOWER_TOP_DOWN) - i, table_height, on_table_xy, tower_xy)
        on_table_xy.append(move["park_center"][:2])
        moves.append(move)

    diagnostics: dict[str, Any] = {}
    try:
        final = {c: perceive_cube(c, "final") for c in [BOTTOM_COLOUR, *TOWER_TOP_DOWN]}  # noqa: F405
        for c, cube in final.items():
            diagnostics[f"final_{c}_center"] = cube["center"]
            diagnostics[f"final_{c}_height_above_table_m"] = float(cube["center"][2] - table_height)
        diagnostics["bottom_drift_m"] = float(np.linalg.norm(final[BOTTOM_COLOUR]["center"][:2] - tower_xy))
        record("final_diagnostics", **{k: v for k, v in diagnostics.items() if k.endswith("_m")})
    except Exception as exc:
        diagnostics["verification_error"] = repr(exc)
        record("verification_warning", error=repr(exc))

    RESULT = _jsonable(  # noqa: F405
        {
            "mode": "S3",
            "llm_calls": 0,
            "table_height_m": table_height,
            "grasp_sources": [m["grasp_source"] for m in moves],
            "park_centers": [m["park_center"] for m in moves],
            **diagnostics,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
