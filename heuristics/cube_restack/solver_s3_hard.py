"""Deterministic S3 solver for ``cube_restack`` under the ``stack_3_cubes`` level-up preset.

The preset adds cubeC (blue, 4 cm) standing on its own and asks for the tower cubeA (red)
on cubeB (green) on cubeC, with cubeC resting on the table. The scene starts as in the base
task: green on top of red. The base solver (solver_s3.py, inlined by the stub server)
parks green on the table and then stacks red on it; here green goes straight onto blue,
which exposes red, and red then goes onto green. Perception and the pick/place motions are
the base solver's (its colour segmentation knows blue for this preset); grasps are not:
a three-cube tower tolerates far less placement error than a two-cube stack, and
Contact-GraspNet's tilted, off-centre candidates let the cube swing in the fingers, so each
cube is grasped top-down at its centre with the fingers aligned to its faces.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.cube_restack.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


# robot0_robotview looks at the robot from across the table, so a gripper hovering over a
# freshly placed cube hides the cubes behind it (the exposed red cube's top in particular).
# Before looking again the arm is parked high over the base, where it only covers the
# robot's own body in the image.
LOOK_POSE_XY = np.array([0.30, 0.0], dtype=np.float64)
LOOK_HEIGHT_ABOVE_TABLE_M = 0.30
# Grasp this far below the cube's centre: the depth-derived top of a cube reads up to ~2 cm
# high for the green cube on its stack, and a grasp that lands at the true top edge slips
# (the GraspNet grasps the base solver succeeds with sit about this much below the centre).
GRASP_BELOW_CENTER_M = 0.010

record = make_recorder("cube_restack_hard", TRACE, ARTIFACT_DIR)


FINGER_GAP_M = 0.015  # an open finger sits this far outside the cube face it will close on
NEIGHBOUR_HALF_DIAGONAL_M = 0.030  # half-diagonal of a 4 cm cube, with a little slack


def finger_clearance(xy: np.ndarray, yaw: float, obstacles_xy: list[np.ndarray]) -> float:
    """Smallest distance from either finger (closing axis = gripper y, at yaw) to any
    neighbouring cube centre, minus that cube's half-diagonal; large when nothing is near."""
    if not obstacles_xy:
        return 1.0
    closing = np.array([-math.sin(yaw), math.cos(yaw)])
    reach = 0.5 * CUBE_SIDE_M + FINGER_GAP_M
    clearance = 1.0
    for finger in (xy + reach * closing, xy - reach * closing):
        for obstacle in obstacles_xy:
            clearance = min(clearance, float(np.linalg.norm(finger - np.asarray(obstacle)[:2])) - NEIGHBOUR_HALF_DIAGONAL_M)
    return clearance


def square_top_down_grasp(
    perception: dict[str, Any],
    obstacles_xy: list[np.ndarray] | None = None,
    place_xy: np.ndarray | None = None,
    place_obstacles_xy: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Top-down grasp at the cube's centre with the fingers' closing axis along the cube's
    faces: yaw from the OBB of the cube's points. Of the two face pairs, close on the one
    whose fingers stay clearer of the neighbouring cubes, both here and where the cube will
    be put down: the cubes spawn within a few cm of each other and a descending finger can
    topple the tower next door."""
    obb = get_oriented_bounding_box_from_3d_points(np.asarray(perception["points_base"], dtype=np.float64))
    axes = np.asarray(obb["R"], dtype=np.float64)
    horizontal = axes[:2, int(np.argmax(np.linalg.norm(axes[:2, :], axis=0)))]
    base_yaw = math.atan2(horizontal[1], horizontal[0])
    base_yaw = (base_yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    xy = np.asarray(perception["center"][:2], dtype=np.float64)
    candidates = []
    for yaw in (base_yaw, base_yaw + math.pi / 2 if base_yaw <= 0 else base_yaw - math.pi / 2):
        clearance = finger_clearance(xy, yaw, obstacles_xy or [])
        if place_xy is not None:
            clearance = min(clearance, finger_clearance(np.asarray(place_xy)[:2], yaw, place_obstacles_xy or []))
        candidates.append((clearance, -abs(yaw), yaw))
    clearance, _, yaw = max(candidates)
    rotation = Rotation.from_euler("z", yaw).as_matrix() @ Rotation.from_quat([0.0, 1.0, 0.0, 0.0]).as_matrix()
    position = np.asarray(perception["center"], dtype=np.float64).copy()
    position[2] -= GRASP_BELOW_CENTER_M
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
        "finger_clearance_m": clearance,
    }
    record(
        "grasp_selected",
        colour=perception["colour"],
        source=grasp["source"],
        yaw_deg=grasp["yaw_deg"],
        finger_clearance_m=clearance,
        position=position,
        quaternion=grasp["quaternion"],
    )
    return grasp


# See cube_stack/solver_s3_hard.py: use whichever 180-deg twin of a pose the IK solves clear
# of the joint limits, chosen at the grasp / place pose and kept through the descent.
GRIPPER_TWIN_INDEX = 0
MIN_IK_MARGIN_RAD = 0.16
TWIN_SWITCH_LABELS = ("hover", "pregrasp", "preplace", "look", "lift", "retract")


def choose_twin(position: np.ndarray, quaternion: np.ndarray, label: str) -> None:
    global GRIPPER_TWIN_INDEX
    _, index, margin = solve_ik_symmetric(solve_ik, position, quaternion, preferred=GRIPPER_TWIN_INDEX, min_margin=MIN_IK_MARGIN_RAD)  # noqa: F821
    if index != GRIPPER_TWIN_INDEX:
        record("gripper_twin_switch", label=label, twin=index, margin=margin)
    GRIPPER_TWIN_INDEX = index


def move_pose(label: str, position: np.ndarray, quaternion: np.ndarray) -> None:  # overrides the base solver's
    global GRIPPER_TWIN_INDEX
    target_position = np.asarray(position, dtype=np.float64).reshape(3)
    target_quaternion = np.asarray(quaternion, dtype=np.float64).reshape(4)
    if label.startswith(TWIN_SWITCH_LABELS):
        joints, index, margin = solve_ik_symmetric(solve_ik, target_position, target_quaternion, preferred=GRIPPER_TWIN_INDEX, min_margin=MIN_IK_MARGIN_RAD)  # noqa: F821
        if index != GRIPPER_TWIN_INDEX:
            record("gripper_twin_switch", label=label, twin=index, margin=margin)
            GRIPPER_TWIN_INDEX = index
    else:
        index = GRIPPER_TWIN_INDEX
        quaternion_used = target_quaternion if index == 0 else quaternion_wxyz_flipped(target_quaternion)
        joints = np.asarray(solve_ik(target_position, quaternion_used), dtype=np.float64).reshape(7)  # noqa: F821
        margin = franka_ik_margin(joints)
    record("motion", label=label, position=target_position, quaternion=target_quaternion, twin=index, ik_margin=margin)
    move_to_joints(joints)  # noqa: F821


HOVER_ABOVE_TABLE_M = 0.25  # first waypoint of a pick: the joint-space move from the look pose to a low pregrasp can sweep through the tower
TABLE_HEIGHT_M = -0.12  # set in main from the first perception


def pick_cube(perception: dict[str, Any], grasp: dict[str, Any]) -> np.ndarray:  # overrides the base solver's
    position = np.asarray(grasp["position"], dtype=np.float64)
    quaternion = np.asarray(grasp["quaternion"], dtype=np.float64)
    approach_axis = np.asarray(grasp["approach_axis"], dtype=np.float64)
    pregrasp = position - APPROACH_DISTANCE_M * approach_axis
    hover = np.array([position[0], position[1], TABLE_HEIGHT_M + HOVER_ABOVE_TABLE_M])
    open_gripper()  # noqa: F821
    move_pose(f"hover_{perception['colour']}", hover, quaternion)
    move_pose(f"pregrasp_{perception['colour']}", pregrasp, quaternion)
    move_pose(f"grasp_{perception['colour']}", position, quaternion)
    close_gripper()  # noqa: F821
    move_pose(f"lift_{perception['colour']}", position + np.array([0.0, 0.0, LIFT_DISTANCE_M]), quaternion)
    return np.asarray(perception["center"], dtype=np.float64) - position


def look_away(table_height: float) -> None:
    move_pose(
        "look_pose",
        np.array([LOOK_POSE_XY[0], LOOK_POSE_XY[1], table_height + LOOK_HEIGHT_ABOVE_TABLE_M]),
        TOP_DOWN_QUATERNION_WXYZ,
    )


def center_on_top_of(base_cube: dict[str, Any]) -> np.ndarray:
    """Where a cube's centre has to be for it to rest on ``base_cube``."""
    return np.array(
        [
            base_cube["center"][0],
            base_cube["center"][1],
            base_cube["top_z"] + 0.5 * CUBE_SIDE_M + RELEASE_CLEARANCE_M,
        ],
        dtype=np.float64,
    )


def move_cube_onto(colour: str, base_colour: str, phase: str) -> dict[str, Any]:
    """Perceive both cubes, pick ``colour`` and place it on ``base_colour``."""
    moving = perceive_cube(colour, phase)
    base_cube = perceive_cube(base_colour, phase)
    # Green comes off the red cube, which stays where green was; red leaves nothing behind.
    left_behind = [moving["center"][:2]] if colour == "green" else []
    grasp = square_top_down_grasp(
        moving, obstacles_xy=[base_cube["center"][:2]], place_xy=base_cube["center"][:2], place_obstacles_xy=left_behind
    )
    choose_twin(np.asarray(grasp["position"]), np.asarray(grasp["quaternion"]), f"grasp_plan_{colour}")
    offset = pick_cube(moving, grasp)
    target = center_on_top_of(base_cube)
    record("stack_target", cube=colour, base=base_colour, center=target)
    choose_twin(target - offset, np.asarray(grasp["quaternion"]), f"place_plan_{colour}")
    place_cube(colour, target, offset, np.asarray(grasp["quaternion"]))
    return {"grasp_source": grasp["source"], "commanded_center": target}


def main() -> None:
    global RESULT

    # Makes the small-noise OBB helper deterministic across identical trials.
    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, cube_side_m=CUBE_SIDE_M, tower=["red", "green", "blue"])

    # Stage 1: green (on top of red) onto blue.
    green_initial = perceive_cube("green", "table_height")
    table_height = estimate_table_height(
        green_initial["observation"],
        fallback=float(green_initial["center"][2] - 1.5 * CUBE_SIDE_M),
    )
    global TABLE_HEIGHT_M
    TABLE_HEIGHT_M = table_height
    green_move = move_cube_onto("green", "blue", "initial")
    # Stage 2: the now exposed red onto green.
    look_away(table_height)
    red_move = move_cube_onto("red", "green", "red_exposed")
    look_away(table_height)

    # Perception-based postcondition diagnostics are deliberately non-fatal:
    # the simulator's task_completed flag remains the authoritative score.
    diagnostics: dict[str, Any] = {
        "commanded_green_center": green_move["commanded_center"],
        "commanded_red_center": red_move["commanded_center"],
    }
    try:
        final = {colour: perceive_cube(colour, "final_tower") for colour in ("red", "green", "blue")}
        diagnostics.update(
            {
                f"final_{colour}_center": cube["center"] for colour, cube in final.items()
            }
        )
        diagnostics["xy_error_red_green_m"] = float(
            np.linalg.norm(final["red"]["center"][:2] - final["green"]["center"][:2])
        )
        diagnostics["xy_error_green_blue_m"] = float(
            np.linalg.norm(final["green"]["center"][:2] - final["blue"]["center"][:2])
        )
        diagnostics["tower_height_m"] = float(final["red"]["center"][2] - final["blue"]["center"][2])
        diagnostics["expected_tower_height_m"] = 2 * CUBE_SIDE_M
        record(
            "final_diagnostics",
            xy_error_red_green_m=diagnostics["xy_error_red_green_m"],
            xy_error_green_blue_m=diagnostics["xy_error_green_blue_m"],
            tower_height_m=diagnostics["tower_height_m"],
        )
    except Exception as exc:
        diagnostics["verification_error"] = repr(exc)
        record("verification_warning", error=repr(exc))

    RESULT = _jsonable(
        {
            "mode": "S3",
            "llm_calls": 0,
            "grasp_sources": [green_move["grasp_source"], red_move["grasp_source"]],
            **diagnostics,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
