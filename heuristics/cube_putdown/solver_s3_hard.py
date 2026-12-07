"""S3 solver for ``cube_putdown`` under the ``putdown_target_zone`` preset: the cube has to be
set down with its centre inside a green square marked on the table. Same pipeline as
``solver_s3.py`` plus a carry: find the square (green-dominant pixels on the table plane),
move the held cube over it, re-measure and correct the cube's xy and height, put it down.

The camera sees the held cube's front face, so the median of its points sits about half a
side nearer the camera than the cube centre; ``cube_centre_xy`` shifts it back.
"""

from __future__ import annotations

from heuristics.cube_putdown.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server

record = make_recorder("cube_putdown_hard", TRACE, ARTIFACT_DIR)  # noqa: F405

CARRY_GAP_M = 0.06  # cube bottom above the table while carrying it over the square
GREEN_DOMINANCE_MIN = 0.25
ZONE_MAX_HEIGHT_M = 0.008  # marker points lie on the table plane
ZONE_MIN_PIXELS = 150


def perceive_zone() -> np.ndarray:
    scene = _scene("zone")  # noqa: F405
    image = scene["rgb"].astype(np.int16)
    green_dom = (image[:, :, 1] - np.maximum(image[:, :, 0], image[:, :, 2])) / 255.0
    points = scene["points_base"]
    on_table = np.isfinite(points).all(axis=2) & (np.abs(points[:, :, 2] - scene["table_height"]) < ZONE_MAX_HEIGHT_M)
    mask = _largest_component(on_table & (green_dom > GREEN_DOMINANCE_MIN))  # noqa: F405
    if int(mask.sum()) < ZONE_MIN_PIXELS:
        raise RuntimeError(f"target square not found ({int(mask.sum())} px)")
    pts = points[mask]
    # Box centre from robust extremes (a hand or cube can hide part of the square).
    centre = 0.5 * (np.quantile(pts[:, :2], 0.02, axis=0) + np.quantile(pts[:, :2], 0.98, axis=0))
    record("zone", centre_xy=centre, pixels=int(mask.sum()))
    return centre


def cube_centre_xy(held: dict[str, Any]) -> np.ndarray:
    observation = get_observation()
    camera_xy = np.asarray(observation[CAMERA_NAME]["pose_mat"], dtype=np.float64)[:2, 3]  # noqa: F405
    towards_camera = camera_xy - held["centre_xy"]
    towards_camera /= max(float(np.linalg.norm(towards_camera)), 1e-6)
    return held["centre_xy"] - 0.5 * CUBE_SIDE_M * towards_camera  # noqa: F405


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0)
    state: dict[str, Any] = {}

    start = perceive_held_cube("initial")  # noqa: F405
    table = start["table_height"]
    zone = perceive_zone()
    half = 0.5 * CUBE_SIDE_M  # noqa: F405

    # Carry: the hand is taken to be at the cube centre (grasped about its middle).
    # Across at the start height first, then down, so the cube never sweeps low over the table.
    across = np.array([zone[0], zone[1], max(start["bottom_z"], table + CARRY_GAP_M) + half])
    move_down_pose("across", across, state)  # noqa: F405
    carry = np.array([zone[0], zone[1], table + CARRY_GAP_M + half])
    move_down_pose("carry", carry, state)  # noqa: F405

    over = perceive_held_cube("carry")  # noqa: F405
    hover = carry.copy()
    hover[:2] += zone - cube_centre_xy(over)
    hover[2] -= float(np.clip(over["bottom_z"] - table, 0.0, 0.12)) - HOVER_GAP_M  # noqa: F405
    move_down_pose("hover", hover, state)  # noqa: F405

    check = perceive_held_cube("hover")  # noqa: F405
    remaining = float(np.clip(check["bottom_z"] - table, -0.01, 0.06))
    place = hover.copy()
    place[2] -= remaining + PRESS_M  # noqa: F405
    move_down_pose("place", place, state)  # noqa: F405

    open_gripper()
    retreat = place.copy()
    retreat[2] += RETREAT_M  # noqa: F405
    move_down_pose("retreat", retreat, state)  # noqa: F405

    RESULT = _jsonable(  # noqa: F405
        {
            "mode": "S3",
            "llm_calls": 0,
            "table_height_m": table,
            "zone_xy": zone,
            "hover_cube_xy": cube_centre_xy(check),
            "place": place,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
