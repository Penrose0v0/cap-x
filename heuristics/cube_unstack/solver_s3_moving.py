"""Deterministic S3 solver for ``cube_unstack`` under the moving_target_* presets.

The red cube at the bottom of the tower rides a hidden carrier
(capx/envs/simulators/variant_dynamic.py) and the cube(s) on top ride along. Each upper cube
is taken off with the cube_restack moving solver's intercept (observe the cube from a pose
that does not block the camera until a reversal has been seen, hover above the predicted
grasp point, descend at the predicted touchdown with the fingers closing along the motion,
close, lift) and put down on a free table spot that is clear of the WHOLE swept path of the
red cube: the success check measures the put-down cube against the path, not against where
the red cube happens to be, and a cube left on the path would be hit on the next pass. The
red cube is never touched; the check wants it where the carrier has taken it.

Handles the 2-cube tower of the plain presets and, when a blue cube is visible, the 3-cube
tower of ``unstack_3_cubes`` (blue off first, then green; the motion is re-observed for each,
which also re-measures the carrier after the first pick).

The pick anchors the red cube for the 1.5 s the gripper holds the green cube at the stack
(the carrier slides on underneath); the success check allows that lag along the path, so no
attempt is made to time the squeeze against a reversal. 18-27 s of the 75 s horizon. Offline
2026-12-07: 30/30 at 0.03 m/s, 27/30 at 0.06 m/s.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.cube_unstack.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server (restack s3 + hard, unstack move_pose)
from heuristics.cube_restack.solver_s3_moving import *  # noqa: F401,F403 -- inlined by static_solver_server (observe / intercept / park helpers)

record = make_recorder("cube_unstack_moving", TRACE, ARTIFACT_DIR)  # noqa: F405

BOTTOM_COLOUR = "red"


def tower_cubes_top_down() -> list[str]:
    """["green"] for the plain 2-cube tower, ["blue", "green"] when a blue cube is visible."""
    observation = get_observation()  # noqa: F821
    rgb = np.asarray(observation[CAMERA_NAME]["images"]["rgb"], dtype=np.uint8)  # noqa: F405
    has_blue = bool(colour_component_detections(rgb, "blue"))  # noqa: F405
    return ["blue", "green"] if has_blue else ["green"]


def take_off_moving(colour: str, level: int, table_height: float | None, cubes_on_table: list[np.ndarray], t_travel_s: float) -> dict[str, Any]:
    """Observe ``colour`` (tower level ``level``, 0 = bottom), choose a table spot clear of
    the tower's path, intercept the cube and put it down there."""
    model, last = observe_cube_motion(colour, f"observe_{colour}")  # noqa: F405
    if table_height is None:
        table_height = estimate_table_height(  # noqa: F405
            last["observation"], fallback=float(last["center"][2] - (level + 0.5) * CUBE_SIDE_M)  # noqa: F405
        )
    path = swept_path(model)  # noqa: F405
    obstacles = path_obstacle_points(last["observation"], table_height)  # noqa: F405
    park = choose_park_clear_of_path(path, obstacles, cubes_on_table, table_height)  # noqa: F405
    grasp = intercept_cube(model, colour, stack_cube_center_z(table_height, level) + GRASP_ABOVE_CENTER_M, t_travel_s)  # noqa: F405
    quat = np.asarray(grasp["quaternion"])
    choose_twin(park - grasp_offset(), quat, f"place_plan_{colour}")  # noqa: F405
    place_cube(colour, park, grasp_offset(), quat)  # noqa: F405
    look_away(table_height)  # noqa: F405
    return {"model": model, "grasp": grasp, "park_center": park, "table_height": table_height, "path": path}


def main() -> None:
    global RESULT, TABLE_HEIGHT_M

    np.random.seed(0)
    top_down = tower_cubes_top_down()
    record("pipeline_start", mode="S3", llm_calls=0, solver="moving", cube_side_m=CUBE_SIDE_M, take_off=top_down)  # noqa: F405

    table_height: float | None = None
    TABLE_HEIGHT_M = -9.0  # unknown until the first observation (plausible_cube then uses the cube's own height)
    cubes_on_table: list[np.ndarray] = []
    moves: dict[str, dict[str, Any]] = {}
    for i, colour in enumerate(top_down):
        level = len(top_down) - i
        move = take_off_moving(colour, level, table_height, cubes_on_table, T_HOVER_FROM_START_S if i == 0 else T_HOVER_FROM_LOOK_S)  # noqa: F405
        table_height = move["table_height"]
        TABLE_HEIGHT_M = table_height
        cubes_on_table.append(np.asarray(move["park_center"][:2]))
        moves[colour] = move

    diagnostics: dict[str, Any] = {}
    try:
        final = {c: perceive_cube(c, "final") for c in [BOTTOM_COLOUR, *top_down]}  # noqa: F405
        for c, cube in final.items():
            diagnostics[f"final_{c}_center"] = cube["center"]
            diagnostics[f"final_{c}_height_above_table_m"] = float(cube["center"][2] - table_height)
        a, b = moves[top_down[-1]]["path"]
        diagnostics["final_min_path_clearance_m"] = min(
            point_segment_distance(np.asarray(final[c]["center"][:2]), a, b) for c in top_down  # noqa: F405
        )
        record("final_diagnostics", **{k: v for k, v in diagnostics.items() if k.endswith("_m")})
    except Exception as exc:
        diagnostics["verification_error"] = repr(exc)
        record("verification_warning", error=repr(exc))

    RESULT = _jsonable(  # noqa: F405
        {
            "mode": "S3",
            "llm_calls": 0,
            "solver": "moving",
            "table_height_m": table_height,
            "take_off": top_down,
            "park_centers": {c: m["park_center"] for c, m in moves.items()},
            "motion_models": {c: m["model"].summary() for c, m in moves.items()},
            "intercepts": {c: m["grasp"] for c, m in moves.items()},
            "sim_time_s": now_s(),  # noqa: F405
            **diagnostics,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
