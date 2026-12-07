"""Deterministic S3 solver for ``cube_putdown`` (reverse of cube_lifting).

The episode starts with the cube already grasped and lifted, so there is nothing on the table
to perceive and no grasp to plan. Built on the cube_lifting solver's perception (depth
deprojection, table-plane estimate, workspace bounds); no LLM/VLM query, no privileged state.

Pipeline:
1. Find the held cube: pixels above the table plane inside the workspace that are red-dominant
   (baseline / mild tint); otherwise SAM3 ("cube", then "object held by the gripper") limited
   to the same in-air region. Its lowest visible points give the cube's bottom height.
2. Move the hand straight down (top-down orientation) until the cube bottom is
   ``HOVER_GAP_M`` above the table. The hand pose is never observed, so this first target
   assumes the grasp point is the cube centre (bottom + half a side).
3. Look again and correct: the remaining gap (measured cube bottom minus table) is what the
   hand still has to come down, plus ``PRESS_M`` so the cube is on the table, not above it,
   when the fingers open. This also absorbs any grasp offset or IK error of step 2.
4. Open the gripper, then retract ``RETREAT_M`` straight up.
"""

from __future__ import annotations

from heuristics.cube_lifting.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server

record = make_recorder("cube_putdown", TRACE, ARTIFACT_DIR)  # noqa: F405

HOVER_GAP_M = 0.020
PRESS_M = 0.003
RETREAT_M = 0.12
CUBE_SIDE_M = 0.042  # Lift's cube: 4.0-4.4 cm sides
IN_AIR_MIN_M = 0.012  # above the table plane
IN_AIR_MAX_M = 0.40
RED_DOMINANCE_MIN = 0.12
SAM3_PROMPTS = ("cube", "object held by the gripper")


def _scene(phase: str) -> dict[str, Any]:
    observation = get_observation()
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
    depth = _depth_2d(camera["images"]["depth"])
    points_camera, valid = deproject_depth_image(depth, camera["intrinsics"])
    height, width = valid.shape
    points_base = transform_points(camera["pose_mat"], points_camera.reshape(-1, 3)).reshape(height, width, 3)
    flat = points_base.reshape(-1, 3)
    finite = np.isfinite(flat).all(axis=1)
    table_height = estimate_table_height(flat[finite])
    in_air = (
        valid
        & np.isfinite(points_base).all(axis=2)
        & (points_base[:, :, 0] > WORKSPACE_X_RANGE[0])
        & (points_base[:, :, 0] < WORKSPACE_X_RANGE[1])
        & (points_base[:, :, 1] > WORKSPACE_Y_RANGE[0])
        & (points_base[:, :, 1] < WORKSPACE_Y_RANGE[1])
        & (points_base[:, :, 2] > table_height + IN_AIR_MIN_M)
        & (points_base[:, :, 2] < table_height + IN_AIR_MAX_M)
    )
    return {
        "phase": phase,
        "rgb": rgb,
        "points_base": points_base,
        "table_height": table_height,
        "in_air": in_air,
    }


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = ndimage.sum(mask, labels, index=range(1, count + 1))
    return labels == (1 + int(np.argmax(sizes)))


def _cube_mask(scene: dict[str, Any]) -> tuple[np.ndarray, str]:
    image = scene["rgb"].astype(np.int16)
    red_dom = (image[:, :, 0] - np.maximum(image[:, :, 1], image[:, :, 2])) / 255.0
    red = scene["in_air"] & (red_dom > RED_DOMINANCE_MIN)
    red = ndimage.binary_opening(red, structure=np.ones((3, 3), dtype=bool))
    if int(red.sum()) >= MIN_MASK_PIXELS:
        return _largest_component(red), "red_dominance"
    for prompt in SAM3_PROMPTS:
        try:
            results = segment_sam3_text_prompt(scene["rgb"], prompt)
        except Exception as exc:  # perception service hiccup: try the next prompt
            record("sam3_error", prompt=prompt, error=repr(exc))
            continue
        best = None
        for result in sorted(results, key=lambda r: -float(r.get("score", 0.0))):
            mask = np.asarray(result["mask"], dtype=bool) & scene["in_air"]
            # The cube, not the whole arm: a few hundred pixels, not tens of thousands.
            if MIN_MASK_PIXELS <= int(mask.sum()) <= 6000:
                best = mask
                break
        if best is not None:
            return _largest_component(best), f"sam3:{prompt}"
    raise RuntimeError("held cube not found in the camera image")


def perceive_held_cube(phase: str) -> dict[str, Any]:
    scene = _scene(phase)
    mask, source = _cube_mask(scene)
    mask = erode_mask(mask, iterations=1)
    points = scene["points_base"][mask]
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < MIN_MASK_PIXELS // 2:
        raise RuntimeError(f"only {len(points)} depth points on the held cube")
    bottom = float(np.quantile(points[:, 2], 0.03))
    top = float(np.quantile(points[:, 2], 0.97))
    centre_xy = np.median(points[:, :2], axis=0)
    result = {
        "table_height": scene["table_height"],
        "bottom_z": bottom,
        "top_z": top,
        "centre_xy": centre_xy,
        "gap": bottom - scene["table_height"],
        "pixels": int(mask.sum()),
        "source": source,
    }
    record("held_cube", phase=phase, **{k: v for k, v in result.items()})
    return result


def move_down_pose(label: str, position: np.ndarray, state: dict[str, Any]) -> None:
    joints, twin, margin = solve_ik_symmetric(
        solve_ik, position, TOP_DOWN_QUATERNION_WXYZ, preferred=state.get("twin", 0)
    )
    state["twin"] = twin
    record("motion", label=label, position=position, twin=twin, ik_margin=margin)
    move_to_joints(joints)


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0)
    state: dict[str, Any] = {}

    start = perceive_held_cube("initial")
    table = start["table_height"]
    hover = np.array(
        [start["centre_xy"][0], start["centre_xy"][1], table + HOVER_GAP_M + 0.5 * CUBE_SIDE_M]
    )
    move_down_pose("hover", hover, state)

    check = perceive_held_cube("hover")
    # The table estimate is steadier than one frame's cube bottom; keep the first one.
    remaining = float(np.clip(check["bottom_z"] - table, -0.01, 0.06))
    place = hover.copy()
    place[2] -= remaining + PRESS_M
    move_down_pose("place", place, state)

    open_gripper()
    retreat = place.copy()
    retreat[2] += RETREAT_M
    move_down_pose("retreat", retreat, state)

    RESULT = _jsonable(
        {
            "mode": "S3",
            "llm_calls": 0,
            "table_height_m": table,
            "initial_gap_m": start["gap"],
            "hover_gap_m": check["gap"],
            "place": place,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
