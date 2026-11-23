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
# Top-face plateau detection (see top_face_pieces).
PLATEAU_BIN_M = 0.002
PLATEAU_MIN_PIXELS = 40
PLATEAU_MIN_GAP_M = 0.007
PLATEAU_HALF_WIDTH_M = 0.005
TWO_CUBE_EXTENT_M = 0.070
FINGER_GAP_M = 0.015  # open finger sits this far outside the cube face it will close on
NEIGHBOUR_HALF_DIAGONAL_M = 0.036  # half-diagonal of the 5 cm cube
MAX_PIECE_ASPECT = 2.5  # a cube top is square; the side-face strips plateau detection can leave are not  # one cube's top is at most ~0.06 m across (5 cm cube, diagonal view)

record = make_recorder("cube_stack_hard", TRACE, ARTIFACT_DIR)


def finger_clearance(xy: np.ndarray, yaw: float, side_m: float, obstacles_xy: list[np.ndarray]) -> float:
    """Smallest distance from either finger (closing axis = gripper y, at yaw) to any
    neighbouring cube centre, minus that cube's half-diagonal; large when nothing is near."""
    if not obstacles_xy:
        return 1.0
    closing = np.array([-math.sin(yaw), math.cos(yaw)])
    reach = 0.5 * side_m + FINGER_GAP_M
    clearance = 1.0
    for finger in (xy + reach * closing, xy - reach * closing):
        for obstacle in obstacles_xy:
            clearance = min(clearance, float(np.linalg.norm(finger - obstacle)) - NEIGHBOUR_HALF_DIAGONAL_M)
    return clearance


def square_top_down_grasp(
    geometry: dict[str, Any],
    side_m: float,
    obstacles_xy: list[np.ndarray] | None = None,
    place_xy: np.ndarray | None = None,
    place_obstacles_xy: list[np.ndarray] | None = None,
    grasp_z: float | None = None,
) -> dict[str, Any]:
    """Top-down grasp at the cube's centre with the fingers' closing axis along the cube's
    faces: yaw from the OBB of the cube's points. Of the two face pairs, close on the one
    whose fingers stay clearer of neighbouring cubes, both here and (if given) where the
    cube will be put down: the three cubes share a small placement region and often touch."""
    obb = get_oriented_bounding_box_from_3d_points(np.asarray(geometry["points_base"], dtype=np.float64))
    axes = np.asarray(obb["R"], dtype=np.float64)
    horizontal = axes[:2, int(np.argmax(np.linalg.norm(axes[:2, :], axis=0)))]
    base_yaw = math.atan2(horizontal[1], horizontal[0])
    base_yaw = (base_yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    xy = np.asarray(geometry["center"][:2], dtype=np.float64)
    candidates = []
    for yaw in (base_yaw, base_yaw + math.pi / 2 if base_yaw <= 0 else base_yaw - math.pi / 2):
        clearance = finger_clearance(xy, yaw, side_m, obstacles_xy or [])
        if place_xy is not None:
            clearance = min(clearance, finger_clearance(np.asarray(place_xy), yaw, side_m, place_obstacles_xy or []))
        candidates.append((clearance, -abs(yaw), yaw))
    clearance, _, yaw = max(candidates)
    rotation = Rotation.from_euler("z", yaw).as_matrix() @ Rotation.from_quat([0.0, 1.0, 0.0, 0.0]).as_matrix()
    position = np.asarray(geometry["center"], dtype=np.float64).copy()
    position[2] = float(geometry["top_z"]) - 0.5 * side_m - GRASP_BELOW_CENTER_M if grasp_z is None else float(grasp_z)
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
    record("grasp_selected", source=grasp["source"], yaw_deg=grasp["yaw_deg"], finger_clearance_m=clearance, position=position, quaternion=grasp["quaternion"])
    return grasp


# The IK service sometimes answers a far pose (x > ~0.7) with the wrist-flipped branch
# (franka_ik_margin < 0) or with q7 clamped at its limit (margin 0.15): the hand then stops
# 2-8 cm short, or the joint-space move to it swings the arm through the cubes. The gripper is
# symmetric under 180 deg about its approach axis and so is a cube, so each move may use
# either twin. The twin is chosen where it matters most (the grasp / place pose, before the
# descent starts) and kept through the descent: turning the wrist around a cube it is
# closing on knocks the neighbours.
GRIPPER_TWIN_INDEX = 0
MIN_IK_MARGIN_RAD = 0.16  # above the solver's own 0.15 clamp: a clamped q7 is a compromised pose
TWIN_SWITCH_LABELS = ("hover", "pregrasp", "preplace", "look", "lift", "retract")
HOVER_ABOVE_TABLE_M = 0.25  # first waypoint of every pick: a straight joint-space move from the look pose to a low pregrasp can sweep through the tower
TABLE_HEIGHT_M = -0.12  # refreshed from the first perception


def choose_twin(position: np.ndarray, quaternion: np.ndarray, label: str) -> None:
    """Set the twin for the coming sequence from the pose that constrains it most."""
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


def pick_object(detection: dict[str, Any], grasp: dict[str, Any]) -> np.ndarray:  # overrides the base solver's
    """Hover above, approach, grasp, lift. Returns center_minus_grasp offset (base frame)."""
    grasp_pos = np.asarray(grasp["position"], dtype=np.float64)
    quaternion = np.asarray(grasp["quaternion"], dtype=np.float64)
    approach_axis = np.asarray(grasp["approach_axis"], dtype=np.float64)
    pregrasp = grasp_pos - APPROACH_DISTANCE_M * approach_axis
    hover = np.array([grasp_pos[0], grasp_pos[1], TABLE_HEIGHT_M + HOVER_ABOVE_TABLE_M])
    choose_twin(grasp_pos, quaternion, "grasp_plan")
    open_gripper()  # noqa: F821
    move_pose("hover_target", hover, quaternion)
    move_pose("pregrasp_target", pregrasp, quaternion)
    move_pose("grasp_target", grasp_pos, quaternion)
    close_gripper()  # noqa: F821
    move_pose("lift_target", grasp_pos + np.array([0.0, 0.0, LIFT_CLEARANCE_M]), quaternion)
    object_center = np.asarray(detection["geometry"]["center"], dtype=np.float64)
    return object_center - grasp_pos


def place_on_base(base_detection: dict[str, Any], target_side_m: float, center_minus_grasp: np.ndarray, quaternion: np.ndarray) -> None:  # overrides the base solver's
    base_top_z = float(base_detection["geometry"]["top_z"])
    base_center_xy = np.asarray(base_detection["geometry"]["center"][:2], dtype=np.float64)
    desired_target_center = np.array([base_center_xy[0], base_center_xy[1], base_top_z + 0.5 * target_side_m + RELEASE_CLEARANCE_M])
    desired_grasp_position = desired_target_center - np.asarray(center_minus_grasp, dtype=np.float64)
    preplace = desired_grasp_position + np.array([0.0, 0.0, 0.10])
    choose_twin(desired_grasp_position, quaternion, "place_plan")
    move_pose("preplace_target", preplace, quaternion)
    move_pose("place_target", desired_grasp_position, quaternion)
    # Two open commands (60 steps): the 5 cm cube needs the fingers fully clear before the
    # hand rises, or it is dragged up and dropped onto the tower.
    open_gripper()  # noqa: F821
    open_gripper()  # noqa: F821
    move_pose("retract_target", preplace, quaternion)
    record("place_target_command", desired_center=desired_target_center)


def look_away(table_height: float, quaternion: np.ndarray) -> None:
    move_pose(
        "look_pose",
        np.array([LOOK_POSE_XY[0], LOOK_POSE_XY[1], table_height + LOOK_HEIGHT_ABOVE_TABLE_M]),
        quaternion,
    )


def top_face_pieces(
    det: dict[str, Any], points_base: np.ndarray, rgb: np.ndarray, table_height: float
) -> list[dict[str, Any]]:
    """Split one foreground component into cube top faces. Three cubes in the small
    placement region often touch, and the base solver's depth blobs then merge; but their
    tops are horizontal plateaus (4 cm cubes 1 cm below the 5 cm cube, towers higher still),
    so the component's z-histogram has one peak per top. Pixels within a few mm of a peak
    form that top's layer (side faces drop out), the layer's connected components are the
    pieces, and a piece too wide for one cube (two 4 cm cubes touching at the same height)
    is split into its blue and non-blue halves: cubeC is the only blue cube under every
    preset. Falls back to the whole component when no plateau is found."""
    z_image = points_base[:, :, 2]
    mask = det["mask"]
    z_values = z_image[mask]
    z_values = z_values[np.isfinite(z_values)]
    low, high = table_height + 0.02, table_height + 0.16
    counts, edges = np.histogram(z_values, bins=np.arange(low, high + PLATEAU_BIN_M, PLATEAU_BIN_M))
    centers = 0.5 * (edges[:-1] + edges[1:])
    peaks: list[float] = []
    for index in range(len(counts)):
        window = counts[max(0, index - 2) : index + 3]
        if counts[index] >= PLATEAU_MIN_PIXELS and counts[index] == window.max():
            if not peaks or centers[index] - peaks[-1] > PLATEAU_MIN_GAP_M:
                peaks.append(float(centers[index]))
    pieces: list[dict[str, Any]] = []
    blueness = rgb[:, :, 2].astype(np.float64) - np.maximum(rgb[:, :, 0], rgb[:, :, 1]).astype(np.float64)
    for peak in peaks:
        layer = mask & np.isfinite(z_image) & (np.abs(z_image - peak) < PLATEAU_HALF_WIDTH_M)
        for piece in component_detections(layer, points_base, MIN_MASK_PIXELS):
            xy = points_base[piece["mask"]][:, :2]
            xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) and float(np.ptp(xy, axis=0).max()) > TWO_CUBE_EXTENT_M:
                blue_part = piece["mask"] & (blueness > 0)
                other_part = piece["mask"] & ~(blueness > 0)
                halves = [
                    half
                    for part in (blue_part, other_part)
                    for half in component_detections(part, points_base, MIN_MASK_PIXELS)
                ]
                pieces.extend(halves if halves else [piece])
            else:
                pieces.append(piece)
    record("top_face_pieces", plateaus=[round(p - table_height, 3) for p in peaks], pieces=len(pieces))
    return pieces if pieces else [det]


def perceive_blobs(phase: str) -> dict[str, Any]:
    """Every cube top face in the workspace with its fitted geometry, footprint, aspect
    ratio and mean blueness (the base solver's perceive_pair without the pair selection,
    with touching cubes split apart by top_face_pieces)."""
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
    global TABLE_HEIGHT_M
    TABLE_HEIGHT_M = table_height
    fg_mask = workspace_foreground_mask(points_base, valid, table_height)

    blobs: list[dict[str, Any]] = []
    for det in component_detections(fg_mask, points_base, MIN_MASK_PIXELS):
        for piece in top_face_pieces(det, points_base, rgb, table_height):
            try:
                geometry = estimate_object_geometry(
                    points_camera, piece["mask"], camera["pose_mat"], CUBE_A_SIDE_M
                )
            except RuntimeError:
                continue
            extent_xy = np.sort(geometry["obb_extent"][:2])
            if extent_xy[1] / max(extent_xy[0], 1e-6) > MAX_PIECE_ASPECT:
                continue
            pixels = rgb[piece["mask"]].astype(np.float64)
            blobs.append(
                {
                    **piece,
                    "interior": piece["mask"],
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


def select_tower_cubes(
    blobs: list[dict[str, Any]], table_height: float
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """(cubeA, cubeB, cubeC) from the initial blobs: B is the tallest (its 5 cm top sits 1 cm
    above the 4 cm cubes'), C the bluer of the rest, A the remaining one -- a distractor
    cylinder (4 cm wide and tall, like cubeA) is separated from cubeA by its smaller
    top-face mask."""
    blobs = [b for b in blobs if b["top_z"] < table_height + MAX_CUBE_TOP_ABOVE_TABLE_M]
    if len(blobs) < 3:
        raise RuntimeError(f"stack_3_cubes needs >=3 workspace blobs, got {len(blobs)}")
    squareish = [blob for blob in blobs if blob["aspect"] <= MAX_SQUARE_ASPECT]
    pool = sorted(squareish if len(squareish) >= 3 else blobs, key=lambda b: b["top_z"], reverse=True)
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


# --- Colour-first perception -------------------------------------------------------------
# Under the preset the tower cubes keep the task's fixed material colours (cubeA red, cubeB
# green, cubeC blue), which separate touching cubes far more reliably than depth plateaus do,
# and their sides are known, so every height comes from the table plane instead of the
# depth-derived top (which reads 1-2 cm high). The depth pipeline above stays as the fallback
# for scenes where the colours do not resolve (colour-shift variants retint the cubes alike).
TOWER_COLOURS = {"cubeA": "red", "cubeB": "green", "cubeC": "blue"}
CUBE_SIDES_M = {"cubeA": CUBE_A_SIDE_M, "cubeB": CUBE_B_SIDE_M, "cubeC": CUBE_C_SIDE_M}
COLOUR_MIN_CHANNEL = 45
COLOUR_MIN_DOMINANCE = 18
COLOUR_MIN_PIXELS = 60
MIN_CUBE_TOP_ABOVE_TABLE_M = 0.020
TOP_BAND_M = 0.006  # points this close to the top are the top face: yaw and centre come from them
PLACE_DROP_M = 0.006  # release this far above the resting height


class ColourPerceptionError(RuntimeError):
    """A tower cube's colour did not resolve to one usable component."""


def colour_components(rgb: np.ndarray, colour: str) -> list[dict[str, Any]]:
    """Connected components of pixels where ``colour``'s channel dominates the other two."""
    image = np.asarray(rgb, dtype=np.int16)
    channels = {"red": image[..., 0], "green": image[..., 1], "blue": image[..., 2]}
    channel = channels[colour]
    others = [value for key, value in channels.items() if key != colour]
    dominance = channel - np.maximum(others[0], others[1])
    raw = (channel > COLOUR_MIN_CHANNEL) & (dominance > COLOUR_MIN_DOMINANCE)
    structure = np.ones((3, 3), dtype=bool)
    cleaned = ndimage.binary_closing(raw, structure=structure, iterations=2)
    cleaned = ndimage.binary_opening(cleaned, structure=structure, iterations=1)
    labels, count = ndimage.label(cleaned)
    components = []
    for component_id in range(1, count + 1):
        component = labels == component_id
        pixels = int(component.sum())
        if pixels < COLOUR_MIN_PIXELS:
            continue
        rows, cols = np.nonzero(component)
        components.append(
            {
                "mask": component,
                "pixels": pixels,
                "dominance": float(np.median(dominance[component])),
                "box": [float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)],
            }
        )
    return components


def perceive_coloured_cubes(phase: str, names: list[str]) -> dict[str, Any]:
    """Each named tower cube from its colour mask: top-face centre, yaw points and known side.
    Raises ColourPerceptionError when a colour has no component of cube height on the table."""
    observation = get_observation()
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
    depth = _depth_2d(camera["images"]["depth"])
    points_camera, valid = deproject_depth_image(depth, camera["intrinsics"])
    height, width = valid.shape
    points_base = transform_points(camera["pose_mat"], points_camera.reshape(-1, 3)).reshape(height, width, 3)
    flat_points = points_base.reshape(-1, 3)
    finite = np.isfinite(flat_points).all(axis=1)
    if int(finite.sum()) < 1000:
        raise RuntimeError("insufficient finite depth points to estimate table")
    table_height = estimate_table_height(flat_points[finite])
    global TABLE_HEIGHT_M
    TABLE_HEIGHT_M = table_height

    cubes: dict[str, dict[str, Any]] = {}
    for name in names:
        colour = TOWER_COLOURS[name]
        usable = []
        for component in colour_components(rgb, colour):
            points = points_base[component["mask"] & valid]
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) < COLOUR_MIN_PIXELS:
                continue
            top_z = float(np.quantile(points[:, 2], 0.90))
            if not (table_height + MIN_CUBE_TOP_ABOVE_TABLE_M < top_z < table_height + MAX_CUBE_TOP_ABOVE_TABLE_M):
                continue
            centre_xy = points[:, :2].mean(axis=0)
            if not (WORKSPACE_X_RANGE[0] < centre_xy[0] < WORKSPACE_X_RANGE[1] and WORKSPACE_Y_RANGE[0] < centre_xy[1] < WORKSPACE_Y_RANGE[1]):
                continue
            usable.append((component["pixels"], component, top_z, points))
        if not usable:
            raise ColourPerceptionError(f"no {colour} component of cube height for {name} ({phase})")
        _, component, top_z, points = max(usable, key=lambda item: item[0])
        interior = erode_mask(component["mask"], iterations=1)
        mask = interior if int(interior.sum()) >= MIN_MASK_PIXELS else component["mask"]
        geometry = estimate_object_geometry(points_camera, mask, camera["pose_mat"], CUBE_SIDES_M[name])
        top_band = points[points[:, 2] >= top_z - TOP_BAND_M]
        if len(top_band) >= 30:
            geometry["points_base"] = top_band
        cubes[name] = {
            "name": name,
            "colour": colour,
            "mask": component["mask"],
            "interior": interior,
            "box": component["box"],
            "pixels": component["pixels"],
            "dominance": component["dominance"],
            "geometry": geometry,
            "top_z": float(geometry["top_z"]),
            "center_xy": np.asarray(geometry["center"][:2], dtype=np.float64),
            "footprint": float(np.sqrt(np.prod(np.sort(geometry["obb_extent"][:2])))),
        }
    record(
        "colour_perception",
        phase=phase,
        table_height=table_height,
        cubes={name: {"center_xy": cube["center_xy"], "top_z": cube["top_z"], "pixels": cube["pixels"], "dominance": cube["dominance"]} for name, cube in cubes.items()},
    )
    return {"phase": phase, "observation": observation, "camera": camera, "rgb": rgb, "depth": depth, "table_height": table_height, "cubes": cubes}


def resting_base(center_xy: np.ndarray, top_above_table_m: float, table_height: float) -> dict[str, Any]:
    """A base description for place_on_base whose top height comes from the table plane and the
    known cube sides (plus the release drop), not from the biased depth top."""
    return {"geometry": {"center": np.array([center_xy[0], center_xy[1], table_height]), "top_z": table_height + top_above_table_m + PLACE_DROP_M - RELEASE_CLEARANCE_M}}


# The hand is ~0.2 m wide along its closing axis and its body sits ~0.07 m above the TCP, so
# grasping the 4 cm cubeA next to the finished 9 cm tower hits the tower whatever the yaw.
# If cubeA starts closer than this to cubeC (where the tower will stand), it is first moved
# to a clear spot (one extra pick-and-place, well inside the step budget).
CLEAR_OF_TOWER_M = 0.11
RELOCATE_OFFSET_M = 0.16
RELOCATE_X_RANGE = (0.38, 0.72)
RELOCATE_Y_RANGE = (-0.28, 0.28)


def relocation_spot(cube_a_xy: np.ndarray, cube_b_xy: np.ndarray, cube_c_xy: np.ndarray) -> np.ndarray:
    """A reachable spot RELOCATE_OFFSET_M from cubeC, as far from both other cubes as possible."""
    best = None
    for angle in np.linspace(0.0, 2 * math.pi, 16, endpoint=False):
        spot = cube_c_xy + RELOCATE_OFFSET_M * np.array([math.cos(angle), math.sin(angle)])
        if not (RELOCATE_X_RANGE[0] < spot[0] < RELOCATE_X_RANGE[1] and RELOCATE_Y_RANGE[0] < spot[1] < RELOCATE_Y_RANGE[1]):
            continue
        score = min(float(np.linalg.norm(spot - cube_b_xy)), float(np.linalg.norm(spot - cube_c_xy)) + 0.05)
        if best is None or score > best[0]:
            best = (score, spot)
    return best[1] if best is not None else cube_a_xy + np.array([-RELOCATE_OFFSET_M, 0.0])


def relocate_cube_a(initial: dict[str, Any]) -> None:
    table_height = initial["table_height"]
    cube_a, cube_b, cube_c = (initial["cubes"][name] for name in ("cubeA", "cubeB", "cubeC"))
    spot = relocation_spot(cube_a["center_xy"], cube_b["center_xy"], cube_c["center_xy"])
    record("relocate_cube_a", from_xy=cube_a["center_xy"], to_xy=spot, distance_to_cube_c=float(np.linalg.norm(cube_a["center_xy"] - cube_c["center_xy"])))
    grasp_a = square_top_down_grasp(
        cube_a["geometry"], CUBE_A_SIDE_M, obstacles_xy=[cube_b["center_xy"], cube_c["center_xy"]], place_xy=spot,
        place_obstacles_xy=[cube_b["center_xy"], cube_c["center_xy"]], grasp_z=table_height + 0.5 * CUBE_A_SIDE_M,
    )
    offset_a = pick_object(cube_a, grasp_a)
    place_on_base(resting_base(spot, 0.0, table_height), CUBE_A_SIDE_M, offset_a, np.asarray(grasp_a["quaternion"], dtype=np.float64))
    cube_a["center_xy"] = np.asarray(spot, dtype=np.float64)


def stack_colour_stage_1(initial: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """cubeB onto cubeC from the colour perception. Returns (grasp_b, cubeA xy, cubeC xy)."""
    table_height = initial["table_height"]
    cube_a, cube_b, cube_c = (initial["cubes"][name] for name in ("cubeA", "cubeB", "cubeC"))
    save_detection_overlay("initial", initial["rgb"], [cube_b, cube_c])
    if float(np.linalg.norm(cube_a["center_xy"] - cube_c["center_xy"])) < CLEAR_OF_TOWER_M:
        relocate_cube_a(initial)
    grasp_b = square_top_down_grasp(
        cube_b["geometry"], CUBE_B_SIDE_M,
        obstacles_xy=[cube_a["center_xy"], cube_c["center_xy"]], place_xy=cube_c["center_xy"], place_obstacles_xy=[cube_a["center_xy"]],
        grasp_z=table_height + 0.5 * CUBE_B_SIDE_M,
    )
    quaternion_b = np.asarray(grasp_b["quaternion"], dtype=np.float64)
    offset_b = pick_object(cube_b, grasp_b)
    place_on_base(resting_base(cube_c["center_xy"], CUBE_C_SIDE_M, table_height), CUBE_B_SIDE_M, offset_b, quaternion_b)
    return grasp_b, cube_a["center_xy"].copy(), cube_c["center_xy"].copy()


def stack_colour_stage_2(after_base: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """cubeA onto the B-on-C tower (its top is cubeB's top face). Returns (grasp_a, tower)."""
    table_height = after_base["table_height"]
    cube_a, tower = after_base["cubes"]["cubeA"], after_base["cubes"]["cubeB"]
    save_detection_overlay("after_base", after_base["rgb"], [cube_a, tower])
    grasp_a = square_top_down_grasp(
        cube_a["geometry"], CUBE_A_SIDE_M, obstacles_xy=[tower["center_xy"]], place_xy=tower["center_xy"],
        grasp_z=table_height + 0.5 * CUBE_A_SIDE_M,
    )
    quaternion_a = np.asarray(grasp_a["quaternion"], dtype=np.float64)
    offset_a = pick_object(cube_a, grasp_a)
    place_on_base(resting_base(tower["center_xy"], CUBE_C_SIDE_M + CUBE_B_SIDE_M, table_height), CUBE_A_SIDE_M, offset_a, quaternion_a)
    return grasp_a, tower


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, tower=["cubeA", "cubeB", "cubeC"])
    perception_modes: list[str] = []
    xy_of = lambda blob: np.asarray(blob["geometry"]["center"][:2], dtype=np.float64)

    # Stage 1: cubeB onto cubeC.
    try:
        initial = perceive_coloured_cubes("initial", ["cubeA", "cubeB", "cubeC"])
        grasp_b, cube_a_initial_xy, cube_c_xy = stack_colour_stage_1(initial)
        perception_modes.append("colour")
    except ColourPerceptionError as exc:
        record("colour_fallback", phase="initial", error=repr(exc))
        initial = perceive_blobs("initial")
        cube_a, cube_b, cube_c = select_tower_cubes(initial["blobs"], initial["table_height"])
        save_detection_overlay("initial", initial["rgb"], [cube_a, cube_b, cube_c])
        cube_a_initial_xy = xy_of(cube_a).copy()
        cube_c_xy = xy_of(cube_c).copy()
        others = [xy_of(b) for b in initial["blobs"] if b is not cube_b and b is not cube_c]
        grasp_b = square_top_down_grasp(
            cube_b["geometry"], CUBE_B_SIDE_M,
            obstacles_xy=others + [xy_of(cube_c)], place_xy=xy_of(cube_c), place_obstacles_xy=others,
        )
        offset_b = pick_object(cube_b, grasp_b)
        place_on_base(cube_c, CUBE_B_SIDE_M, offset_b, np.asarray(grasp_b["quaternion"], dtype=np.float64))
        perception_modes.append("depth")
    quaternion_b = np.asarray(grasp_b["quaternion"], dtype=np.float64)

    # Stage 2: cubeA onto the B-on-C tower.
    look_away(initial["table_height"], quaternion_b)
    try:
        after_base = perceive_coloured_cubes("after_base", ["cubeA", "cubeB"])
        grasp_a, tower = stack_colour_stage_2(after_base)
        tower_top_z = float(tower["top_z"])
        perception_modes.append("colour")
    except ColourPerceptionError as exc:
        record("colour_fallback", phase="after_base", error=repr(exc))
        after_base = perceive_blobs("after_base")
        tower, cube_a = select_tower_and_cube_a(after_base["blobs"], cube_a_initial_xy, after_base["table_height"])
        save_detection_overlay("after_base", after_base["rgb"], [cube_a, tower])
        grasp_a = square_top_down_grasp(
            cube_a["geometry"], CUBE_A_SIDE_M,
            obstacles_xy=[xy_of(b) for b in after_base["blobs"] if b is not cube_a], place_xy=xy_of(tower),
            place_obstacles_xy=[xy_of(b) for b in after_base["blobs"] if b is not cube_a and b is not tower],
        )
        offset_a = pick_object(cube_a, grasp_a)
        place_on_base(tower, CUBE_A_SIDE_M, offset_a, np.asarray(grasp_a["quaternion"], dtype=np.float64))
        tower_top_z = float(tower["top_z"])
        perception_modes.append("depth")
    look_away(initial["table_height"], np.asarray(grasp_a["quaternion"], dtype=np.float64))

    diagnostics: dict[str, Any] = {
        "cubeC_center_xy": cube_c_xy.tolist(),
        "tower_top_z_after_base": tower_top_z,
        "perception_modes": perception_modes,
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
