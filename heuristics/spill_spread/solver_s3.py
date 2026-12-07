"""Hard-coded S3 heuristic for ``spill_spread``: press the sponge over the whole marked region.

Built on the spill_wipe solver (its table-height measurement, flat-pad IK and raster
helpers) and heuristics/common.py. No ground truth:

1. Table plane from depth (spill_wipe's ``measure_table_z``).
2. The marked region(s) = strongly yellow pixels (chroma, so lighting presets only scale
   them) lying on the table plane in the robot0_robotview RGB-D frame, split into
   connected components; each component's base-frame xy bounding box is a region.
3. Each region is rastered with the pad pressed lightly on the table (commanded TCP
   ``PRESS_HOVER_M`` above the table top: flat, ~80-100 N), in strips along x whose pad
   footprint (0.12 m along y, 0.06 m along x) stays inside the region, so nothing is
   pressed outside it. Every strip is entered from above, inside the region.
4. Look again from a pose that does not hide the table; yellow still showing (no stain
   deposited there yet) gets its own strips, while the budget lasts.
5. Lift the sponge clear of the table.

Arm handling (the part that needed work): the pad is symmetric under a 180-deg yaw, so each
pose has two IK twins. Near the robot base both sit close to the wrist-flip boundary and the
IK service's answers alternate between postures; a posture change with the pad pressed
drags it centimetres out of the region. So: keep the twin closest to the previous joints
(``solve_ik_flat``), re-send cached joints when settling on one target, do any big posture
change in the air (``pressed_move``), and re-solve when the pad is not level after settling
(``settle_at``; tilt from the robot's own end-effector quaternion, proprioception only).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.spill_wipe.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


# The pad underside sits ~0.024 m below the commanded TCP. Commanded 0.016-0.02 m above the
# table top it rests flat on it at ~80-180 N; 0.025 m does not touch, and pressing deeper
# than ~0.01 m tilts the pad so one edge lifts and deposits less. Depth reads the table top
# ~1 mm high, so 0.02 lands in the flat band.
PRESS_HOVER_M = 0.02
LIFT_HEIGHT_M = 0.08
# Pad footprint half sizes in the base frame (DOWN_WXYZ puts the 0.12 m side along base y;
# its collision boxes reach 0.03 m along x) and how far inside the region edge it is kept.
PAD_HALF_Y_M = 0.06
PAD_HALF_X_M = 0.03
# Inset of the pad edge from the region edge. The outermost marker centres are 0.02 m inside
# it and the deposit footprint (corner geoms) is 0.12 x 0.05 m, so these leave 9 mm (x) and
# 8 mm (y) of footprint beyond the outermost markers while absorbing ~1-2 cm of IK tracking
# error near the robot base before the pad touches the table outside the region.
EDGE_INSET_X_M = 0.006
EDGE_INSET_Y_M = 0.012
STRIP_SPACING_MAX_M = 0.085  # strips overlap by >= 0.035 m of the 0.12 m swath
WAYPOINT_STEP_SPREAD_M = 0.03
# One 10-step move does not finish the 6 cm descent onto the table (the pad is still ~4 mm
# above it), so the strip start is commanded this many times before the stroke begins.
PRESS_SETTLE_MOVES = 3
# Region perception: a yellow pixel has min(R, G) well above B relative to its brightness.
YELLOW_CHROMA = 0.35
MIN_REGION_PIXELS = 150
LEFTOVER_CELL_M = 0.005
LEFTOVER_OPEN_CELLS = 3
MIN_LEFTOVER_CELLS = 6
REGION_WINDOW_LOW_XY = np.array([0.20, -0.36], dtype=np.float64)
REGION_WINDOW_HIGH_XY = np.array([0.72, 0.36], dtype=np.float64)
LOOK_POSE_XY = np.array([0.30, 0.0], dtype=np.float64)
LOOK_HEIGHT_M = 0.15
MAX_MOP_ROUNDS = 2
MOVE_BUDGET = 380  # 4000 sim steps / 10 per move, minus slack

record = make_recorder("spill_spread", TRACE, json_lines=True)
MOVES = 0
YAW_INDEX = 0
LAST_JOINTS: "np.ndarray | None" = None
MIN_LIMIT_MARGIN_RAD = 0.05
IK_ATTEMPTS = 2
FLIP_Q6_RAD = 3.5
# A level pad reads < 1 deg in the air and 1-3 deg pressed on the table.
MAX_PAD_TILT_DEG = 4.5
SETTLE_RETRIES = 2
LAST_TARGET: "np.ndarray | None" = None
# A pressed move whose IK answer swings some joint further than this is done through the air.
JUMP_LIMIT_RAD = 0.6
RECONFIGURE_MOVES = 3  # a ~200 deg wrist swing needs more than one 10-step move
CURRENT_XY = np.zeros(2)


def table_points() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rgb (H, W, 3) float, base-frame points (H, W, 3) with NaN where depth is invalid, mask
    of valid pixels)."""
    observation = get_observation()  # noqa: F821
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.float64)
    depth = depth_2d(camera["images"]["depth"])
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    cam_points = deproject(np.where(valid, depth, 1.0), camera["intrinsics"])
    points = transform_points(camera["pose_mat"], cam_points.reshape(-1, 3)).reshape(depth.shape + (3,))
    points[~valid] = np.nan
    return rgb, points, valid


def yellow_mask(rgb: np.ndarray, points: np.ndarray, valid: np.ndarray, table_z: float) -> np.ndarray:
    brightness = rgb.max(axis=2) + 1e-6
    chroma = (np.minimum(rgb[:, :, 0], rgb[:, :, 1]) - rgb[:, :, 2]) / brightness
    with np.errstate(invalid="ignore"):
        on_table = (
            valid
            & (np.abs(points[:, :, 2] - table_z) < 0.012)
            & (points[:, :, 0] > REGION_WINDOW_LOW_XY[0])
            & (points[:, :, 0] < REGION_WINDOW_HIGH_XY[0])
            & (points[:, :, 1] > REGION_WINDOW_LOW_XY[1])
            & (points[:, :, 1] < REGION_WINDOW_HIGH_XY[1])
        )
    return on_table & (chroma > YELLOW_CHROMA) & (brightness > 60)


def perceive_regions(table_z: float, phase: str, min_pixels: int) -> list[dict[str, Any]]:
    """Yellow components on the table: base-frame xy box (low, high) and pixel count."""
    rgb, points, valid = table_points()
    mask = yellow_mask(rgb, points, valid, table_z)
    labels, count = ndimage.label(mask)
    regions = []
    for component_id in range(1, count + 1):
        component = labels == component_id
        pixels = int(component.sum())
        if pixels < min_pixels:
            continue
        xy = points[component][:, :2]
        low = np.quantile(xy, 0.005, axis=0)
        high = np.quantile(xy, 0.995, axis=0)
        regions.append({"low": low, "high": high, "pixels": pixels})
    regions.sort(key=lambda r: float(r["low"][1]))
    record(
        "region_perception",
        phase=phase,
        yellow_pixels=int(mask.sum()),
        regions=[{"low": r["low"], "high": r["high"], "pixels": r["pixels"]} for r in regions],
    )
    return regions


def perceive_leftovers(table_z: float, phase: str) -> list[dict[str, Any]]:
    """Yellow still showing after a pass, as base-frame boxes. A fully stained region still
    shows thin yellow slivers along its edges (the 5 mm tall stain discs hide the far edge and
    expose the near one, and round discs leave the corners), so the yellow pixels are binned
    into LEFTOVER_CELL_M cells and opened with a LEFTOVER_OPEN_CELLS-cell square first:
    only patches at least that wide in both directions count."""
    rgb, points, valid = table_points()
    mask = yellow_mask(rgb, points, valid, table_z)
    leftovers: list[dict[str, Any]] = []
    if mask.any():
        cells = np.round(points[mask][:, :2] / LEFTOVER_CELL_M).astype(int)
        origin = cells.min(axis=0)
        shape = cells.max(axis=0) - origin + 1 + 2 * LEFTOVER_OPEN_CELLS
        grid = np.zeros(tuple(shape), dtype=bool)
        grid[tuple((cells - origin + LEFTOVER_OPEN_CELLS).T)] = True
        opened = ndimage.binary_opening(grid, structure=np.ones((LEFTOVER_OPEN_CELLS, LEFTOVER_OPEN_CELLS), dtype=bool))
        labels, count = ndimage.label(opened)
        for component_id in range(1, count + 1):
            idx = np.argwhere(labels == component_id)
            if len(idx) < MIN_LEFTOVER_CELLS:
                continue
            xy = (idx + origin - LEFTOVER_OPEN_CELLS) * LEFTOVER_CELL_M
            leftovers.append({"low": xy.min(axis=0) - LEFTOVER_CELL_M / 2, "high": xy.max(axis=0) + LEFTOVER_CELL_M / 2, "cells": int(len(idx))})
    record("leftover_perception", phase=phase, yellow_pixels=int(mask.sum()), leftovers=leftovers)
    return leftovers


def solve_ik_flat(position: np.ndarray) -> np.ndarray:
    """Joints for the flat pad at ``position`` in either of its two 180-deg yaws (the pad is
    symmetric): answers on the wrist-flipped branch or near a joint limit last (the pad lands
    tilted and centimetres off), then the one closest to the previous move's joints. Close
    to the robot base both yaws sit near the wrist-flip boundary, and the margin-first rule
    (solve_ik_symmetric) alternates between them; each switch swings the wrist ~200 deg with
    the pad pressed on the table and drags it centimetres out of the region."""
    global YAW_INDEX
    target = np.asarray(position, dtype=np.float64)
    if LAST_JOINTS is not None and LAST_TARGET is not None and np.allclose(target, LAST_TARGET, atol=1e-4):
        # Repeating a target (settling a descent) re-sends the same joints: a fresh IK call
        # answers with a different null-space posture each time and the pressed arm wobbles.
        return LAST_JOINTS
    twins = (DOWN_WXYZ, quaternion_wxyz_flipped(DOWN_WXYZ))
    candidates = []
    for index in (YAW_INDEX, 1 - YAW_INDEX):
        for _ in range(IK_ATTEMPTS):
            joints = np.asarray(solve_ik(target, twins[index]), dtype=np.float64).reshape(7)  # noqa: F821
            if not np.isfinite(joints).all():
                continue
            limit_margin = float(np.minimum(joints - FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD - joints).min())
            # franka_ik_margin's wrist-flip test (q6 > 3.3 or |q5| > 2.4) also flags the clean
            # flat-pad answers close to the robot base (q6 3.2-3.4 there, with |q5| < 2);
            # only the |q5| part and a higher q6 bound mark the tilted branch here.
            flipped = abs(joints[4]) > WRIST_FLIP_Q5_RAD or joints[5] > FLIP_Q6_RAD
            jump = float(np.abs(joints - LAST_JOINTS).max()) if LAST_JOINTS is not None else 0.0
            candidates.append((limit_margin < MIN_LIMIT_MARGIN_RAD or flipped, jump, index, joints))
            if not candidates[-1][0]:
                break
    if not candidates:
        raise RuntimeError(f"IK returned non-finite joints for {target}")
    candidates.sort(key=lambda c: (c[0], c[1]))
    _, _, YAW_INDEX, joints = candidates[0]
    return joints


def counted_move(position: np.ndarray, joints: "np.ndarray | None" = None) -> bool:
    """Flat-pad move against the move budget; False (and no motion) once it is spent."""
    global MOVES, LAST_JOINTS, LAST_TARGET
    if MOVES >= MOVE_BUDGET:
        return False
    if joints is None:
        joints = solve_ik_flat(position)
    move_to_joints(joints)  # noqa: F821
    LAST_JOINTS = joints
    LAST_TARGET = np.asarray(position, dtype=np.float64).copy()
    MOVES += 1
    return True


def pressed_move(target: np.ndarray, lift_z: float) -> bool:
    """A move with the pad on the table. If its IK answer is a different arm configuration
    (some joint swings more than JUMP_LIMIT_RAD), the swing would drag the pressed pad
    centimetres sideways, out of the region: lift straight up first, reconfigure in the air
    above the target, then come down."""
    target = np.asarray(target, dtype=np.float64)
    joints = solve_ik_flat(target)
    if LAST_JOINTS is None or float(np.abs(joints - LAST_JOINTS).max()) <= JUMP_LIMIT_RAD:
        return counted_move(target, joints)
    record("reconfigure_in_air", target=target, jump=float(np.abs(joints - LAST_JOINTS).max()), moves=MOVES)
    here = CURRENT_XY.copy()
    above = np.array([target[0], target[1], lift_z])
    ok = counted_move(np.array([here[0], here[1], lift_z]))
    above_joints = solve_ik_flat(above)
    ok = ok and counted_move(above, above_joints) and settle_at(above, RECONFIGURE_MOVES - 1, "reconfigure")
    return ok and settle_at(target, PRESS_SETTLE_MOVES, "press_after_reconfigure", lift_z)


def pad_tilt_deg() -> float:
    """Angle between the pad normal and vertical, from the robot's own end-effector pose
    (proprioception, robot0_eef_quat, xyzw)."""
    quat_xyzw = np.asarray(get_observation()["robot0_eef_quat"], dtype=np.float64)  # noqa: F821
    normal = Rotation.from_quat(quat_xyzw).as_matrix()[:, 2]
    return float(np.degrees(np.arccos(min(1.0, abs(normal[2])))))


def settle_at(target: np.ndarray, moves: int, label: str, lift_z: "float | None" = None) -> bool:
    """Repeat the move to ``target`` (same joints) until the arm has arrived, then check the
    pad is level. Now and then the IK service answers with a posture that misses the target
    by centimetres with the pad tilted; the next fresh answer then swings the arm while the
    pad is coming down. A tilted pad gets a fresh IK answer and another settle; with
    ``lift_z`` (a pressed target) the pad is lifted first, so the new posture is not taken
    with the pad on the table."""
    global LAST_TARGET
    target = np.asarray(target, dtype=np.float64)
    for attempt in range(1 + SETTLE_RETRIES):
        if not all(counted_move(target) for _ in range(moves)):
            return False
        tilt = pad_tilt_deg()
        if tilt <= MAX_PAD_TILT_DEG:
            return True
        record("pad_tilted", label=label, target=target, tilt_deg=tilt, attempt=attempt, moves=MOVES)
        if attempt == SETTLE_RETRIES:
            break
        if lift_z is not None and not counted_move(np.array([target[0], target[1], lift_z])):
            return False
        LAST_TARGET = None
    return True


def set_current_xy(x: float, y: float) -> bool:
    CURRENT_XY[:] = (x, y)
    return True


def travel(from_xyz: np.ndarray, to_xyz: np.ndarray, step: float = 0.04) -> bool:
    start = np.asarray(from_xyz, dtype=np.float64)
    end = np.asarray(to_xyz, dtype=np.float64)
    count = max(1, int(math.ceil(float(np.linalg.norm(end - start)) / step)))
    for k in range(1, count + 1):
        if not counted_move(start + (end - start) * k / count):
            return False
    return True


def strip_axis(low: float, high: float, half_pad: float, max_spacing: float, inset: float) -> np.ndarray:
    """Pad centre positions along one axis keeping the pad ``inset`` inside [low, high]: from
    edge to edge, at most max_spacing apart (one centred position if the region is narrower)."""
    first, last = low + half_pad + inset, high - half_pad - inset
    if last <= first:
        return np.array([(low + high) / 2])
    count = max(1, int(math.ceil((last - first) / max_spacing)))
    return np.linspace(first, last, count + 1)


def press_region(low: np.ndarray, high: np.ndarray, table_z: float, current: np.ndarray, label: str) -> np.ndarray:
    """Raster one region box with the pad pressed; returns the last commanded xyz (raised)."""
    press_z = table_z + PRESS_HOVER_M
    lift_z = table_z + LIFT_HEIGHT_M
    ys = strip_axis(float(low[1]), float(high[1]), PAD_HALF_Y_M, STRIP_SPACING_MAX_M, EDGE_INSET_Y_M)
    xs = strip_axis(float(low[0]), float(high[0]), PAD_HALF_X_M, WAYPOINT_STEP_SPREAD_M, EDGE_INSET_X_M)
    if abs(current[1] - ys[-1]) < abs(current[1] - ys[0]):
        ys = ys[::-1]
    record("press_plan", label=label, low=low, high=high, strip_ys=ys, xs=xs, moves_so_far=MOVES)
    for row, y_value in enumerate(ys):
        row_xs = xs if row % 2 == 0 else xs[::-1]
        if row == 0 and abs(current[0] - xs[-1]) < abs(current[0] - xs[0]):
            xs = xs[::-1]
            row_xs = xs
        entry_above = np.array([row_xs[0], y_value, lift_z])
        # Raise, travel above the strip start, and put the pad down inside the region.
        if not (
            counted_move(np.array([current[0], current[1], lift_z]))
            and travel(np.array([current[0], current[1], lift_z]), entry_above)
            and set_current_xy(row_xs[0], y_value)
            and pressed_move(np.array([row_xs[0], y_value, press_z]), lift_z)
            and settle_at(np.array([row_xs[0], y_value, press_z]), PRESS_SETTLE_MOVES - 1, "press", lift_z)
        ):
            record("budget_exhausted", label=label, row=row, total_moves=MOVES)
            return np.array([row_xs[0], y_value, lift_z])
        current = np.array([row_xs[0], y_value, press_z])
        for x_value in row_xs[1:]:
            ok = pressed_move(np.array([x_value, y_value, press_z]), lift_z)
            set_current_xy(x_value, y_value)
            if not ok:
                record("budget_exhausted", label=label, row=row, total_moves=MOVES)
                return current
            current = np.array([x_value, y_value, press_z])
    counted_move(np.array([current[0], current[1], lift_z]))
    record("press_complete", label=label, strips=len(ys), total_moves=MOVES)
    return np.array([current[0], current[1], lift_z])


def leftover_box(region: dict[str, Any], low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A leftover yellow patch grown to a full pad footprint, clipped to its region box."""
    centre = 0.5 * (region["low"] + region["high"])
    half = np.maximum(0.5 * (region["high"] - region["low"]), [PAD_HALF_X_M + EDGE_INSET_X_M, PAD_HALF_Y_M + EDGE_INSET_Y_M])
    box_low = np.maximum(centre - half, low)
    box_high = np.minimum(centre + half, high)
    # Keep a pad-sized box even when clipping at the region edge shrank it.
    need = 2 * np.array([PAD_HALF_X_M + EDGE_INSET_X_M, PAD_HALF_Y_M + EDGE_INSET_Y_M])
    short = need - (box_high - box_low)
    for axis in range(2):
        if short[axis] > 0:
            if box_low[axis] - short[axis] >= low[axis]:
                box_low[axis] -= short[axis]
            else:
                box_high[axis] = min(high[axis], box_high[axis] + short[axis])
    return box_low, box_high


def main() -> None:
    record("pipeline_start", mode="S3", llm_calls=0, privileged_state=False, strategy="region_press_raster")
    table_z = measure_table_z()
    regions = perceive_regions(table_z, "initial", MIN_REGION_PIXELS)
    if not regions:
        raise RuntimeError("no yellow marked region found on the table")
    boxes = [(r["low"].copy(), r["high"].copy()) for r in regions]
    current = np.array([0.45, 0.0, table_z + LOOK_HEIGHT_M])
    for index, (low, high) in enumerate(boxes):
        current = press_region(low, high, table_z, current, f"region{index}")

    for round_index in range(MAX_MOP_ROUNDS):
        look = np.array([LOOK_POSE_XY[0], LOOK_POSE_XY[1], table_z + LOOK_HEIGHT_M])
        if not travel(current, look):
            break
        current = look
        leftovers = perceive_leftovers(table_z, f"mop_up_{round_index}")
        planned = []
        for leftover in leftovers:
            centre = 0.5 * (leftover["low"] + leftover["high"])
            for low, high in boxes:
                if np.all(centre >= low - 0.01) and np.all(centre <= high + 0.01):
                    planned.append(leftover_box(leftover, low, high))
                    break
        record("mop_up_plan", round=round_index, boxes=[[b[0], b[1]] for b in planned], moves_so_far=MOVES)
        if not planned:
            break
        for index, (low, high) in enumerate(planned):
            current = press_region(low, high, table_z, current, f"mop{round_index}_{index}")

    counted_move(np.array([current[0], current[1], table_z + LOOK_HEIGHT_M]))
    record("spread_complete", total_moves=MOVES)


if __name__ == "__main__":
    main()
