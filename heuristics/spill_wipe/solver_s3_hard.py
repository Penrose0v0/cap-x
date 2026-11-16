"""Deterministic S3 solver for ``spill_wipe`` under the ``harder_spill`` level-up preset.

harder_spill scatters 260 markers in two clusters over 92% of the table (marker centres
x 0.25..0.67 m, |y| <= 0.35 m in the base frame, against 0.33..0.59 / 0.22 for the base
task) with the same 4000-step budget. Every commanded move costs 10 sim steps, so about
400 moves are available; the base solver's blind two-pass raster of the whole region
(solver_s3.py, inlined by the stub server) would need ~550 here, so this solver looks
before it wipes:

1. Dirt = dark pixels on the table plane in the robot0_robotview RGB-D frame (the dirt
   texture is ~4x darker than the table; depth puts a pixel on the table plane).
2. Raster only the strips (along x, 0.09 m apart; the pad, kept flat, sweeps a 0.12 m
   swath) that contain dirt, each over its own x-extent.
3. The camera only sees |y| < ~0.27 m of the table. Where dirt reaches the visible edge,
   the cluster probably continues off-screen, so that side's outer strip is swept over
   the full marker x-range, blind.
4. Wiped markers turn invisible: look again from a pose that doesn't hide the table and
   mop up what's left, while moves remain.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.spill_wipe.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


# Marker centres lie in x 0.25..0.67, |y| <= 0.348 (table_half_size * coverage_factor -
# line_width / 2 around the arena origin 0.46 m ahead of the base); the table plane is
# measured over a slightly larger window.
TABLE_WINDOW_LOW_XY = np.array([0.21, -0.40], dtype=np.float64)
TABLE_WINDOW_HIGH_XY = np.array([0.71, 0.40], dtype=np.float64)
MARKER_X_RANGE_M = (0.25, 0.67)
# robot0_robotview's footprint on the table ends near |y| = 0.27 m; dirt seen beyond
# VISIBLE_EDGE_Y_M means the cluster probably continues off-screen on that side.
VISIBLE_EDGE_Y_M = 0.19  # dirt this far out (the view narrows toward the far corners) may continue off-screen
BLIND_STRIP_YS_M = (0.305,)  # one pass covers |y| 0.244..0.366: the whole off-screen band
PAD_HALF_SWATH_M = 0.06  # the pad's 0.12 m side lies along base y
# The pad's underside is ~0.02 m below the TCP: commanded 0.016 m above the table it rests flat
# (measured tilt < 3 deg) and every marker under it is wiped in one pass; the base solver's
# 0.006 m presses it 0.014 m into the table, tilting it 10-20 deg so one lifted edge misses
# markers and the pad is dragged 1-2 cm off its commanded x.
WIPE_HOVER_HARD_M = 0.016
STRIP_SPACING_M = 0.09  # every cell within 0.045 m of a strip centre, inside the flat pad's swath
WAYPOINT_STEP_HARD_M = 0.045  # a flat pad wipes everything under it at this step (0.08 does not)
X_MARGIN_M = 0.03
DARK_FRACTION = 0.5  # dirt pixel: luminance below this fraction of the table's median
CELL_M = 0.01
# A move gets 10 control steps, enough for a 0.03 m waypoint but not for a jump between
# strips, so transits are broken into short steps too (slightly longer: they are not wiping).
TRANSIT_STEP_M = 0.04
MOVE_BUDGET = 392  # 4000 sim steps / 10 per move, minus slack
MAX_LOOK_ROUNDS = 8  # the budget, not this, is the usual stop
# Insurance raster of the whole marker region once nothing visible is left: the camera never
# sees |y| > ~0.25 and misses dim markers under some lighting, and the budget (about 390
# moves against ~100-180 used) easily covers its ~95 moves. Off-screen bands go first.
INSURANCE_STRIP_YS_M = (-0.305, 0.305, -0.218, 0.218, -0.131, 0.131, -0.044, 0.044)
INSURANCE_RESERVE_MOVES = 25  # keep this many moves for a last look-and-mop-up
# Dirt still there after its strip was swept gets two retries with the strip pulled toward
# the table's centre line and lengthened (the pad may not land flat at the far edge); a
# third identical sighting ends the run, since more of the same would not help.
RETRY_Y_SHIFT_M = 0.03
RETRY_X_EXTEND_M = 0.05
MAX_STUCK_RETRIES = 2
LOOK_POSE_XY = np.array([0.30, 0.0], dtype=np.float64)  # hover near the base: it hides only x < 0.30
LOOK_HEIGHT_M = 0.15

record = make_recorder("spill_wipe_hard", TRACE, json_lines=True)
MOVES = 0

# The pad is symmetric under 180 deg about the approach axis, so each move has two
# equivalent orientations. Far out on the table the IK service sometimes answers with the
# wrist-flipped branch (see franka_ik_margin): the pad then sits 2-4 cm off and one edge
# lifts 1-4 cm, leaving the markers under it. Keep whichever yaw solves cleanly; switching
# costs a wrist turn that the next couple of 10-step moves absorb.
PAD_YAWS_WXYZ = (DOWN_WXYZ, np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64))
MIN_JOINT_MARGIN_RAD = 0.10
IK_ATTEMPTS = 2
PAD_YAW_INDEX = 0


def solve_ik_flat(position: np.ndarray) -> np.ndarray:
    """Joints for the pad flat at ``position``, in the first of its two yaws (current one
    first) that solves clear of the joint limits; else the best-margin answer."""
    global PAD_YAW_INDEX
    best: tuple[np.ndarray, float, int] | None = None
    for index in (PAD_YAW_INDEX, 1 - PAD_YAW_INDEX):
        for _ in range(IK_ATTEMPTS):
            joints = np.asarray(solve_ik(position, PAD_YAWS_WXYZ[index]), dtype=np.float64).reshape(7)  # noqa: F821
            if not np.isfinite(joints).all():
                continue
            margin = franka_ik_margin(joints)
            if best is None or margin > best[1]:
                best = (joints, margin, index)
            if margin >= MIN_JOINT_MARGIN_RAD:
                if index != PAD_YAW_INDEX:
                    record("pad_yaw_switch", yaw_index=index, position=position, margin=margin, moves=MOVES)
                    PAD_YAW_INDEX = index
                return joints
    if best is None:
        raise RuntimeError(f"IK returned non-finite joints for {position}")
    record("ik_fallback", position=position, margin=best[1], moves=MOVES)
    return best[0]


def counted_move(position: np.ndarray) -> bool:
    """A flat-pad move against the budget: False (and no motion) once the budget is spent."""
    global MOVES
    if MOVES >= MOVE_BUDGET:
        return False
    move_to_joints(solve_ik_flat(np.asarray(position, dtype=np.float64)))  # noqa: F821
    MOVES += 1
    return True


def perceive_dirt(phase: str) -> tuple[float, np.ndarray]:
    """Table z and the 1 cm grid cells (base-frame xy, shape (N, 2)) holding dark pixels
    on the table plane."""
    observation = get_observation()  # noqa: F821
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.float64)
    depth = depth_2d(camera["images"]["depth"])
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    points = transform_points(camera["pose_mat"], deproject(depth, camera["intrinsics"])[valid])
    luminance = rgb[valid].mean(axis=1)

    in_window = (
        (points[:, 0] >= TABLE_WINDOW_LOW_XY[0])
        & (points[:, 0] <= TABLE_WINDOW_HIGH_XY[0])
        & (points[:, 1] >= TABLE_WINDOW_LOW_XY[1])
        & (points[:, 1] <= TABLE_WINDOW_HIGH_XY[1])
    )
    window_z = points[in_window, 2]
    window_z = window_z[np.isfinite(window_z)]
    table_z = float(np.median(window_z)) if len(window_z) >= 100 else TABLE_Z_FALLBACK_M
    if abs(table_z - TABLE_Z_FALLBACK_M) > 0.08:
        table_z = TABLE_Z_FALLBACK_M
    # Markers are 1 cm tall discs on the table top. The band must not reach below the top:
    # the table's dark side faces would otherwise read as dirt along the near edge.
    on_table = in_window & (points[:, 2] > table_z - 0.004) & (points[:, 2] < table_z + 0.02)
    table_luminance = float(np.median(luminance[on_table])) if on_table.any() else 255.0
    dark = (
        on_table
        & (luminance < DARK_FRACTION * table_luminance)
        & (points[:, 0] > MARKER_X_RANGE_M[0] - 0.02)
        & (points[:, 0] < MARKER_X_RANGE_M[1] + 0.02)
        & (np.abs(points[:, 1]) < BLIND_STRIP_YS_M[-1] + 0.03)
    )
    cells = (
        np.unique(np.round(points[dark, :2] / CELL_M).astype(int), axis=0) * CELL_M
        if dark.any()
        else np.zeros((0, 2), dtype=np.float64)
    )
    record(
        "dirt_perception",
        phase=phase,
        table_z=table_z,
        table_luminance=table_luminance,
        dark_pixels=int(dark.sum()),
        cells=int(len(cells)),
        cells_low_xy=cells.min(axis=0) if len(cells) else None,
        cells_high_xy=cells.max(axis=0) if len(cells) else None,
    )
    return table_z, cells


def plan_strips(
    cells: np.ndarray, blind_sides: list[float], retry: int = 0
) -> list[tuple[float, float, float]]:
    """Strips (y, x_low, x_high) along x: evenly spaced <= STRIP_SPACING_M apart over the
    dirt's y-extent (so every cell is within 0.025 m of a strip, well inside the pad's
    swath), each limited to the x-extent of the cells in its swath, plus the off-screen
    strips over the full marker x-range on each side in ``blind_sides``. ``retry`` > 0
    re-plans dirt an earlier pass did not remove: the strip is pulled toward the table's
    centre line and lengthened, in case the pad could not be put down flat at the edge."""
    strips: list[tuple[float, float, float]] = []
    if len(cells):
        y_min, y_max = float(cells[:, 1].min()), float(cells[:, 1].max())
        count = max(1, int(math.ceil((y_max - y_min) / STRIP_SPACING_M)))
        half = (y_max - y_min) / (2 * count)
        for y_value in np.linspace(y_min + half, y_max - half, count):
            band = cells[np.abs(cells[:, 1] - y_value) <= PAD_HALF_SWATH_M]
            if len(band) == 0:
                continue
            y_strip = float(y_value) - math.copysign(RETRY_Y_SHIFT_M * retry, y_value)
            strips.append(
                (
                    y_strip,
                    max(float(band[:, 0].min()) - X_MARGIN_M - RETRY_X_EXTEND_M * retry, TABLE_WINDOW_LOW_XY[0]),
                    min(float(band[:, 0].max()) + X_MARGIN_M + RETRY_X_EXTEND_M * retry, TABLE_WINDOW_HIGH_XY[0]),
                )
            )
    for side in blind_sides:
        for y_abs in BLIND_STRIP_YS_M:
            strips.append((side * y_abs, MARKER_X_RANGE_M[0] - X_MARGIN_M, MARKER_X_RANGE_M[1] + X_MARGIN_M))
    strips.sort(key=lambda strip: strip[0])
    return strips


def transit(from_xy: np.ndarray, to_xy: np.ndarray, z: float) -> bool:
    """Move the pad from one xy to another at height z in TRANSIT_STEP_M steps (the last
    one lands exactly on ``to_xy``); False once the budget runs out."""
    start = np.asarray(from_xy, dtype=np.float64)
    end = np.asarray(to_xy, dtype=np.float64)
    count = max(1, int(math.ceil(float(np.linalg.norm(end - start)) / TRANSIT_STEP_M)))
    for step in range(1, count + 1):
        xy = start + (end - start) * step / count
        if not counted_move([xy[0], xy[1], z]):
            return False
    return True


def wipe_strips(
    strips: list[tuple[float, float, float]], wipe_z: float, start_xy: np.ndarray, label: str
) -> np.ndarray:
    """From ``start_xy`` (pad raised), sweep the strips in y order, each from the end nearer
    the pad, transiting between them at wipe height. Returns the last commanded xy."""
    current_xy = np.asarray(start_xy, dtype=np.float64)
    moves_before = MOVES
    for index, (y_value, x_low, x_high) in enumerate(strips):
        xs = inclusive_axis(x_low, x_high, WAYPOINT_STEP_HARD_M)
        if abs(current_xy[0] - x_high) < abs(current_xy[0] - x_low):
            xs = xs[::-1]
        entry = np.array([xs[0], y_value])
        if index == 0:
            # Fly to the first strip and enter it from above rather than dragging the pad.
            reached = transit(current_xy, entry, wipe_z + APPROACH_HEIGHT_M) and counted_move(
                [entry[0], entry[1], wipe_z]
            )
        else:
            reached = transit(current_xy, entry, wipe_z)
        current_xy = entry
        if not reached:
            record("budget_exhausted", label=label, strips_done=index, total_moves=MOVES)
            return current_xy
        for x_value in xs[1:]:
            if not counted_move([x_value, y_value, wipe_z]):
                record("budget_exhausted", label=label, strips_done=index, total_moves=MOVES)
                return current_xy
            current_xy = np.array([x_value, y_value])
    record("strips_complete", label=label, strips=len(strips), moves=MOVES - moves_before, total_moves=MOVES)
    return current_xy


def look_again(current_xy: np.ndarray, wipe_z: float, table_z: float, phase: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Raise the pad, move to the look pose and perceive; None once the budget is spent."""
    if not (
        counted_move([current_xy[0], current_xy[1], wipe_z + APPROACH_HEIGHT_M])
        and transit(current_xy, LOOK_POSE_XY, table_z + LOOK_HEIGHT_M)
    ):
        return None
    _, cells = perceive_dirt(phase)
    return LOOK_POSE_XY.copy(), cells


def wipe_visible(
    cells: np.ndarray, current_xy: np.ndarray, wipe_z: float, table_z: float, blind_swept: dict[float, int], label: str, max_rounds: int
) -> tuple[np.ndarray, np.ndarray]:
    """Look-and-wipe rounds over the visible dirt (plus the off-screen band of any side where
    dirt reaches the view's edge) until nothing is seen, the same cells persist through the
    retries, or the budget runs out. Returns (last xy, last cells)."""
    previous_cells: np.ndarray | None = None
    stuck_rounds = 0
    for round_index in range(max_rounds):
        if previous_cells is not None and len(cells) == len(previous_cells) and np.allclose(cells, previous_cells):
            stuck_rounds += 1
            if stuck_rounds > MAX_STUCK_RETRIES:
                record("stuck", label=label, round=round_index, cells=int(len(cells)), total_moves=MOVES)
                break
        else:
            stuck_rounds = 0
        previous_cells = cells
        blind_sides = [
            side
            for side in (-1.0, 1.0)
            if len(cells) and np.any(side * cells[:, 1] > VISIBLE_EDGE_Y_M) and blind_swept[side] < 2
        ]
        strips = plan_strips(cells, blind_sides, retry=stuck_rounds)
        record(
            "plan",
            label=label,
            round=round_index,
            retry=stuck_rounds,
            strips=[[round(v, 3) for v in strip] for strip in strips],
            blind_sides=blind_sides,
            moves_so_far=MOVES,
        )
        if not strips:
            break
        for side in blind_sides:
            blind_swept[side] += 1
        current_xy = wipe_strips(strips, wipe_z, current_xy, f"{label}_{round_index}")
        if MOVES >= MOVE_BUDGET or round_index == max_rounds - 1:
            break
        looked = look_again(current_xy, wipe_z, table_z, f"after_{label}_{round_index}")
        if looked is None:
            break
        current_xy, cells = looked
    return current_xy, cells


def main() -> None:
    record("pipeline_start", mode="S3", llm_calls=0, privileged_state=False, strategy="dirt_guided_raster")
    table_z, cells = perceive_dirt("initial")
    wipe_z = table_z + WIPE_HOVER_HARD_M
    blind_swept: dict[float, int] = {-1.0: 0, 1.0: 0}
    # The arm starts at its home pose, roughly above here.
    current_xy = np.array([0.45, 0.0], dtype=np.float64)
    current_xy, cells = wipe_visible(cells, current_xy, wipe_z, table_z, blind_swept, "round", MAX_LOOK_ROUNDS)

    # Insurance pass over everything the camera cannot vouch for, then one more mop-up.
    if MOVES < MOVE_BUDGET - INSURANCE_RESERVE_MOVES:
        strips = [(y, MARKER_X_RANGE_M[0] - X_MARGIN_M, MARKER_X_RANGE_M[1] + X_MARGIN_M) for y in INSURANCE_STRIP_YS_M]
        if current_xy[1] > 0:
            strips = [strip for pair in zip(strips[1::2], strips[0::2]) for strip in pair]
        record("insurance_plan", strips=[[round(v, 3) for v in strip] for strip in strips], moves_so_far=MOVES)
        current_xy = wipe_strips(strips, wipe_z, current_xy, "insurance")
        looked = look_again(current_xy, wipe_z, table_z, "after_insurance")
        if looked is not None:
            current_xy, cells = looked
            if len(cells):
                wipe_visible(cells, current_xy, wipe_z, table_z, {-1.0: 2, 1.0: 2}, "mop_up", 3)
    record("raster_complete", total_moves=MOVES)


if __name__ == "__main__":
    main()
