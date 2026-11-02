"""Deterministic S3 solver for ``spill_wipe`` under the ``harder_spill`` level-up preset.

harder_spill scatters 260 markers in two clusters over 92% of the table (marker centres
x 0.25..0.67 m, |y| <= 0.35 m in the base frame, against 0.33..0.59 / 0.22 for the base
task) with the same 4000-step budget. Every commanded move costs 10 sim steps, so about
400 moves are available; the base solver's blind two-pass raster of the whole region
(solver_s3.py, inlined by the stub server) would need ~550 here, so this solver looks
before it wipes:

1. Dirt = dark pixels on the table plane in the robot0_robotview RGB-D frame (the dirt
   texture is ~4x darker than the table; depth puts a pixel on the table plane).
2. Raster only the strips (along x, 0.05 m apart; the pad sweeps a 0.12 m swath) that
   contain dirt, each over its own x-extent.
3. The camera only sees |y| < ~0.27 m of the table. Where dirt reaches the visible edge,
   the cluster probably continues off-screen, so that side's two outer strips are swept
   over the full marker x-range, blind.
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
VISIBLE_EDGE_Y_M = 0.23
BLIND_STRIP_YS_M = (0.295, 0.345)
PAD_HALF_SWATH_M = 0.06  # the pad's 0.12 m side lies along base y
STRIP_SPACING_M = 0.05
X_MARGIN_M = 0.03
DARK_FRACTION = 0.5  # dirt pixel: luminance below this fraction of the table's median
CELL_M = 0.01
# A move gets 10 control steps, enough for a 0.03 m waypoint but not for a jump between
# strips, so transits are broken into short steps too (slightly longer: they are not wiping).
TRANSIT_STEP_M = 0.04
MOVE_BUDGET = 392  # 4000 sim steps / 10 per move, minus slack
MAX_LOOK_ROUNDS = 8  # the budget, not this, is the usual stop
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


def counted_move(position: np.ndarray) -> bool:
    """move() against the budget: False (and no motion) once the budget is spent."""
    global MOVES
    if MOVES >= MOVE_BUDGET:
        return False
    move(np.asarray(position, dtype=np.float64))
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
        xs = inclusive_axis(x_low, x_high, WAYPOINT_STEP_M)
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


def main() -> None:
    record("pipeline_start", mode="S3", llm_calls=0, privileged_state=False, strategy="dirt_guided_raster")
    table_z, cells = perceive_dirt("initial")
    wipe_z = table_z + WIPE_HOVER_M
    blind_swept: dict[float, int] = {-1.0: 0, 1.0: 0}
    # The arm starts at its home pose, roughly above here.
    current_xy = np.array([0.45, 0.0], dtype=np.float64)
    previous_cells: np.ndarray | None = None
    stuck_rounds = 0
    for round_index in range(MAX_LOOK_ROUNDS):
        if previous_cells is not None and len(cells) == len(previous_cells) and np.allclose(cells, previous_cells):
            stuck_rounds += 1
            if stuck_rounds > MAX_STUCK_RETRIES:
                record("stuck", round=round_index, cells=int(len(cells)), total_moves=MOVES)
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
        current_xy = wipe_strips(strips, wipe_z, current_xy, f"round_{round_index}")
        if MOVES >= MOVE_BUDGET or round_index == MAX_LOOK_ROUNDS - 1:
            break
        # Look again from a pose that keeps the arm out of the camera's view of the table.
        if not (
            counted_move([current_xy[0], current_xy[1], wipe_z + APPROACH_HEIGHT_M])
            and transit(current_xy, LOOK_POSE_XY, table_z + LOOK_HEIGHT_M)
        ):
            break
        current_xy = LOOK_POSE_XY.copy()
        _, cells = perceive_dirt(f"after_round_{round_index}")
    record("raster_complete", total_moves=MOVES)


if __name__ == "__main__":
    main()
