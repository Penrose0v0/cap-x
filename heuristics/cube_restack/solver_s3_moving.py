"""Deterministic S3 solver for ``cube_restack`` under the moving_target_* presets.

The red cube at the bottom of the start stack rides a hidden carrier
(capx/envs/simulators/variant_dynamic.py): straight line, constant speed, back and forth over
a ~20 cm span; the green cube on top of it rides along. Both grasps of the task are therefore
grasps of a moving cube, and both put-downs are static (whatever is set down on the table
stays where it is put). The perception (``perceive_cube``, colour mask -> RGB-D points) and
the motion helpers (``move_pose`` with the joint-limit twin, ``place_cube``, ``look_away``)
are the static cube_restack solvers'; what is new:

1. Observation. From a pose where the arm does not block the camera (the start pose, later
   the look pose) the cube to grasp is perceived every WAIT_S (``open_gripper()`` on an open
   gripper is the only wait the S3 API has: 30 control steps) until a reversal has been seen
   with one sample after it (heuristics/common.py: ``observe_motion`` + ``MotionModel``, a
   triangle wave with the amplitude fixed to the prompted 20 cm span). Detections that are
   not a cube on the table are skipped: the red cube's path can leave the camera's view near
   the far table edge, and the colour picker then returns a few stray red pixels.
2. Intercept. Hover HOVER_HEIGHT_M above the predicted grasp point with the hand yawed so the
   fingers close ALONG the motion, align from the hover, descend vertically, close, lift. The
   cube has to be inside the 8 cm finger gap when the pads reach its height; it then slides
   against the leading pad and waits there for the squeeze, so the timing tolerance is the
   gap margin (+-2 cm) rather than the closing time. Grasp heights come from the known tower
   geometry (table height from depth, 4 cm cubes, 2 mm carrier) rather than the depth
   estimate of a cube's top, which reads high on the stack.
3. Timing. With a yawed hand a joint-space move converges in 0.6-1.1 s whatever its length
   (0.15-0.6 s at zero yaw), so the END of a move is +-0.3 s uncertain: 1.8 cm at 0.06 m/s,
   the whole gap margin. The pads however reach the cube's top T_PADS_S after the descent is
   COMMANDED, independent of how long the descent then takes to converge. The alignment shift
   at the hover is therefore followed by a wait of exactly WAIT_S, so the descent start is
   known in advance; the only error left is the shift's own duration jitter times the speed,
   and when the model says it is more than MAX_PAD_LEVEL_ERROR_M the shift + wait is repeated.
4. Put-down spots clear of the path. The green cube is parked where the sliding red cube
   cannot reach it: at least PATH_CLEARANCE_M from the whole swept segment of the red cube's
   centre (known from the fitted model), inside the reachable workspace, on free table. The
   red cube is then observed afresh (the first pick has anchored it a few cm along the path:
   a held cube stops the cube under it while the carrier slides on), taken off the carrier the
   same way and stacked on the parked green.

The sim clock (``env.get_current_time_s()``) is read before every move. The whole episode
takes 40-60 s of the 75 s horizon. Offline 2026-12-07: 28/30 at 0.03 m/s, 27/30 at 0.06 m/s.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server (MotionModel, observe_motion)
from heuristics.cube_restack.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.cube_restack.solver_s3_hard import *  # noqa: F401,F403 -- inlined by static_solver_server

record = make_recorder("cube_restack_moving", TRACE, ARTIFACT_DIR)  # noqa: F405

WAIT_S = 1.5  # open_gripper() = 30 control steps at 20 Hz
MIN_OBS_SAMPLES = 5
MAX_OBS_SAMPLES = 12
MIN_CUBE_MASK_PIXELS = 400  # a visible 4 cm cube is 1800-3500 pixels in robot0_robotview
MAX_PERCEIVE_RETRIES = 3
PROMPT_SPAN_M = 0.20  # "back and forth over a span of about 20 cm"

# Measured primitive durations (sim seconds), see module docstring.
T_HOVER_FROM_START_S = 1.2
T_HOVER_FROM_LOOK_S = 1.5
T_SHIFT_S = 1.05  # a hover shift with a yawed hand converges in 0.6-1.1 s whatever its length
T_DESC_S = 0.85  # 6 cm vertical descent, 0.65-1.15 s to converge ...
T_PADS_S = 0.25  # ... but the pads reach the cube's top this long after the descent command
MIN_SHIFT_M = 0.005
# The cube has to be inside the 8 cm finger gap (4 cm cube: +-2 cm) when the pads reach its
# height; it then slides against the leading pad and waits there for the squeeze. Aim it a
# little behind the gap centre and allow this much predicted error before re-aligning.
PAD_LEVEL_OFFSET_M = -0.003
MAX_PAD_LEVEL_ERROR_M = 0.012
MAX_ALIGN_ATTEMPTS = 3
HOVER_HEIGHT_M = 0.06
# Grasp (TCP) height relative to the cube's centre. The finger pads sit 1 cm above the TCP
# target (measured), so a TCP 1 cm below the centre puts the pads on the cube's middle:
# pinching a cube by its top while friction drags its bottom tilts it and the tilted cube
# digs into the cube below, which then slips on the carrier (cube_restack hard's
# GRASP_BELOW_CENTER_M is the same 1 cm).
GRASP_ABOVE_CENTER_M = -0.010
CARRIER_CLEARANCE_M = 0.002  # the carried cube rests 2 mm above the table
MAX_HAND_YAW_RAD = np.pi / 2

# A cube put down on the table must be out of the moving cube's way: its centre at least this
# far from the swept segment of the moving cube's centre (two half-diagonals 5.7 cm, plus the
# fingers of the hand that puts it down, 4 cm from the TCP along the closing axis).
PATH_CLEARANCE_M = 0.10
PATH_CLEARANCE_FALLBACK_M = 0.08
PARK_X_RANGE_M = (0.32, 0.70)
PARK_Y_LIMIT_M = 0.22
PARK_MIN_FROM_CUBE_M = 0.10
PARK_FREE_RADIUS_M = 0.05
OCCUPIED_ABOVE_TABLE_M = 0.012
OCCUPIED_MIN_POINTS = 25


def now_s() -> float:
    return float(env.get_current_time_s())  # noqa: F821 -- `env` is the sandbox's low-level env


def wait() -> None:
    open_gripper()  # noqa: F821 -- 30 control steps, gripper already open


# ----------------------- observation -----------------------


def plausible_cube(perception: dict[str, Any]) -> bool:
    """A colour component that is a cube on the table, not a stray blob: enough pixels, centre
    at a cube height on the table, inside the workspace. The red cube's path can leave the
    camera's view near the far table edge; the colour picker then returns a few spurious red
    pixels far away, which would wreck the motion fit."""
    center = np.asarray(perception["center"], dtype=np.float64)
    pixels = float(perception["metrics"]["mask_pixels"])
    table = TABLE_HEIGHT_M if TABLE_HEIGHT_M > -1.0 else float(center[2] - 0.5 * CUBE_SIDE_M)  # noqa: F405
    return (
        pixels >= MIN_CUBE_MASK_PIXELS
        and 0.2 < center[0] < 0.95
        and abs(center[1]) < 0.45
        and -0.01 < center[2] - table - 0.5 * CUBE_SIDE_M < 2.5 * CUBE_SIDE_M  # noqa: F405
    )


def observe_cube_motion(colour: str, phase: str) -> tuple[MotionModel, dict[str, Any]]:  # noqa: F405
    """Sample ``colour`` from a pose that does not block the camera until its motion model is
    pinned down. Returns (model, last perception). An implausible detection (cube out of
    view) is skipped: wait and look again, up to MAX_PERCEIVE_RETRIES times."""

    def perceive(k: int):
        for attempt in range(MAX_PERCEIVE_RETRIES + 1):
            try:
                p = perceive_cube(colour, f"{phase}_{k}" + (f"_retry{attempt}" if attempt else ""))  # noqa: F405
            except RuntimeError as exc:  # no mask at all: the cube is out of the camera's view right now
                if attempt == MAX_PERCEIVE_RETRIES:
                    raise
                record("no_detection", cube=colour, phase=phase, k=k, attempt=attempt, error=repr(exc))
                wait()
                continue
            if plausible_cube(p):
                break
            record("implausible_detection", cube=colour, phase=phase, k=k, attempt=attempt, center=p["center"],
                   mask_pixels=p["metrics"]["mask_pixels"])
            wait()
        return p["center"], p

    model, _, last = observe_motion(  # noqa: F405
        perceive, wait, now_s, record, min_samples=MIN_OBS_SAMPLES, max_samples=MAX_OBS_SAMPLES, span_m=PROMPT_SPAN_M
    )
    return model, last


def swept_path(model: MotionModel) -> tuple[np.ndarray, np.ndarray]:  # noqa: F405
    """Base-frame xy end points of the segment the observed cube's centre sweeps. Without a
    fitted reversal the prompted span is assumed on both sides of the last sample."""
    if model.static or not hasattr(model, "s"):
        p = model.predict_xy(0.0)
        return p.copy(), p.copy()
    if model.fitted:
        lo, hi = model.extreme - 2.0 * model.amplitude, model.extreme
    else:
        lo, hi = float(model.s[-1]) - PROMPT_SPAN_M, float(model.s[-1]) + PROMPT_SPAN_M
    return model.origin + lo * model.direction, model.origin + hi * model.direction


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom == 0.0 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def path_obstacle_points(observation: dict[str, Any], table_height: float) -> np.ndarray:
    """Base-frame XY of every depth point standing clearly above the table (cubes,
    distractors): nothing may be put down on them."""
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


def choose_park_clear_of_path(
    path: tuple[np.ndarray, np.ndarray],
    obstacle_xy: np.ndarray,
    cubes_xy: list[np.ndarray],
    table_height: float,
) -> np.ndarray:
    """Cube-centre target on the table: at least PATH_CLEARANCE_M from the moving cube's
    swept segment, PARK_MIN_FROM_CUBE_M from every cube already on the table, on free table
    (depth points), inside the reachable workspace; prefer the middle of the workspace and a
    short carry from the path."""
    a, b = (np.asarray(path[0], dtype=np.float64), np.asarray(path[1], dtype=np.float64))
    mid = 0.5 * (a + b)
    d = b - a
    length = float(np.linalg.norm(d))
    d = d / length if length > 1e-6 else np.array([1.0, 0.0])
    n = np.array([-d[1], d[0]])
    for clearance in (PATH_CLEARANCE_M, PATH_CLEARANCE_FALLBACK_M):
        best: tuple[float, np.ndarray] | None = None
        for side in (1.0, -1.0):
            for dist in (clearance + 0.01, clearance + 0.04, clearance + 0.07, clearance + 0.10):
                for along in np.linspace(-0.6, 0.6, 7) * max(length, 0.10):
                    xy = mid + along * d + side * dist * n
                    if not (PARK_X_RANGE_M[0] < xy[0] < PARK_X_RANGE_M[1] and abs(xy[1]) < PARK_Y_LIMIT_M):
                        continue
                    if point_segment_distance(xy, a, b) < clearance:
                        continue
                    if any(np.linalg.norm(xy - np.asarray(c)[:2]) < PARK_MIN_FROM_CUBE_M for c in cubes_xy):
                        continue
                    near = int(np.sum(np.linalg.norm(obstacle_xy - xy, axis=1) < PARK_FREE_RADIUS_M)) if len(obstacle_xy) else 0
                    if near >= OCCUPIED_MIN_POINTS:
                        continue
                    cost = abs(xy[0] - 0.50) + 0.35 * abs(xy[1]) + 0.5 * (dist - clearance) + 0.3 * abs(along)
                    if best is None or cost < best[0]:
                        best = (cost, xy)
        if best is not None:
            xy = best[1]
            record("park_target", center_xy=xy, path_clearance_m=point_segment_distance(xy, a, b), path=[a, b])
            return np.array([xy[0], xy[1], table_height + 0.5 * CUBE_SIDE_M + RELEASE_CLEARANCE_M])  # noqa: F405
    raise RuntimeError(f"No table spot clear of the moving cube's path {a} -> {b}")


# ----------------------- intercept -----------------------


def hand_quaternion_for_direction(direction: np.ndarray) -> np.ndarray:
    """Top-down hand with the finger closing axis along `direction` (xy, either sign). For
    yaw theta the closing axis is (sin theta, -cos theta), so theta = phi + 90 deg."""
    phi = float(np.arctan2(direction[1], direction[0]))
    theta = phi + np.pi / 2
    theta = (theta + np.pi / 2) % np.pi - np.pi / 2  # closing axis is symmetric: fold into [-90, 90)
    theta = float(np.clip(theta, -MAX_HAND_YAW_RAD, MAX_HAND_YAW_RAD))
    base = Rotation.from_quat(
        [TOP_DOWN_QUATERNION_WXYZ[1], TOP_DOWN_QUATERNION_WXYZ[2], TOP_DOWN_QUATERNION_WXYZ[3], TOP_DOWN_QUATERNION_WXYZ[0]]  # noqa: F405
    )
    q = (Rotation.from_euler("z", theta) * base).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def intercept_cube(model: MotionModel, colour: str, grasp_z: float, t_travel_s: float) -> dict[str, Any]:  # noqa: F405
    """Hover above the predicted grasp point, align from the hover, descend vertically so that
    the pads reach the cube's height with the cube just behind the gap centre, close, lift
    LIFT_DISTANCE_M. Returns the grasp used (xy, time, quaternion) and the measured durations.

    Timing: the moment the pads reach the cube's top is T_PADS_S after the descent command,
    nearly independent of how long the descent takes to converge (0.65-1.15 s with a yawed
    hand). What has to be known is therefore when the descent STARTS: the alignment shift is
    followed by a wait of exactly WAIT_S, so the start is known 1.5 s in advance and the only
    error left is the shift's own duration jitter (times the cube's speed); if that error is
    too large for the finger gap, the shift + wait is repeated."""
    quat = hand_quaternion_for_direction(model.direction)
    open_gripper()  # noqa: F821
    hover_z = grasp_z + HOVER_HEIGHT_M
    durations: dict[str, float] = {}
    lead = PAD_LEVEL_OFFSET_M

    t = now_s()
    aim = model.predict_xy(t + t_travel_s + T_SHIFT_S + WAIT_S + T_PADS_S)
    record("intercept_hover", cube=colour, t=t, aim_xy=aim)
    move_pose(f"hover_{colour}", np.array([aim[0], aim[1], hover_z]), quat)  # noqa: F405
    durations["hover"] = now_s() - t
    hand_xy = aim

    expected_offset = np.zeros(2)
    for attempt in range(MAX_ALIGN_ATTEMPTS):
        t = now_s()
        t_pads = t + T_SHIFT_S + WAIT_S + T_PADS_S
        aim = model.predict_xy(t_pads) + lead * model.velocity_dir(t_pads)
        shift = float(np.linalg.norm(aim - hand_xy))
        if shift > MIN_SHIFT_M:
            record("intercept_shift", cube=colour, attempt=attempt, t=t, aim_xy=aim, shift_m=shift)
            move_pose(f"shift_{colour}", np.array([aim[0], aim[1], hover_z]), quat)  # noqa: F405
            durations[f"shift_{attempt}"] = now_s() - t
            hand_xy = aim
        wait()  # exactly WAIT_S: the arm settles and the descent start time is now known
        t = now_s()
        t_pads = t + T_PADS_S
        expected_offset = model.predict_xy(t_pads) + lead * model.velocity_dir(t_pads) - hand_xy
        record("intercept_check", cube=colour, attempt=attempt, t=t, expected_offset_m=expected_offset)
        if float(np.linalg.norm(expected_offset)) <= MAX_PAD_LEVEL_ERROR_M or model.static:
            break

    # Vertical descent: a lateral component at the moment the pads reach the cube's height
    # sweeps the leading pad into the cube.
    t = now_s()
    record("intercept_descend", cube=colour, t=t, hand_xy=hand_xy, expected_offset_m=expected_offset,
           velocity_dir=model.velocity_dir(t + T_PADS_S))
    move_pose(f"grasp_{colour}", np.array([hand_xy[0], hand_xy[1], grasp_z]), quat)  # noqa: F405
    t_grasp = now_s()
    durations["descend"] = t_grasp - t
    close_gripper()  # noqa: F821
    move_pose(f"lift_{colour}", np.array([hand_xy[0], hand_xy[1], grasp_z + LIFT_DISTANCE_M]), quat)  # noqa: F405
    record("intercept_done", cube=colour, grasp_xy=hand_xy, grasp_time_s=t_grasp, durations=durations)
    return {
        "grasp_xy": hand_xy,
        "grasp_z": grasp_z,
        "grasp_time_s": t_grasp,
        "descent_start_s": t,
        "quaternion": quat,
        "durations": durations,
        "align_attempts": attempt + 1,
        "residual_mm": 1000.0 * float(model.residual_m),
        "est_direction": model.direction,
        "speed_mps": model.speed,
        "origin": model.origin,
        "turn_time_s": model.turn_time,
        "extreme_m": model.extreme,
        "amplitude_m": model.amplitude,
        "t_touch_planned_s": t + T_DESC_S,
        "samples": [(t, p[:2]) for t, p in model.samples],
    }


def stack_cube_center_z(table_height: float, level: int) -> float:
    """Centre height of the cube at tower level `level` (0 = on the carrier)."""
    return table_height + CARRIER_CLEARANCE_M + (level + 0.5) * CUBE_SIDE_M  # noqa: F405


def grasp_offset() -> np.ndarray:
    """Cube centre relative to the TCP for an intercept grasp (place_cube's center_minus_grasp)."""
    return np.array([0.0, 0.0, -GRASP_ABOVE_CENTER_M])


# ----------------------- task -----------------------


def main() -> None:
    global RESULT, TABLE_HEIGHT_M

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, solver="moving", cube_side_m=CUBE_SIDE_M)  # noqa: F405

    # Stage 1: observe the stack (through its green top cube), park green clear of the path.
    TABLE_HEIGHT_M = -9.0  # unknown until the first observation (plausible_cube then uses the cube's own height)
    model_g, green_last = observe_cube_motion("green", "observe_green")
    table_height = estimate_table_height(  # noqa: F405
        green_last["observation"], fallback=float(green_last["center"][2] - 1.5 * CUBE_SIDE_M)  # noqa: F405
    )
    TABLE_HEIGHT_M = table_height
    path = swept_path(model_g)
    obstacles = path_obstacle_points(green_last["observation"], table_height)
    park = choose_park_clear_of_path(path, obstacles, [], table_height)
    green_grasp = intercept_cube(model_g, "green", stack_cube_center_z(table_height, 1) + GRASP_ABOVE_CENTER_M, T_HOVER_FROM_START_S)
    quat_g = np.asarray(green_grasp["quaternion"])
    choose_twin(park - grasp_offset(), quat_g, "place_plan_green")  # noqa: F405
    place_cube("green", park, grasp_offset(), quat_g)  # noqa: F405
    look_away(table_height)  # noqa: F405

    # Stage 2: the red cube alone on the carrier; observe it afresh (same carrier, but its own
    # samples pin down its line), take it off, stack it on the parked green.
    green_parked = perceive_cube("green", "green_parked")  # noqa: F405
    model_r, red_last = observe_cube_motion("red", "observe_red")
    red_grasp = intercept_cube(model_r, "red", stack_cube_center_z(table_height, 0) + GRASP_ABOVE_CENTER_M, T_HOVER_FROM_LOOK_S)
    quat_r = np.asarray(red_grasp["quaternion"])
    target = center_on_top_of(green_parked)  # noqa: F405
    record("stack_target", red_center=target)
    choose_twin(target - grasp_offset(), quat_r, "place_plan_red")  # noqa: F405
    place_cube("red", target, grasp_offset(), quat_r)  # noqa: F405
    look_away(table_height)  # noqa: F405

    diagnostics: dict[str, Any] = {"commanded_red_center": target}
    try:
        final_red = perceive_cube("red", "final_stack")  # noqa: F405
        final_green = perceive_cube("green", "final_stack")  # noqa: F405
        diagnostics.update(
            {
                "final_red_center": final_red["center"],
                "final_green_center": final_green["center"],
                "xy_error_m": float(np.linalg.norm(final_red["center"][:2] - final_green["center"][:2])),
                "height_delta_m": float(final_red["center"][2] - final_green["center"][2]),
                "expected_height_delta_m": CUBE_SIDE_M,  # noqa: F405
            }
        )
        record("final_diagnostics", xy_error_m=diagnostics["xy_error_m"], height_delta_m=diagnostics["height_delta_m"])
    except Exception as exc:
        diagnostics["verification_error"] = repr(exc)
        record("verification_warning", error=repr(exc))

    RESULT = _jsonable(  # noqa: F405
        {
            "mode": "S3",
            "llm_calls": 0,
            "solver": "moving",
            "table_height_m": table_height,
            "park_center": park,
            "motion_models": {"green": model_g.summary(), "red": model_r.summary()},
            "intercepts": {"green": green_grasp, "red": red_grasp},
            "sim_time_s": now_s(),
            **diagnostics,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
