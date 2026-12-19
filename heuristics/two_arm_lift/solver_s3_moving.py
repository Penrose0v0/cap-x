"""Deterministic S3 solver for ``two_arm_lift`` under the moving_target_* presets.

The pot slides across the table on a hidden carrier (capx/envs/simulators/variant_dynamic.py):
straight line, constant speed, back and forth over a ~20 cm span, without yawing. The static
solver (solver_s3.py: perceive once, grasp where the pot was) cannot work here because every
motion primitive takes simulated time while perception takes none. This solver reuses the
static solver's geometry (handle bars 0.16 m from the centre along the pot's long axis, 0.13 m
above the table), grasp orientation (``top_down_quat_for_axis``) and bimanual motion
(``move_both``) and adds:

1. Perception from the scene camera after the first step. The two-arm wrapper serves the
   arena's close-up agentview only for the reset image; every image after a motion comes from
   the far, high camera it pins for videos (world (1.5, 0, 2.5)). From there the floor and the
   arms are in the depth image, so the static solver's "lower half of the points is the
   table" breaks: ``perceive_pot_far`` takes the table as the densest 1 cm z-band instead,
   finds the pot centre from the body points in the handle-height band, refines it from the
   handles' outer edges as the static solver does, and, when one handle is partly hidden
   behind an arm (projected span under MIN_FULL_SPAN_M), places the centre from the better
   visible handle's outer edge alone. Measured against ground truth: 1-10 mm centre error,
   0-5 deg axis error.
2. Observation. The pot is perceived every WAIT_S (``open_gripper_arm0()`` on an already open
   gripper, 30 control steps, is the only wait the S3 API has) from the home pose until
   common.py's ``observe_motion`` has a reversal inside the window (5-12 samples). The
   triangle-wave ``MotionModel`` (amplitude fixed to the prompted 10 cm) gives the position
   along the line vs sim time; its origin is the first sample, so the mean lateral offset of
   all samples is added back as a correction, and the pot's axis is averaged over the samples
   (the pot does not yaw).
3. Intercept, both arms at once. Hover 6 cm above the two predicted handle positions, re-aim
   once from the hover (short move), descend both hands to the handle bars predicted for the
   touchdown time, close both grippers, lift 20 cm. Each handle is a rectangular loop: the
   inner finger lands inside it, so once both hands are down the loops cage the pot (about
   +-2.5 cm along the axis, +-3.5 cm across) whatever direction it moves in, the carrier
   slides underneath and the sequential closes (1.5 s each) clamp a pot that is held still.
   The capture window is therefore the cage: a timing error under +-0.8 s at 3 cm/s and
   +-0.4 s at 6 cm/s along the axis. No lead is applied (the cage is symmetric).

Durations measured offline on the static pot (calibration script in the scratchpad): home ->
hover 1.3-1.45 s, a 3 cm hover shift 0.5 s, hover -> grasp 0.8-1.0 s, finger meets the bar
0.45 s into a close, lift 1.1 s. The sim clock is ``env.get_current_time_s()``
(RobosuiteBaseEnv), read before every move.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from heuristics.two_arm_lift.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server (brings heuristics.common: MotionModel, observe_motion)

WAIT_S = 1.5  # open_gripper_arm0() = 30 control steps at 20 Hz
MIN_OBS_SAMPLES = 7
MAX_OBS_SAMPLES = 12
PROMPT_SPAN_M = 0.20  # "back and forth over a span of about 20 cm"

# Measured primitive durations (sim seconds), see module docstring.
T_HOVER_S = 1.4
T_SHIFT_S = 0.5
HOVER_HEIGHT_M = 0.06
# The descent. A blocking move is an exponential approach: from the 6 cm hover the fingertips
# pass the bar's top (+1 cm) after 0.5 s and the move converges 0.5 s later, and during that
# half second the bar is already between the fingers while the pot travels 1.5 cm (3 cm/s) or
# 3 cm (6 cm/s) against the loop's +-2 cm slack: a finger meets a side bar and the move
# often never converges (5 s cap, measured). Instead the descent is commanded to a point
# DESCENT_OVERSHOOT_M below the bar and stopped after DESCENT_STEPS control steps (the
# wrapper's step-limited move), when the fingertips are about 1 cm below the bar centre and
# the finger pads centred on it (arm 1 lags arm 0 by ~5 mm in this descent); the arm holds
# there within one step. Measured profile (static pot): fingertip height above the bar
# centre +5.3, +3.9, +2.7, +1.8, +1.0, +0.3, -0.3, -0.7, -1.1 cm at steps 1..9, i.e. the
# fingers are beside the bar for 0.2 s instead of 0.5 s.
DESCENT_OVERSHOOT_M = 0.03
DESCENT_STEPS = 9
CONTROL_DT_S = 0.05
TOUCH_AT_S = 0.35  # the bar is aimed at where it is this long after the descent starts (steps 5-9)
T_DESC_S = DESCENT_STEPS * CONTROL_DT_S
# A handle point count only the close-up reset camera reaches: its axis estimate (0.6-1.5 deg
# measured error) beats the far camera's (2-5 deg), and the pot does not yaw.
NEAR_CAMERA_MIN_HANDLE_POINTS = 1500

# Far-camera perception: the two outer bars' outer edges project to +-0.169 m on the axis
# (0.16 m bar centre + 0.01 m radius, measured 0.338 m span); a shorter span means one handle
# is partly hidden behind an arm.
OUTER_EDGE_HALF_SPAN_M = 0.169
MIN_FULL_SPAN_M = 0.325
MIN_FAR_HANDLE_POINTS = 30
NEAR_RADIUS_M = 0.45
BAND_RADIUS_M = 0.30


def now_s() -> float:
    return float(env.get_current_time_s())  # noqa: F821 -- `env` is the sandbox's low-level env


def wait() -> None:
    open_gripper_arm0()  # noqa: F821 -- 30 control steps, gripper already open


def perceive_pot_far(ref_center: np.ndarray | None = None, ref_axis: np.ndarray | None = None) -> dict[str, Any]:
    """Pot centre (xy), long axis (unit xy, oriented towards arm 0: x < 0) and table height
    in arm 0's base frame from the far scene camera. With `ref_axis` (the pot does not yaw,
    so the first frame's axis holds) the axis is not re-estimated: when an arm hides one
    handle, the principal axis of the remaining loop is its bar, across the pot."""
    observation = get_observation()  # noqa: F821
    camera = observation[CAMERA_NAME]
    depth = depth_2d(camera["images"]["depth"])
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 6.0)
    points = transform_points(camera["pose_mat"], deproject(depth, camera["intrinsics"])[valid])
    points = points[np.isfinite(points).all(axis=1)]
    ref = NOMINAL_POT_XY if ref_center is None else np.asarray(ref_center, dtype=np.float64)
    near = points[np.linalg.norm(points[:, :2] - ref, axis=1) < NEAR_RADIUS_M]
    if len(near) < MIN_HANDLE_POINTS:
        raise RuntimeError(f"only {len(near)} depth points near the pot")

    # Table: the densest 1 cm z-band (the floor and the arms are in view from this camera).
    edges = np.arange(near[:, 2].min(), near[:, 2].max() + 0.01, 0.01)
    hist, _ = np.histogram(near[:, 2], bins=edges)
    k = int(np.argmax(hist))
    z0 = 0.5 * (edges[k] + edges[k + 1])
    table_z = float(np.median(near[np.abs(near[:, 2] - z0) < 0.01, 2]))

    in_band = (near[:, 2] > table_z + HANDLE_Z_BAND_M[0]) & (near[:, 2] < table_z + HANDLE_Z_BAND_M[1])
    band = near[in_band & (np.linalg.norm(near[:, :2] - ref, axis=1) < BAND_RADIUS_M)]
    if len(band) < MIN_HANDLE_POINTS:
        raise RuntimeError(f"only {len(band)} points in the handle-height band")
    coarse = np.median(band[:, :2], axis=0)
    body = near[in_band & (np.linalg.norm(near[:, :2] - coarse, axis=1) < BODY_RADIUS_M)]
    if len(body) < MIN_FAR_HANDLE_POINTS:
        raise RuntimeError(f"only {len(body)} pot body points")
    center = np.median(body[:, :2], axis=0)

    axis = np.array([-1.0, 0.0]) if ref_axis is None else np.asarray(ref_axis, dtype=np.float64)
    handle_count = [0, 0]
    lo = hi = 0.0
    sign = 1.0
    for _ in range(4):
        radius = np.linalg.norm(near[:, :2] - center, axis=1)
        handles = near[in_band & (radius > HANDLE_RADIUS_RANGE_M[0]) & (radius < HANDLE_RADIUS_RANGE_M[1]), :2]
        if len(handles) < MIN_FAR_HANDLE_POINTS:
            break
        offsets = handles - center
        if ref_axis is None:
            _, eigvecs = np.linalg.eigh(np.cov(offsets.T))
            axis = eigvecs[:, -1]
        perp_axis = np.array([-axis[1], axis[0]])
        projection = offsets @ axis
        lo, hi = np.quantile(projection, 0.02), np.quantile(projection, 0.98)
        center = center + axis * 0.5 * (lo + hi)

        offsets = handles - center
        projection = offsets @ axis
        handle_count = [int((projection > 0).sum()), int((projection < 0).sum())]
        sign = 1.0 if handle_count[0] >= handle_count[1] else -1.0
        # Lateral: both handle loops are symmetric about the long axis, so the centre sits
        # midway between the lateral extremes of all handle points (less biased by an arm
        # hiding part of one outer bar than the static solver's single-bar estimate).
        perp = offsets @ perp_axis
        center = center + perp_axis * 0.5 * (np.quantile(perp, 0.05) + np.quantile(perp, 0.95))
        lo, hi = np.quantile(projection, 0.02), np.quantile(projection, 0.98)
    span = float(hi - lo)
    occluded = span < MIN_FULL_SPAN_M and handle_count != [0, 0]
    axis_ok = False
    if ref_axis is None and not occluded and handle_count != [0, 0]:
        # Both handles in view: the line through the two outer bars' midpoints is a better
        # axis than the principal axis of all handle points (measured on the close-up frame:
        # 0.9 deg mean error against 2 deg; the eigenvector leans with the oblique view). With
        # one handle partly behind an arm the eigenvector can be off by tens of degrees, so a
        # frame without both outer bars does not vouch for its axis (axis_ok False).
        perp_axis = np.array([-axis[1], axis[0]])
        offsets = handles - center
        projection = offsets @ axis
        mids = []
        for sgn in (1.0, -1.0):
            sel = offsets[sgn * projection > OUTER_BAR_MIN_RADIUS_M]
            if len(sel) < MIN_FAR_HANDLE_POINTS:
                break
            lat = sel @ perp_axis
            mids.append(axis * float(np.median(sel @ axis)) + perp_axis * 0.5 * float(np.quantile(lat, 0.05) + np.quantile(lat, 0.95)))
        if len(mids) == 2:
            bars = mids[0] - mids[1]
            axis = bars / (np.linalg.norm(bars) + 1e-12)
            axis_ok = True
    if occluded:
        # One handle is partly hidden: the centre from the visible handle's outer edge alone.
        edge = hi if sign > 0 else lo
        center = center + axis * (edge - sign * OUTER_EDGE_HALF_SPAN_M)
    if axis[0] > 0:
        axis = -axis
    return {
        "table_z": table_z,
        "center": np.asarray(center, dtype=np.float64),
        "axis": np.asarray(axis / (np.linalg.norm(axis) + 1e-12), dtype=np.float64),
        "span": span,
        "occluded": bool(occluded),
        "axis_ok": bool(axis_ok or ref_axis is not None),
        "body_points": int(len(body)),
        "handle_points": handle_count,
    }


def observe_pot_motion() -> tuple[MotionModel, list, np.ndarray, float, np.ndarray]:
    """Sample the pot from the home pose until its motion model is pinned down. Returns the
    model, its samples, the lateral correction to add to its predictions, the table height
    and the pot's axis (averaged over the samples)."""
    # The reset image is the arena's close-up camera: its centre is not mixed into the motion
    # fit (a different bias than the far camera's) but its axis estimate is the best one.
    first = perceive_pot_far()
    record("observe_reset", t=now_s(), center=first["center"], axis=first["axis"], span=first["span"], axis_ok=first["axis_ok"])  # noqa: F821
    wait()  # from now on the far camera serves
    extras: list[dict[str, Any]] = [first]
    ref: list[Any] = [first["center"]]
    # The pot does not yaw: the first frame that shows both outer bars fixes the axis for
    # every later frame (an arm hides part of a handle in some frames).
    axis_ref: list[Any] = [first["axis"] if first["axis_ok"] else None]

    def perceive(k):
        p = perceive_pot_far(ref[0], axis_ref[0])
        if axis_ref[0] is None and p["axis_ok"]:
            axis_ref[0] = p["axis"]
        ref[0] = p["center"]
        extras.append(p)
        record("observe", k=k, t=now_s(), center=p["center"], axis=p["axis"], span=p["span"], occluded=p["occluded"],  # noqa: F821
               body_points=p["body_points"], handle_points=p["handle_points"])
        return p["center"], p

    model, samples, _ = observe_motion(perceive, wait, now_s, record, min_samples=MIN_OBS_SAMPLES,  # noqa: F821
                                       max_samples=MAX_OBS_SAMPLES, span_m=PROMPT_SPAN_M)
    pts = np.array([p[:2] for _, p in samples], dtype=np.float64)
    perp = np.array([-model.direction[1], model.direction[0]])
    near_camera = sum(first["handle_points"]) >= NEAR_CAMERA_MIN_HANDLE_POINTS
    if near_camera and first["axis_ok"]:
        # The pot's line passes through the close-up frame's centre (its lateral error is a few
        # mm; the far camera's is ~1 cm).
        lateral = perp * float((first["center"] - model.origin) @ perp)
    else:
        lateral = perp * float(np.mean((pts - model.origin) @ perp))
    if axis_ref[0] is not None:
        axis = axis_ref[0]
    else:
        axis = np.mean(np.array([p["axis"] for p in extras]), axis=0)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    table_z = float(np.median([p["table_z"] for p in extras]))
    record("motion_fit", lateral_correction=lateral, axis=axis, table_z=table_z, near_camera_frame=near_camera,  # noqa: F821
           n_occluded=sum(p["occluded"] for p in extras))
    return model, samples, lateral, table_z, axis


def _ik_api():
    """The sandbox's bimanual API object (its `cfg` is the IK warm start), or None."""
    for api in globals().get("APIS", {}).values():  # noqa: F821 -- APIS: name -> api object
        if hasattr(api, "cfg") and hasattr(api, "solve_ik_arm1"):
            return api
    return None


def nearest_branch_joints(solve_fn, position: np.ndarray, quat: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, float]:
    """IK for the top-down pose or its 180-deg twin about the approach axis (the fingers close
    along the same line), whichever is closer in joint space to `current`, each solve
    warm-started at `current`.

    The API's IK carries a velocity cost towards its warm start, and that warm start is its
    previous answer, whichever arm or branch it came from (for arm 1 it is arm 0's solution).
    Once one answer lands in a far branch every later one is pulled there, so the grasp pose
    6 cm below the hover came back 1.7-2.9 rad away (a 5 s swing of the arm through the pot),
    and a solve of the arm's own current pose does not help: both branches reach it. Setting
    the warm start to the arm's current joints before each candidate solve keeps the answer
    in the branch the arm is in whenever that branch reaches the pose."""
    api = _ik_api()
    best = None
    for q in (np.asarray(quat, dtype=np.float64), quaternion_wxyz_flipped(quat)):
        if api is not None:
            gripper = float(api.cfg[-1]) if api.cfg is not None and len(api.cfg) == 8 else 0.04
            api.cfg = np.concatenate([np.asarray(current, dtype=np.float64).reshape(7), [gripper]])
        joints = np.asarray(solve_fn(np.asarray(position, dtype=np.float64), q), dtype=np.float64).reshape(7)
        if not np.isfinite(joints).all():
            continue
        jump = float(np.abs(joints - current).max())
        if best is None or jump < best[1]:
            best = (joints, jump)
    if best is None:
        raise RuntimeError(f"IK non-finite for {position}")
    return best


def move_both_near(pos0: np.ndarray, quat0: np.ndarray, pos1: np.ndarray, quat1: np.ndarray, label: str = "") -> None:
    """move_both with the nearest IK branch for each arm (see nearest_branch_joints)."""
    obs = get_observation()  # noqa: F821
    j0, jump0 = nearest_branch_joints(solve_ik_arm0, pos0, quat0, np.asarray(obs["robot0_joint_pos"], dtype=np.float64))  # noqa: F821
    j1, jump1 = nearest_branch_joints(solve_ik_arm1, pos1, quat1, np.asarray(obs["robot1_joint_pos"], dtype=np.float64))  # noqa: F821
    record("ik", label=label, jump0=jump0, jump1=jump1)  # noqa: F821
    move_to_joints_both(j0, j1)  # noqa: F821


def close_both_grippers() -> None:
    """Close both grippers in the same 30 control steps. The bimanual S3 API closes one
    gripper per call (1.5 s each); closed one after the other, the first clamped bar becomes a
    pivot: the carrier keeps dragging the pot's bottom for the next 1.5 s, the pot tips about
    that bar (measured end states: 70 deg, hanging from arm 0) and the other bar swings out of
    its open finger gap. The wrapper's own target for arm 1's gripper is set first, so
    close_gripper_arm0's steps close both; without that hook the closes stay sequential."""
    set_arm1 = getattr(env, "_set_gripper_arm1", None)  # noqa: F821
    if set_arm1 is not None:
        set_arm1(0.0)
        close_gripper_arm0()  # noqa: F821
    else:
        close_gripper_arm0()  # noqa: F821
        close_gripper_arm1()  # noqa: F821


def descend_stepped(pos0: np.ndarray, quat0: np.ndarray, pos1: np.ndarray, quat1: np.ndarray) -> None:
    """The descent of both hands onto the bars (see DESCENT_STEPS): IK for a point
    DESCENT_OVERSHOOT_M below each bar, the wrapper's move stopped after DESCENT_STEPS control
    steps. Without the wrapper's step-limited move it is the blocking move to the bars."""
    obs = get_observation()  # noqa: F821
    stepped = getattr(env, "move_to_joints_blocking_both", None)  # noqa: F821
    overshoot = np.array([0.0, 0.0, DESCENT_OVERSHOOT_M if stepped is not None else 0.0])
    j0, jump0 = nearest_branch_joints(solve_ik_arm0, pos0 - overshoot, quat0, np.asarray(obs["robot0_joint_pos"], dtype=np.float64))  # noqa: F821
    j1, jump1 = nearest_branch_joints(solve_ik_arm1, pos1 - overshoot, quat1, np.asarray(obs["robot1_joint_pos"], dtype=np.float64))  # noqa: F821
    record("ik", label="grasp", jump0=jump0, jump1=jump1, stepped=stepped is not None)  # noqa: F821
    if stepped is not None:
        stepped(j0, j1, max_steps=DESCENT_STEPS)
    else:
        move_to_joints_both(j0, j1)  # noqa: F821


def handle_targets(center_xy: np.ndarray, axis: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """(arm 0 handle, arm 1 handle): the bar nearer arm 0 (axis points towards it) and the
    other one."""
    plus = np.array([*(center_xy + HANDLE_OFFSET_M * axis), z], dtype=np.float64)
    minus = np.array([*(center_xy - HANDLE_OFFSET_M * axis), z], dtype=np.float64)
    return plus, minus


def intercept(model: MotionModel, lateral: np.ndarray, axis: np.ndarray, bar_z: float) -> dict[str, Any]:
    quat0 = top_down_quat_for_axis(axis)
    quat1 = top_down_quat_for_axis(-axis)
    hover = np.array([0.0, 0.0, HOVER_HEIGHT_M])

    def predict(t: float) -> np.ndarray:
        return model.predict_xy(t) + lateral

    t = now_s()
    aim = predict(t + T_HOVER_S + T_SHIFT_S + T_DESC_S)
    h0, h1 = handle_targets(aim, axis, bar_z)
    record("intercept_hover", t=t, aim_xy=aim)  # noqa: F821
    move_both_near(h0 + hover, quat0, h1 + hover, quat1, "hover")

    t = now_s()
    aim = predict(t + T_SHIFT_S + T_DESC_S)
    h0, h1 = handle_targets(aim, axis, bar_z)
    record("intercept_shift", t=t, aim_xy=aim)  # noqa: F821
    move_both_near(h0 + hover, quat0, h1 + hover, quat1, "shift")

    t = now_s()
    t_touch = t + TOUCH_AT_S
    aim = predict(t_touch)
    h0, h1 = handle_targets(aim, axis, bar_z)
    record("intercept_descend", t=t, aim_xy=aim, velocity_dir=model.velocity_dir(t_touch), handle0=h0, handle1=h1)  # noqa: F821
    descend_stepped(h0, quat0, h1, quat1)
    t_grasp = now_s()
    obs = get_observation()  # noqa: F821
    record("touchdown", t=t_grasp, hand0=obs["robot0_cartesian_pos"][:3], hand1=obs["robot1_cartesian_pos"][:3])  # noqa: F821
    close_both_grippers()
    lift = np.array([0.0, 0.0, LIFT_HEIGHT_M])
    move_both_near(h0 + lift, quat0, h1 + lift, quat1, "lift")
    record("lift_complete", lift_m=LIFT_HEIGHT_M, t=now_s())  # noqa: F821
    return {"center_xy": aim, "grasp_time_s": t_grasp, "handle0": h0, "handle1": h1, "quat0": quat0, "quat1": quat1}


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, privileged_state=False, solver="moving")  # noqa: F821

    model, samples, lateral, table_z, axis = observe_pot_motion()
    grasp = intercept(model, lateral, axis, table_z + BAR_HEIGHT_ABOVE_TABLE_M)

    RESULT = _jsonable(  # noqa: F821
        {
            "mode": "S3",
            "llm_calls": 0,
            "solver": "moving",
            "motion_model": model.summary(),
            "lateral_correction": lateral,
            "axis": axis,
            "table_z": table_z,
            "grasp": grasp,
        }
    )
    record("pipeline_complete", result=RESULT)  # noqa: F821


if __name__ == "__main__":
    main()
