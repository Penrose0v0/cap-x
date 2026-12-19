"""Deterministic S3 solver for ``nut_assembly`` under the moving_all_* presets.

Under moving_all_* (capx/envs/simulators/variant_dynamic.py) the square nut slides on its
hidden carrier as under moving_target_*, and both pegs move too: each is driven along its own
straight line (own direction and phase, the same speed, back and forth over ~20 cm), the
paths kept apart and within the robot's reach. This solver is the moving_target tracking
solver (solver_s3_moving.py: observation, intercept, in-hand estimate, retry) with the square
peg tracked as well and the insertion turned into a drop onto the moving peg:

1. Peg perception. The two pegs are the only tall things on the table; the square peg is the
   brass one (mean R - B of its top ~100, the steel round peg's ~0), which also tells the two
   apart when their paths come close. Centre and top height from the top face, like the
   static ``detect_square_peg``. Every scene perceived for the nut also samples the peg; the
   static peg ROI of perceive_initial_scene is not used (the peg leaves it).
2. Peg model. ``MotionModel`` (amplitude fixed to the prompted span) on all peg samples. After
   the nut is lifted the peg is sampled again (closing the closed gripper is the wait) until
   the model is pinned down (a reversal inside the sampled window, as ``observe_motion``) and
   at least one fresh sample exists; by then the samples span 15-25 s, so the speed and phase
   are known to a few mm over the next seconds.
3. Drop. The nut cannot be lowered onto a peg that moves under it with blocking joint moves
   (the arm would have to track at 3-6 cm/s while descending). Instead it is held with its
   lowest point DROP_CLEARANCE_M above the peg top, so the peg can pass underneath, and let
   go when the peg is under the hole: transfer to a hover over the predicted peg position,
   re-aim from the hover, then descend to the drop height over the position the peg will
   have DROP_LEAD_S after the descent returns (the descent's duration is predicted from its
   joint distance, as in the grasp), and open. The ring falls ~2 cm onto the peg top
   (6.7 mm of clearance per side) and slides down it. A drop is never planned within
   REVERSAL_GUARD_S of a predicted reversal; the solver waits at the hover instead.
4. In-hand estimate: solver_s3_moving.py's, with the points near the predicted peg top
   masked out (the peg top is in the height band of the lifted nut).

There is no retry after a missed drop (the nut lands next to the peg on its moving carrier).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage
from heuristics.nut_assembly.solver_s3_moving import *  # noqa: F401,F403 -- inlined by static_solver_server

record = make_recorder("nut_assembly_movingall", TRACE, ARTIFACT_DIR)

# Peg perception (base frame).
PEG_BAND_LOW_M = 0.080  # above the table: the peg's top face is at ~0.15 m
PEG_BAND_HIGH_M = 0.205
PEG_MIN_X_M = 0.45  # the pegs never come nearer the robot than ~0.6 m
PEG_MIN_PIXELS = 30
BRASS_MIN_RB = 40.0  # mean R - B of the square (brass) peg's top; the steel peg is ~0
PEG_NEAR_M = 0.06  # a peg sample further than this from the model's prediction is dropped
PEG_MAX_SAMPLES_AFTER_LIFT = 8
PEG_EXCLUDE_RADIUS_M = 0.04  # in-hand estimate: ignore points this close to the peg axis

# Drop. Heights of the nut's centre above the peg top.
NUT_HALF_THICKNESS_M = 0.010
DROP_CLEARANCE_M = 0.012  # lowest point of the (possibly slightly tilted) ring above the peg top
DROP_HOVER_ABOVE_M = 0.040
T_TRANSFER_S = 2.0  # lift pose -> hover over the peg (measured 1.6-2.4 s)
# open_gripper() -> the ring reaches the peg top: the pads let go of the handle 0.25-0.30 s
# after the call (measured), then the ring falls the last ~1 cm in ~0.05 s.
DROP_LEAD_S = 0.30
# After the descent returns, the joint target is re-aimed at the peg's position DROP_LEAD_S
# ahead plus the re-aim's own predicted duration (a re-aim within the controller's 0.02 rad
# tolerance returns at once and the arm converges onto it while the gripper opens); repeated
# until the predicted miss is under RETARGET_TOL_M.
RETARGET_TOL_M = 0.004
MAX_RETARGET_S = 0.35  # a longer re-aim chases the peg (it moves 2 cm meanwhile): drop as is
MAX_RETARGETS = 2
MOVE_T0_S = 0.06
MOVE_TAU_S = 0.25
RETARGET_IK_TRIES = 3
RETARGET_RAD_PER_M = 10.0  # a consistent IK step: 2-6 rad per metre of hand travel here (radial moves the most)
REVERSAL_GUARD_S = 0.4
MAX_DROP_WAITS = 4
RETRACT_M = 0.10


def detect_brass_peg(points_base: np.ndarray, valid: np.ndarray, rgb: np.ndarray, table_height: float) -> dict[str, Any] | None:
    """The square (brass) peg's top centre and height, or None when it is not seen."""
    z = points_base[:, :, 2]
    band = valid & (z > table_height + PEG_BAND_LOW_M) & (z < table_height + PEG_BAND_HIGH_M) & (points_base[:, :, 0] > PEG_MIN_X_M)
    structure = np.ones((3, 3), dtype=bool)
    band = ndimage.binary_opening(band, structure=structure, iterations=1)
    labels, count = ndimage.label(band)
    best = None
    rgb_f = np.asarray(rgb, dtype=np.float64)
    for k in range(1, count + 1):
        component = labels == k
        pixels = int(component.sum())
        if pixels < PEG_MIN_PIXELS:
            continue
        colour = rgb_f[component].mean(axis=0)
        rb = float(colour[0] - colour[2])
        if rb < BRASS_MIN_RB:
            continue
        if best is None or rb > best[0]:
            best = (rb, component, pixels)
    if best is None:
        return None
    rb, component, pixels = best
    peg_points = points_base[component]
    peg_points = peg_points[np.isfinite(peg_points).all(axis=1)]
    top_z = float(np.quantile(peg_points[:, 2], 0.95))
    top_points = peg_points[peg_points[:, 2] >= top_z - 0.004]
    if len(top_points) < 20:
        top_points = peg_points
    low_xy = np.quantile(top_points[:, :2], 0.05, axis=0)
    high_xy = np.quantile(top_points[:, :2], 0.95, axis=0)
    center_xy = 0.5 * (low_xy + high_xy)
    return {"center": np.array([center_xy[0], center_xy[1], top_z]), "top_z": top_z, "axis": np.array([1.0, 0.0]), "rb": rb, "pixels": pixels}


PEG_SAMPLES: list = []  # (t, xy) of the square peg
PEG_TOPS: list = []


def add_peg_sample(t: float, peg: dict[str, Any] | None, tag: str) -> None:
    if peg is None:
        record("peg_sample_missing", tag=tag, t=t)
        return
    xy = np.asarray(peg["center"][:2], dtype=np.float64)
    if len(PEG_SAMPLES) >= 3:
        model = MotionModel(PEG_SAMPLES, span_m=PROMPT_SPAN_M)
        miss = float(np.linalg.norm(model.predict_xy(t) - xy))
        if model.fitted and miss > PEG_NEAR_M:
            record("peg_sample_rejected", tag=tag, t=t, xy=xy, miss_m=miss)
            return
    PEG_SAMPLES.append((t, xy))
    PEG_TOPS.append(float(peg["top_z"]))
    record("peg_sample", tag=tag, t=t, xy=xy, top_z=peg["top_z"], rb=peg["rb"], pixels=peg["pixels"])


def perceive_moving_nut(tag: str) -> dict[str, Any]:  # overrides solver_s3_moving's
    """The nut (as solver_s3_moving.py) and, from the same image, the square peg."""
    t = now_s()
    observation = get_observation()  # noqa: F821
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
    depth = _depth_2d(camera["images"]["depth"])
    _, points_base, valid = deproject_depth_image(depth, camera["intrinsics"], camera["pose_mat"])
    table_height = estimate_table_height(points_base, valid)
    nut = detect_nut(points_base, valid, table_height, MOVING_SQUARE_NUT)
    peg = detect_brass_peg(points_base, valid, rgb, table_height)
    add_peg_sample(t, peg, tag)
    record("moving_sample_scene", tag=tag, center=nut["center"], handle_axis=nut["handle_axis"])
    return {"table_height": table_height, "nut": nut, "peg": peg}


def sample_peg(tag: str) -> None:
    t = now_s()
    observation = get_observation()  # noqa: F821
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
    _, points_base, valid = deproject_depth_image(_depth_2d(camera["images"]["depth"]), camera["intrinsics"], camera["pose_mat"])
    table_height = estimate_table_height(points_base, valid)
    add_peg_sample(t, detect_brass_peg(points_base, valid, rgb, table_height), tag)


def peg_model() -> MotionModel:
    return MotionModel(PEG_SAMPLES, span_m=PROMPT_SPAN_M)


def peg_pinned(model: MotionModel) -> bool:
    if len(PEG_SAMPLES) < 3:
        return False
    if model.static:
        return True
    return bool(model.fitted and model.n_reversals >= 1 and PEG_SAMPLES[0][0] <= model.turn_time <= PEG_SAMPLES[-2][0])


def observe_peg_after_lift() -> MotionModel:
    """Fresh peg samples with the nut in the hand until the model is pinned down."""
    for k in range(PEG_MAX_SAMPLES_AFTER_LIFT):
        if k > 0:
            close_gripper()  # noqa: F821 -- already closed: a 1.5 s wait that keeps the nut
        sample_peg(f"after_lift_{k}")
        model = peg_model()
        if k >= 0 and peg_pinned(model) and PEG_SAMPLES and now_s() - PEG_SAMPLES[-1][0] < 0.5:
            break
    model = peg_model()
    record("peg_model", **model.summary())
    return model


# ----------------------------------------------------------------------------------------
# In-hand estimate with the peg masked out
# ----------------------------------------------------------------------------------------

_estimate_in_hand_moving = estimate_in_hand
PEG_EXCLUDE: dict[str, Any] = {"xy": None}


def deproject_depth_image_peg_masked(*args, **kwargs):
    points_camera, points_base, valid = _deproject_depth_image_raw(*args, **kwargs)
    xy = PEG_EXCLUDE.get("xy")
    if xy is not None:
        valid = valid & (np.linalg.norm(points_base[:, :, :2] - np.asarray(xy)[:2], axis=2) > PEG_EXCLUDE_RADIUS_M)
    return points_camera, points_base, valid


_deproject_depth_image_raw = deproject_depth_image


def estimate_in_hand(lift_pose, grasp_z, axis_pred, x_c_pred, peg_xy=None):  # overrides solver_s3_moving's
    global deproject_depth_image
    PEG_EXCLUDE["xy"] = peg_xy
    deproject_depth_image = deproject_depth_image_peg_masked
    try:
        return _estimate_in_hand_moving(lift_pose, grasp_z, axis_pred, x_c_pred)
    finally:
        deproject_depth_image = _deproject_depth_image_raw
        PEG_EXCLUDE["xy"] = None


# ----------------------------------------------------------------------------------------
# Drop onto the moving peg
# ----------------------------------------------------------------------------------------


def reversal_near(model: MotionModel, t: float) -> bool:
    """A predicted reversal of the peg within REVERSAL_GUARD_S before or after t."""
    if model.static:
        return False
    s = [model.s_at(t + dt) for dt in (-REVERSAL_GUARD_S, 0.0, REVERSAL_GUARD_S)]
    return (s[1] - s[0]) * (s[2] - s[1]) <= 0.0


def drop_pose(center_xy: np.ndarray, z: float, axis: np.ndarray, nut_to_grasp: np.ndarray) -> np.ndarray:
    return desired_grasp_pose(np.array([center_xy[0], center_xy[1], z]), axis, nut_to_grasp)


def move_duration(joint_error: float) -> float:
    """Seconds until move_to_joints returns for a target `joint_error` rad from the current
    joints: none within its 0.02 rad tolerance, else the exponential settling measured on
    this arm carrying the nut (0.036 rad -> 0.2 s, 0.094 -> 0.45 s, 0.15 -> 0.55 s, 0.31 ->
    0.75 s; within 0.05 s, where solver_s3_moving's linear descent model was 0.1-0.13 s off)."""
    if joint_error <= 0.02:
        return 0.0
    return MOVE_T0_S + MOVE_TAU_S * math.log(joint_error / 0.02)


def retarget_joints(q_cmd: np.ndarray, pose_old: np.ndarray, pose_new: np.ndarray) -> np.ndarray | None:
    """Joints for `pose_new` as a small step from the commanded `q_cmd` (for `pose_old`): the
    difference of two back-to-back IK solves, which share the warm start and stay on one
    branch. A fresh solve near the current joints can land 0.3 rad away along the arm's
    redundancy for a 1 cm change, and the joint-space move then takes 0.7 s and swings the
    hand. None when the solves disagree (no consistent small step)."""
    for _ in range(RETARGET_IK_TRIES):
        q_old = np.asarray(solve_ik(pose_old[:3, 3], matrix_to_quaternion_wxyz(pose_old[:3, :3])), dtype=np.float64).reshape(7)  # noqa: F821
        q_new = np.asarray(solve_ik(pose_new[:3, 3], matrix_to_quaternion_wxyz(pose_new[:3, :3])), dtype=np.float64).reshape(7)  # noqa: F821
        step = q_new - q_old
        shift = float(np.linalg.norm(pose_new[:3, 3] - pose_old[:3, 3]))
        record("drop_retarget_ik", step_rad=float(np.linalg.norm(step)), shift_m=shift, step=step, q_old_vs_cmd=float(np.linalg.norm(q_old - q_cmd)))
        if np.isfinite(step).all() and float(np.linalg.norm(step)) <= RETARGET_RAD_PER_M * shift + 0.01:
            return q_cmd + step
    record("drop_retarget_skipped", shift_m=float(np.linalg.norm(pose_new[:3, 3] - pose_old[:3, 3])))
    return None


def reach_ranked_axes(peg_xy: np.ndarray, z: float, nut_in_hand: dict[str, Any], nut_to_grasp: np.ndarray) -> list[np.ndarray]:
    """The square ring's four insertion yaws, the one that puts the hand nearest the robot
    first. The moving peg can be up to ~0.83 m from the base, and with the handle pointing
    away or sideways the hand is beyond the arm's reach there (the IK then returns a pose
    2-3 cm short and the ring lands on the peg's edge); with the handle towards the robot
    the hand is ~6.5 cm nearer. Ties (within 2 cm) go to the smaller in-hand rotation."""
    source = np.asarray(nut_in_hand["handle_axis"], dtype=np.float64)
    source = source / np.linalg.norm(source)
    candidates = [np.array([math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)]) for k in range(4)]

    def cost(axis: np.ndarray) -> float:
        hand = drop_pose(peg_xy, z, axis, nut_to_grasp)[:2, 3]
        yaw_change = math.acos(float(np.clip(np.dot(source, axis), -1.0, 1.0)))
        return float(np.linalg.norm(hand)) + 0.01 * yaw_change

    ranked = sorted(candidates, key=cost)
    record("drop_axes", ranked=ranked, hand_radius=[float(np.linalg.norm(drop_pose(peg_xy, z, a, nut_to_grasp)[:2, 3])) for a in ranked])
    return ranked


def drop_on_peg(model: MotionModel, nut_in_hand: dict[str, Any], grasp: dict[str, Any], spec: NutSpec) -> dict[str, Any]:
    grasp_pose = grasp["grasp_pose"]
    nut_to_grasp = compute_nut_to_grasp_transform(nut_in_hand, {"position": grasp_pose[:3, 3], "rotation": grasp_pose[:3, :3]})
    peg_top_z = float(np.median(PEG_TOPS))
    z_drop = peg_top_z + NUT_HALF_THICKNESS_M + DROP_CLEARANCE_M
    z_hover = z_drop + DROP_HOVER_ABOVE_M

    t = now_s()
    target = model.predict_xy(t + T_TRANSFER_S)
    axes = reach_ranked_axes(target, z_hover, nut_in_hand, nut_to_grasp)
    candidates = [(f"handle_axis_{k}", drop_pose(target, z_hover, axis, nut_to_grasp)) for k, axis in enumerate(axes)]
    joints, index, _ = solve_ik_candidates("drop_hover", candidates)
    axis = axes[index]
    record("drop_transfer", t=t, target=target, axis=axis, peg_top_z=peg_top_z, in_hand_source=nut_in_hand["source"])
    move_to_joints(joints)  # noqa: F821

    waits = 0
    while True:
        t = now_s()
        t_end = t + T_SHIFT_S + T_DESC_S
        if not reversal_near(model, t_end + DROP_LEAD_S) or waits >= MAX_DROP_WAITS:
            break
        record("drop_wait", t=t, waits=waits)
        close_gripper()  # noqa: F821 -- a 1.5 s wait, nut held
        waits += 1
    target = model.predict_xy(t + T_SHIFT_S + T_DESC_S + DROP_LEAD_S)
    move_pose("drop_hover_shift", drop_pose(target, z_hover, axis, nut_to_grasp))

    t = now_s()
    q_now = current_joints()
    target = model.predict_xy(t + T_DESC_S + DROP_LEAD_S)
    joints = solve_ik_near("drop", drop_pose(target, z_drop, axis, nut_to_grasp), q_now)
    t_desc = move_duration(float(np.linalg.norm(joints - q_now)))
    target = model.predict_xy(t + t_desc + DROP_LEAD_S)
    pose = drop_pose(target, z_drop, axis, nut_to_grasp)
    joints = solve_ik_near("drop", pose, q_now)
    record("drop_descend", t=t, t_desc=t_desc, target=target, waits=waits)
    move_to_joints(joints)  # noqa: F821
    # The descent's return time varies by +-0.15 s (it ends at a joint-error threshold), i.e.
    # up to 1 cm of peg travel at 6 cm/s: re-aim the held target at where the peg will be
    # when the ring comes down, from the actual time.
    t_planned = t + t_desc
    q_cmd = joints
    for k in range(MAX_RETARGETS):
        t_k = now_s()
        q_now = current_joints()
        duration, q_new, new_target = 0.0, None, target
        # The re-aim itself takes time when it is larger than the controller's tolerance:
        # aim at where the peg will be when it ends (fixed point of target <-> duration).
        for _ in range(3):
            new_target = model.predict_xy(t_k + duration + DROP_LEAD_S)
            if float(np.linalg.norm(new_target - target)) < RETARGET_TOL_M:
                q_new = None
                break
            q_new = retarget_joints(q_cmd, pose, drop_pose(new_target, z_drop, axis, nut_to_grasp))
            if q_new is None:
                break
            duration = move_duration(float(np.linalg.norm(q_new - q_now)))
        if q_new is None:
            break
        if duration > MAX_RETARGET_S:
            record("drop_retarget_too_long", k=k, t=t_k, dt_pred=duration, miss_m=float(np.linalg.norm(model.predict_xy(t_k + DROP_LEAD_S) - target)))
            break
        move_to_joints(q_new)  # noqa: F821
        record("drop_retarget", k=k, t=t_k, dt=now_s() - t_k, dt_pred=duration, target=new_target, shift_m=float(np.linalg.norm(new_target - target)))
        q_cmd, target = q_new, new_target
        pose = drop_pose(target, z_drop, axis, nut_to_grasp)
    t_release = now_s()
    open_gripper()  # noqa: F821
    record("drop_release", t=t_release, t_planned=t_planned, peg_pred_at_drop=model.predict_xy(t_release + DROP_LEAD_S))
    retract = pose.copy()
    retract[2, 3] += RETRACT_M
    move_pose("retract", retract)
    return {
        "target_handle_axis": axis,
        "drop_target_xy": target,
        "t_release_s": t_release,
        "t_release_planned_s": t_planned,
        "drop_waits": waits,
        "peg_top_z": peg_top_z,
    }


# ----------------------------------------------------------------------------------------


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, solver="movingall", nuts=[SQUARE_NUT.name])
    home = home_joints()

    model, samples, scenes = observe_nut_motion()
    if model.static:
        # Nothing moves: the static pipeline as is.
        record("static_fallback")
        RESULT = _jsonable({**insert_nut(SQUARE_NUT), "solver": "movingall", "motion_model": model.summary()})
        record("pipeline_complete", result=RESULT)
        return

    scene = scenes[-1]
    spec = MOVING_SQUARE_NUT
    grasp_z = float(scene["nut"]["center"][2]) + GRASP_Z_LIFT_M
    axis = mean_axis(scenes)
    attempts: list[dict[str, Any]] = []
    grasp = None
    for attempt in range(MAX_RETRIES + 1):
        grasp = intercept(model, axis, grasp_z, attempt)
        attempts.append({k: v for k, v in grasp.items() if k not in ("grasp_pose", "lift_pose", "rotation")})
        if grasp["held"]:
            break
        if attempt == MAX_RETRIES or now_s() > RETRY_DEADLINE_S:
            break
        open_gripper()  # noqa: F821
        record("retry", attempt=attempt, t=now_s())
        move_to_joints(home)  # noqa: F821
        model = reanchor_model(model, samples, scenes)
        axis = mean_axis(scenes[-RETRY_OBS_SAMPLES:])
    assert grasp is not None

    pegs = observe_peg_after_lift()
    nut_in_hand = estimate_in_hand(grasp["lift_pose"], grasp_z, axis, grasp["x_c"], peg_xy=pegs.predict_xy(now_s()))
    drop = drop_on_peg(pegs, nut_in_hand, grasp, spec)

    RESULT = _jsonable(
        {
            "mode": "S3",
            "llm_calls": 0,
            "solver": "movingall",
            "segmentation": "task_known_rgbd_roi",
            "motion_model": model.summary(),
            "peg_model": pegs.summary(),
            "peg_samples": len(PEG_SAMPLES),
            "handle_axis": axis,
            "grasp": {**attempts[-1], "attempts": len(attempts)},
            "attempts": attempts,
            "in_hand": {k: v for k, v in nut_in_hand.items()},
            **drop,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
