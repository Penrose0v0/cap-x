"""Deterministic S3 solver for ``nut_assembly`` under the moving_target_* presets.

The square nut slides across the table on a hidden carrier (capx/envs/simulators/
variant_dynamic.py): straight line, constant speed (3 or 6 cm/s), back and forth over a
~20 cm span; the pegs stay put. The static solver (solver_s3.py: perceive once, grasp the
handle where it was) cannot work, because every motion primitive takes simulated time while
perception takes none. This solver reuses the static solver's perception (``detect_nut``,
``detect_square_peg`` on the birdview RGB-D, with a wider source ROI), the level-up solver's
IK branch selection (``solve_ik_candidates``) and the insertion sequence, and adds:

1. Observation. From the home pose the nut's hole centre is perceived every WAIT_S
   (``open_gripper()`` on an open gripper is the only "wait" the S3 API has: 30 control
   steps, 1.5 s) until the triangle-wave model (heuristics/common.py MotionModel, amplitude
   fixed to the prompted 20 cm span) is pinned down; samples more than OUTLIER_M off the
   fitted wave (a bad detection) are dropped. The handle axis is averaged over the samples:
   the carrier drags the nut without rotating it.
2. Intercept. The grasp is on the handle, fingers closing ACROSS it, so (unlike the lifting
   solver's cube) the nut cannot be trapped against a finger: the fingers have to come down
   around the handle at the right moment, and -- the constraint that actually decides the
   plan -- nothing of the nut may pass under the pads while they are below the nut's top,
   which is the last ~0.35 s of the descent (the joint controller converges exponentially).
   A pad landing on the ring bar (outer face 4.4 cm from the hole) or on the handle's edge
   shoves the nut off its track and the grasp is lost. So:
     - the handle is centred between the pads (which open to +-4.0 cm; the handle's side is
       at 1.6 cm) in the middle of that window, 0.15 s before touchdown, which keeps a handle
       moving across the pads at 6 cm/s within +-1.1 cm of the centre line;
     - along the handle the pads aim at X_C_AIM_M (6.6 cm from the hole: between the ring
       bar's face plus half a pad, 5.4 cm, and the last position with the whole pad on the
       handle, 7.1 cm) for the moment the first pad touches the handle, which the measured
       finger-closing profile gives from the lateral speed (0.17-0.40 s after close starts);
       from then on the pad's friction pins the nut to the gripper;
     - a plan is only executed if, over the whole window, the pads stay beyond the ring bar
       and the hole stays within 2.2 cm of the centre line. That rules out the legs of the
       triangle wave on which the nut arrives ring-first; the solver waits at the hover
       (1.5 s steps, up to 7.5 s) for a leg on which the handle leads.
   The final descent is 4 cm (pads 1 cm above the nut's top at the hover). Its duration is
   set by how far the grasp's IK solution is from the current joints: the IK service's
   answers for poses 4 cm apart can differ by 0.5 rad in the wrist's redundant pair, so the
   solver re-solves a few times, keeps the nearest solution and predicts the settling time
   from the remaining joint distance (0.5 s + 0.75 s/rad, measured). The planned touchdown
   time is then right to a few hundredths of a second.
3. In-hand correction. A timing error of dt shifts the handle in the fingers by speed x dt
   along the handle (the parallel gripper centres it across), while the square peg leaves
   only ~6 mm of clearance per side. After the lift the nut is perceived again from the
   birdview: the far edge of the ring (4.375 cm beyond the hole centre, 8.75 cm wide) gives
   the hole's position along the gripper's x axis to about a millimetre; its lateral
   position and yaw are taken from the ring's width and the edge's direction only when the
   whole ring is seen (with the handle pointing away from the robot the arm hides one side
   of it, and then the gripper-centred prior, right to 2 mm in every ground-truth check, is
   used). The insertion is planned from this measured nut-in-hand transform; when the ring
   is not seen at all it falls back to the planned grasp offset.
4. Retry. If the gripper closed on nothing or could not close (the pads on the ring), it
   opens, returns to the home pose, re-anchors the motion model with three more samples (a
   shoved nut keeps the carrier's direction, speed and phase but is offset) and intercepts
   again (once, if at least ~17 s of the 45 s horizon remain).

Primitive durations measured offline on this task: home -> hover 1.65-2.1 s, hover shift
0.75-1.0 s, 4 cm descent 0.5-1.05 s depending on the joint-space distance, close 1.5 s with
finger contact at 0.40 s on a centred handle, lift 1.1 s. The sim clock is
``env.get_current_time_s()``. Offline (harness, 20 episodes per speed): 20/20 at 3 cm/s,
20/20 at 6 cm/s.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server (MotionModel, observe_motion)
from heuristics.nut_assembly.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.nut_assembly.solver_s3_hard import *  # noqa: F401,F403 -- inlined: solve_ik_candidates, move_pose, ranked_target_handle_axes

record = make_recorder("nut_assembly_moving", TRACE, ARTIFACT_DIR)

# The moving nut can be anywhere within 20 cm of its sampled drop zone: widen the static
# solver's source ROI (base frame) accordingly, keeping clear of the peg ROI (x > 0.68).
MOVING_SQUARE_NUT = SQUARE_NUT._replace(source_x_range=(0.16, 0.70), source_y_range=(-0.12, 0.45))

WAIT_S = 1.5  # open_gripper() = 30 control steps at 20 Hz
MIN_OBS_SAMPLES = 5
MAX_OBS_SAMPLES = 12
RETRY_OBS_SAMPLES = 3  # after a missed grasp: enough to re-anchor the model's position
OUTLIER_M = 0.015  # a sample this far off the fitted wave is a bad detection and is dropped
PROMPT_SPAN_M = 0.20  # "back and forth over a span of about 20 cm"

# Measured primitive durations (sim seconds), see module docstring.
T_HOVER_S = 1.8
T_SHIFT_S = 0.8
T_DESC_S = 0.75  # 4 cm descent, nominal; the actual plan uses descent_time() below
T_DESC_BASE_S = 0.50
T_DESC_PER_RAD_S = 0.75
IK_NEAR_ATTEMPTS = 4
IK_NEAR_GOOD_RAD = 0.30
T_CONTACT_S = 0.40  # close_gripper start -> pads touch a handle centred between them (measured)
# Pad travel (m, from the 4.0 cm open position) every 0.05 s after close_gripper starts, measured.
PAD_TRAVEL_M = (0.000, 0.001, 0.0033, 0.0063, 0.0097, 0.0134, 0.0172, 0.0211, 0.0247)
PAD_OPEN_HALF_GAP_M = 0.040
HANDLE_HALF_WIDTH_M = 0.015875
# The pads are below the nut's top for about the last 0.35 s of the descent (the joint
# controller converges exponentially, so most of a 4 cm descent is spent low): in that window
# nothing of the nut may pass under them, or they land on it and shove it off its track. The
# handle is therefore centred between the pads in the MIDDLE of that window, 0.15 s before
# touchdown, which keeps a handle moving across the pads within +-1.1 cm of the centre line
# (open pads 4.0 cm out, handle side at 1.6 cm) at 6 cm/s; and the ring bar (outer face
# 4.4 cm from the hole) must stay clear of the pads over the same window, which rules out
# the legs on which the nut arrives ring-first (the solver waits for the other leg).
T_LAT_S = -0.15
DANGER_BEFORE_S = 0.35
RING_CLEAR_M = 0.054  # pad centre at least this far out while over the nut (ring face 0.04375 + half a pad + 2 mm)
HANDLE_CLEAR_M = 0.022  # |lateral| of the hole from the gripper's centre line while descending
# Pads' bottom 1 cm above the nut's top at the hover: a short final descent converges faster
# and more uniformly than the static solver's 8 cm approach.
HOVER_HEIGHT_M = 0.04
GRASP_Z_LIFT_M = 0.004

# Pad centre along the handle at first contact (metres from the hole centre): the usable
# range is 0.054 (ring bar's outer face 0.04375 + half a pad) to 0.071 (last position with
# the whole 1.6 cm pad on the handle, tip at 0.07925). Nearer the tip is the safer side: a
# pad that overhangs the tip still grips and the in-hand estimate absorbs the offset, a pad
# on the ring bar is fatal.
X_C_AIM_M = 0.066
MAX_WAITS = 5  # at the hover, waiting for a usable leg of the triangle wave (7.5 s > a half period at 3 cm/s)
MIN_GRIP_OPENING = 0.15  # robot_cartesian_pos[-1] (gripper qpos / 4 cm); the handle gives ~0.38, nothing ~0
MAX_GRIP_OPENING = 0.50  # wider: the pads landed on the ring and could not close
MAX_RETRIES = 1
RETRY_DEADLINE_S = 28.0  # sim seconds since reset; the robosuite horizon is 50 s and insertion takes ~10 s

# In-hand re-estimation (birdview RGB-D of the lifted nut).
RING_OUTER_HALF_M = 0.04375  # hole centre -> outer face of the ring bars (square nut)
INHAND_BAND_BELOW_M = 0.05  # a nut gripped near the handle tip hangs tilted, ring down
INHAND_BAND_ABOVE_M = 0.025
INHAND_MIN_POINTS = 300
FAR_STRIP_M = 0.012
RING_FULL_WIDTH_M = 0.080  # the ring is 8.75 cm wide; less than this means part of it is hidden
RING_EDGE_MIN_M = 0.060

HOME_JOINTS_FALLBACK = np.array([0.0, -1.585, 0.0, -2.645, 0.0, 1.0, 0.785])


def now_s() -> float:
    return float(env.get_current_time_s())  # noqa: F821 -- `env` is the sandbox's low-level env


def wait() -> None:
    open_gripper()  # noqa: F821 -- 30 control steps, gripper already open


def perp(axis: np.ndarray) -> np.ndarray:
    return np.array([-axis[1], axis[0]], dtype=np.float64)


# ----------------------------------------------------------------------------------------
# Observation
# ----------------------------------------------------------------------------------------


def perceive_moving_nut(tag: str) -> dict[str, Any]:
    scene = perceive_initial_scene(MOVING_SQUARE_NUT)
    record("moving_sample_scene", tag=tag, center=scene["nut"]["center"], handle_axis=scene["nut"]["handle_axis"])
    return scene


def mean_axis(scenes: list[dict[str, Any]]) -> np.ndarray:
    axes = np.array([s["nut"]["handle_axis"] for s in scenes], dtype=np.float64)
    ref = axes[-1]
    axes[axes @ ref < 0] *= -1.0  # the sign is disambiguated per sample; fold any flips
    axis = axes.mean(axis=0)
    return axis / np.linalg.norm(axis)


def fit_without_outliers(samples: list) -> MotionModel:
    """MotionModel on `samples`, dropping (one at a time, at most two) samples further than
    OUTLIER_M from the fitted wave: a bad hole-centre detection would otherwise bend the fit."""
    model = MotionModel(samples, span_m=PROMPT_SPAN_M)
    kept = list(samples)
    for _ in range(2):
        if len(kept) <= MIN_OBS_SAMPLES or model.static or not model.fitted:
            break
        residuals = np.array([np.linalg.norm(np.asarray(p[:2]) - model.predict_xy(t)) for t, p in kept])
        worst = int(np.argmax(residuals))
        if residuals[worst] < OUTLIER_M:
            break
        record("motion_outlier_dropped", t=kept[worst][0], residual_m=float(residuals[worst]))
        kept.pop(worst)
        model = MotionModel(kept, span_m=PROMPT_SPAN_M)
    return model


def observe_nut_motion():
    """Sample the hole centre from the home pose until the motion model is pinned down
    (heuristics/common.py observe_motion), then refit without outliers."""
    scenes: list[dict[str, Any]] = []

    def perceive(k):
        scene = perceive_moving_nut(f"observe_{k}")
        scenes.append(scene)
        return scene["nut"]["center"][:2], scene

    model, samples, _ = observe_motion(
        perceive, wait, now_s, record, min_samples=MIN_OBS_SAMPLES, max_samples=MAX_OBS_SAMPLES, span_m=PROMPT_SPAN_M
    )
    if not model.static:
        model = fit_without_outliers(samples)
    record("motion_model", **model.summary(), handle_axis=mean_axis(scenes))
    return model, samples, scenes


def reanchor_model(model: MotionModel, samples: list, scenes: list) -> MotionModel:
    """After a missed grasp the fingers may have shoved the nut: it still rides the carrier
    (same direction, speed and phase) but offset from where it was. Three new samples give
    the offset; if they disagree with each other the model is refitted from fresh samples."""
    k0 = len(samples)
    new: list = []
    for k in range(RETRY_OBS_SAMPLES):
        if k > 0:
            wait()
        scene = perceive_moving_nut(f"reobserve_{k0 + k}")
        scenes.append(scene)
        new.append((now_s(), np.asarray(scene["nut"]["center"][:2], dtype=np.float64)))
    residuals = np.array([p - model.predict_xy(t) for t, p in new])
    shift = residuals.mean(axis=0)
    spread = float(np.max(np.linalg.norm(residuals - shift, axis=1)))
    if spread < OUTLIER_M:
        model.origin = model.origin + shift
        samples.extend(new)
        record("motion_model_reanchored", shift_xy=shift, spread_m=spread, **model.summary())
        return model
    record("motion_model_refit", spread_m=spread)

    def perceive(k):
        scene = perceive_moving_nut(f"reobserve_{k0 + RETRY_OBS_SAMPLES + k}")
        scenes.append(scene)
        return scene["nut"]["center"][:2], scene

    fresh = list(new)
    model2, more, _ = observe_motion(
        perceive, wait, now_s, record, min_samples=max(2, MIN_OBS_SAMPLES - len(fresh)), max_samples=MAX_OBS_SAMPLES - len(fresh), span_m=PROMPT_SPAN_M
    )
    fresh.extend(more)
    model2 = fit_without_outliers(fresh)
    samples[:] = fresh
    record("motion_model", **model2.summary(), handle_axis=mean_axis(scenes))
    return model2


# ----------------------------------------------------------------------------------------
# Intercept planning
# ----------------------------------------------------------------------------------------


def first_contact_time(lateral_speed: float) -> float:
    """Seconds after close_gripper starts until a pad meets the side of a handle that was
    centred at T_LAT_S and moves across the pads at `lateral_speed`: from then on the nut is
    pinned to the gripper (the pad's friction beats the carrier's drag) and its position
    along the handle no longer changes. 0.40 s for a handle moving along the pads only."""
    for k, travel in enumerate(PAD_TRAVEL_M):
        t = 0.05 * k
        pad = PAD_OPEN_HALF_GAP_M - travel
        edge = HANDLE_HALF_WIDTH_M + abs(lateral_speed) * abs(t - T_LAT_S)
        if pad <= edge:
            return max(0.05, t - 0.025)
    return T_CONTACT_S


def plan_contact(model: MotionModel, axis: np.ndarray, t_touch: float) -> dict[str, Any]:
    """Where to put the pads for a touchdown at `t_touch` (fingers open, descending onto the
    nut's path) so that they close on the handle; see the module docstring."""
    h_lat = model.predict_xy(t_touch + T_LAT_S)
    velocity = (model.predict_xy(t_touch + 0.05) - model.predict_xy(t_touch - 0.05)) / 0.1
    lateral_speed = float(np.dot(velocity, perp(axis)))
    along_speed = float(np.dot(velocity, axis))
    t_contact = first_contact_time(lateral_speed)
    t_c = t_touch + t_contact
    h_c = model.predict_xy(t_c)
    # Hole position: along the axis as at first pad contact, across it as at T_LAT_S.
    hole_aim = h_lat + float(np.dot(h_c - h_lat, axis)) * axis
    aim = hole_aim + X_C_AIM_M * axis
    # Nothing of the nut under the descending pads, and the ring bar clear of them until the
    # pads have the handle.
    feasible = True
    min_x, max_lat = np.inf, 0.0
    for t in np.arange(t_touch - DANGER_BEFORE_S, t_c + 1e-6, 0.05):
        rel = aim - model.predict_xy(t)
        x, lat = float(np.dot(rel, axis)), float(np.dot(rel, perp(axis)))
        min_x = min(min_x, x)
        if t <= t_touch + 1e-6:
            max_lat = max(max_lat, abs(lat))
    feasible = min_x >= RING_CLEAR_M and max_lat <= HANDLE_CLEAR_M
    return {
        "aim_xy": aim,
        "hole_xy_contact": h_c,
        "t_touch": t_touch,
        "t_contact": t_c,
        "contact_delay": t_contact,
        "lateral_speed": lateral_speed,
        "along_speed": along_speed,
        "x_c": X_C_AIM_M,
        "min_x_over_descent": min_x,
        "max_lateral_over_descent": max_lat,
        "feasible": bool(feasible),
    }


def current_joints() -> np.ndarray:
    return np.asarray(get_observation()["robot_joint_pos"][:7], dtype=np.float64)  # noqa: F821


def solve_ik_near(label: str, pose: np.ndarray, reference: np.ndarray, attempts: int = IK_NEAR_ATTEMPTS) -> np.ndarray:
    """IK for `pose` with the solution nearest `reference` (the current joints) among a few
    re-solves, on the good branch: the IK service's answers for two poses 4 cm apart can
    differ by 0.5 rad in the wrist's redundant pair, and the joint controller then needs
    1.0 s instead of 0.6 s to settle."""
    transform = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    quaternion = matrix_to_quaternion_wxyz(transform[:3, :3])
    best = None
    for attempt in range(attempts):
        joints = np.asarray(solve_ik(transform[:3, 3], quaternion), dtype=np.float64).reshape(7)  # noqa: F821
        if not np.isfinite(joints).all():
            continue
        margin = franka_ik_margin(joints)
        distance = float(np.linalg.norm(joints - reference))
        key = (margin < MIN_JOINT_MARGIN_RAD, distance)
        if best is None or key < best[0]:
            best = (key, joints, distance, margin)
        if margin >= MIN_JOINT_MARGIN_RAD and distance < IK_NEAR_GOOD_RAD:
            break
    if best is None:
        raise RuntimeError(f"IK returned non-finite joints for {label}")
    record("ik_near", label=label, distance_rad=best[2], margin=best[3], attempts=attempt + 1)
    return best[1]


def descent_time(joint_distance: float) -> float:
    """Settling time of a 4 cm descent from the joint-space distance to its target (measured:
    0.27 rad -> 0.70 s, 0.55 -> 0.90 s, 0.72 -> 1.05 s)."""
    return float(np.clip(T_DESC_BASE_S + T_DESC_PER_RAD_S * joint_distance, 0.55, 1.2))


def grasp_rotation(axis: np.ndarray) -> np.ndarray:
    """Top-down hand with gripper x pointing from the handle to the hole (static convention)."""
    return analytic_handle_grasp({"handle_axis": axis, "handle_center": np.zeros(3)})["rotation"]


def intercept(model: MotionModel, axis: np.ndarray, grasp_z: float, attempt: int) -> dict[str, Any]:
    rotation = grasp_rotation(axis)
    flipped = rotation @ np.diag([-1.0, -1.0, 1.0])
    open_gripper()  # noqa: F821
    t = now_s()
    plan = plan_contact(model, axis, t + T_HOVER_S + T_SHIFT_S + T_DESC_S)
    hover_z = grasp_z + HOVER_HEIGHT_M
    # IK branch for this yaw, decided once at the hover; the gripper is symmetric under 180 deg.
    _, which, _ = solve_ik_candidates(
        "hover_branch",
        [("as_planned", pose_matrix(np.r_[plan["aim_xy"], hover_z], rotation)), ("flipped", pose_matrix(np.r_[plan["aim_xy"], hover_z], flipped))],
    )
    if which == 1:
        rotation = flipped
    record("intercept_hover", attempt=attempt, t=t, **{k: v for k, v in plan.items()})
    move_pose("hover", pose_matrix(np.r_[plan["aim_xy"], hover_z], rotation))

    waits = 0
    while True:
        t = now_s()
        plan = plan_contact(model, axis, t + T_SHIFT_S + T_DESC_S)
        if plan["feasible"] or waits >= MAX_WAITS:
            break
        record("intercept_wait", attempt=attempt, t=t, waits=waits, min_x=plan["min_x_over_descent"], max_lateral=plan["max_lateral_over_descent"], along_speed=plan["along_speed"])
        wait()
        waits += 1
    record("intercept_shift", attempt=attempt, t=t, waits=waits, **{k: v for k, v in plan.items()})
    move_pose("hover_shift", pose_matrix(np.r_[plan["aim_xy"], hover_z], rotation))

    # The descent: its duration depends on how far the grasp's IK solution is from the
    # current joints, so solve first (choosing the nearest solution), then aim for that time.
    t = now_s()
    q_now = current_joints()
    plan = plan_contact(model, axis, t + T_DESC_S)
    joints = solve_ik_near("grasp", pose_matrix(np.r_[plan["aim_xy"], grasp_z], rotation), q_now)
    t_desc = descent_time(float(np.linalg.norm(joints - q_now)))
    plan = plan_contact(model, axis, t + t_desc)
    grasp_pose = pose_matrix(np.r_[plan["aim_xy"], grasp_z], rotation)
    joints = solve_ik_near("grasp", grasp_pose, q_now)
    record("intercept_descend", attempt=attempt, t=t, t_desc=t_desc, joint_distance=float(np.linalg.norm(joints - q_now)), **{k: v for k, v in plan.items()})
    record("motion", label="grasp", position=grasp_pose[:3, 3], quaternion=matrix_to_quaternion_wxyz(rotation))
    move_to_joints(joints)  # noqa: F821
    t_touch = now_s()
    close_gripper()  # noqa: F821
    t_contact = t_touch + plan["contact_delay"]
    lift_pose = grasp_pose.copy()
    lift_pose[2, 3] += LIFT_DISTANCE_M
    move_pose("lift_nut", lift_pose)
    opening = float(get_observation()["robot_cartesian_pos"][-1])  # noqa: F821
    held = MIN_GRIP_OPENING <= opening <= MAX_GRIP_OPENING
    record(
        "grasp_outcome",
        attempt=attempt,
        t_touch=t_touch,
        t_touch_planned=plan["t_touch"],
        t_contact=t_contact,
        gripper_opening=opening,
        held=held,
        pred_hole_xy_contact=model.predict_xy(t_contact),
    )
    return {
        "grasp_pose": grasp_pose,
        "lift_pose": lift_pose,
        "rotation": rotation,
        "grasp_xy": plan["aim_xy"],
        "x_c": plan["x_c"],
        "t_touch_planned_s": plan["t_touch"],
        "t_touch_s": t_touch,
        "t_contact_s": t_contact,
        "pred_hole_xy": model.predict_xy(t_contact),
        "waits": waits,
        "gripper_opening": opening,
        "held": held,
    }


# ----------------------------------------------------------------------------------------
# In-hand re-estimation
# ----------------------------------------------------------------------------------------


def estimate_in_hand(lift_pose: np.ndarray, grasp_z: float, axis_pred: np.ndarray, x_c_pred: float) -> dict[str, Any]:
    """The lifted nut's hole centre and handle axis relative to the gripper, from the
    birdview depth image: far ring edge (along x), ring width (across) and edge direction
    (yaw). Falls back to the predicted in-hand pose when the ring is not seen."""
    # Frame for the estimate: hx points from the grasp towards the hole as predicted (the
    # gripper's own x axis may be the 180 deg twin, see intercept's IK branch choice).
    hx = -np.asarray(axis_pred, dtype=np.float64) / np.linalg.norm(axis_pred)
    gx, gy = hx, perp(hx)
    g_xy = lift_pose[:2, 3]
    predicted = {
        "center": np.array([*(g_xy + x_c_pred * (-axis_pred)), grasp_z]),
        "handle_axis": axis_pred,
        "source": "predicted",
    }
    try:
        observation = get_observation()  # noqa: F821
        camera = observation[CAMERA_NAME]
        _, points_base, valid = deproject_depth_image(_depth_2d(camera["images"]["depth"]), camera["intrinsics"], camera["pose_mat"])
        z_nut = grasp_z + LIFT_DISTANCE_M
        dz = points_base[:, :, 2] - z_nut
        band = valid & (dz > -INHAND_BAND_BELOW_M) & (dz < INHAND_BAND_ABOVE_M) & (np.linalg.norm(points_base[:, :, :2] - g_xy, axis=2) < 0.16)
        pts = points_base[band]
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) < INHAND_MIN_POINTS:
            raise RuntimeError(f"only {len(pts)} nut-height points around the gripper")
        d = pts[:, :2] - g_xy
        u = d @ gx
        v = d @ gy
        u_far = float(np.quantile(u, 0.995))
        hole_u = u_far - RING_OUTER_HALF_M
        ring = (u > hole_u - 0.05) & (u < hole_u + 0.05)
        if int(ring.sum()) < 100:
            raise RuntimeError("ring not seen")
        # Across the handle the parallel gripper centres the nut (|offset| < 2 mm in every
        # ground-truth check), so the ring's width is only used when the whole ring is seen:
        # with the handle pointing away from the robot the arm hides one side of it.
        v_lo, v_hi = float(np.quantile(v[ring], 0.01)), float(np.quantile(v[ring], 0.99))
        hole_v = 0.5 * (v_lo + v_hi) if v_hi - v_lo > RING_FULL_WIDTH_M else 0.0
        strip = u > u_far - FAR_STRIP_M
        yaw = 0.0
        if int(strip.sum()) >= 30 and float(np.ptp(v[strip])) > RING_EDGE_MIN_M:
            slope = float(np.polyfit(v[strip], u[strip], 1)[0])  # du/dv along the far edge
            yaw = math.atan(slope)
        if not (0.03 < hole_u < 0.10) or abs(hole_v) > 0.01 or abs(yaw) > math.radians(15):
            raise RuntimeError(f"implausible in-hand estimate hole_u={hole_u:.3f} hole_v={hole_v:.3f} yaw={math.degrees(yaw):.1f}")
        # The far edge runs along (slope, 1) in (gx, gy); the nut's +x (hole -> handle) is
        # perpendicular to it and points back towards the grasp: (-cos yaw, sin yaw).
        c, s = math.cos(yaw), math.sin(yaw)
        axis_g = np.array([-c, s])  # in (gx, gy) coordinates
        axis = axis_g[0] * gx + axis_g[1] * gy
        center_xy = g_xy + hole_u * gx + hole_v * gy
        estimate = {
            "center": np.array([center_xy[0], center_xy[1], grasp_z]),
            "handle_axis": axis / np.linalg.norm(axis),
            "source": "birdview_far_edge",
            "hole_u": hole_u,
            "hole_v": hole_v,
            "yaw_deg": math.degrees(yaw),
            "points": int(len(pts)),
        }
        record("in_hand_estimate", **estimate, predicted_hole_u=x_c_pred, predicted_axis=axis_pred)
        return estimate
    except Exception as exc:
        record("in_hand_estimate_fallback", error=repr(exc), predicted_hole_u=x_c_pred)
        return predicted


# ----------------------------------------------------------------------------------------
# Insertion (the level-up solver's sequence, from the lift pose)
# ----------------------------------------------------------------------------------------


def insert_from_hand(scene: dict[str, Any], nut_in_hand: dict[str, Any], grasp: dict[str, Any], spec: NutSpec) -> dict[str, Any]:
    grasp_pose = grasp["grasp_pose"]
    nut_to_grasp = compute_nut_to_grasp_transform(nut_in_hand, {"position": grasp_pose[:3, 3], "rotation": grasp_pose[:3, :3]})
    axes = ranked_target_handle_axes({"nut": {"handle_axis": nut_in_hand["handle_axis"]}, "peg": scene["peg"]}, spec)
    peg_top_z = float(scene["peg"]["top_z"])
    peg_xy = np.asarray(scene["peg"]["center"], dtype=np.float64)[:2]
    centers = {
        "preinsert": np.array([peg_xy[0], peg_xy[1], peg_top_z + PREINSERT_CLEARANCE_M]),
        "engage": np.array([peg_xy[0], peg_xy[1], peg_top_z + ENGAGE_CLEARANCE_M]),
        "insert": np.array([peg_xy[0], peg_xy[1], peg_top_z - INSERT_DEPTH_M]),
    }
    preinsert_candidates = [
        (f"handle_axis_{index}", desired_grasp_pose(centers["preinsert"], axis, nut_to_grasp)) for index, axis in enumerate(axes)
    ]
    joints, index, _ = solve_ik_candidates("preinsert", preinsert_candidates)
    target_axis = axes[index]
    record(
        "rigid_transform",
        nut_to_grasp=nut_to_grasp,
        in_hand_source=nut_in_hand["source"],
        target_handle_axis=target_axis,
        target_centers=centers,
    )
    preinsert_pose = preinsert_candidates[index][1]
    record("motion", label="preinsert", position=preinsert_pose[:3, 3], quaternion=matrix_to_quaternion_wxyz(preinsert_pose[:3, :3]))
    move_to_joints(joints)  # noqa: F821
    for label in ("engage", "insert"):
        move_pose(label, desired_grasp_pose(centers[label], target_axis, nut_to_grasp))
    open_gripper()  # noqa: F821
    retract_pose = desired_grasp_pose(centers["insert"], target_axis, nut_to_grasp)
    retract_pose[:3, 3] += np.array([0.0, 0.0, RETRACT_DISTANCE_M])
    move_pose("retract", retract_pose)
    # Back over the source region so the camera sees the pegs without the arm.
    camera_clear = grasp["lift_pose"].copy()
    move_pose("camera_clear", camera_clear)

    diagnostics: dict[str, Any] = {}
    try:
        final_observation = get_observation()  # noqa: F821
        final_camera = final_observation[CAMERA_NAME]
        final_rgb = np.asarray(final_camera["images"]["rgb"], dtype=np.uint8)
        _, final_points_base, final_valid = deproject_depth_image(
            final_camera["images"]["depth"], final_camera["intrinsics"], final_camera["pose_mat"]
        )
        diagnostics = save_final_overlay(
            final_rgb, final_camera, final_points_base, final_valid, scene["table_height"], scene["peg"]["center"],
            target_axis, handle_offset=spec.handle_center_offset, artifact_prefix=spec.artifact_prefix,
        )
        record("final_diagnostics", nut=spec.name, **diagnostics)
    except Exception as exc:
        diagnostics = {"verification_error": repr(exc)}
        record("verification_warning", nut=spec.name, error=repr(exc))
    return {"nut_to_grasp": nut_to_grasp, "target_handle_axis": target_axis, **diagnostics}


# ----------------------------------------------------------------------------------------


def home_joints() -> np.ndarray:
    try:
        return np.asarray(obs["robot_joint_pos"][:7], dtype=np.float64)  # noqa: F821 -- the sandbox's initial observation
    except Exception:
        return HOME_JOINTS_FALLBACK.copy()


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, solver="moving", nuts=[SQUARE_NUT.name])
    home = home_joints()

    model, samples, scenes = observe_nut_motion()
    if model.static:
        # Nothing moves (e.g. the baseline preset): the static pipeline as is.
        record("static_fallback")
        RESULT = _jsonable({**insert_nut(SQUARE_NUT), "solver": "moving", "motion_model": model.summary()})
        record("pipeline_complete", result=RESULT)
        return

    scene = scenes[-1]
    spec = MOVING_SQUARE_NUT
    # Pads 1.6 cm tall: at the nut's mid-height their bottom is 2 mm above the table and a
    # 3 mm tracking error makes them scrape; 4 mm higher keeps 1.6 cm of pad on the handle.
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
        # Missed: let go, clear the camera, re-anchor the motion model and try again.
        open_gripper()  # noqa: F821
        record("retry", attempt=attempt, t=now_s())
        move_to_joints(home)  # noqa: F821
        model = reanchor_model(model, samples, scenes)
        axis = mean_axis(scenes[-RETRY_OBS_SAMPLES:])
    assert grasp is not None

    nut_in_hand = estimate_in_hand(grasp["lift_pose"], grasp_z, axis, grasp["x_c"])
    insertion = insert_from_hand(scene, nut_in_hand, grasp, spec)

    RESULT = _jsonable(
        {
            "mode": "S3",
            "llm_calls": 0,
            "solver": "moving",
            "segmentation": "task_known_rgbd_roi",
            "motion_model": model.summary(),
            "handle_axis": axis,
            "grasp": {**attempts[-1], "attempts": len(attempts)},
            "attempts": attempts,
            "in_hand": {k: v for k, v in nut_in_hand.items()},
            "peg_top_center": scene["peg"]["center"],
            "table_height_m": scene["table_height"],
            **insertion,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
