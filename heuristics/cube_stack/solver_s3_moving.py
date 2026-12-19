"""Deterministic S3 solver for ``cube_stack`` under the moving_target_* presets.

The picked cube (cubeA, the smaller one) slides across the table on a hidden carrier
(capx/envs/simulators/variant_dynamic.py): straight line, constant speed, back and forth over
a ~20 cm span; the base cube (cubeB) stays where it was placed. The static solver
(solver_s3.py: perceive once, grasp where cubeA was) cannot work here because every motion
primitive takes simulated time while perception takes none. This solver reuses the static
solver's depth pipeline (table height, workspace foreground blobs, per-blob geometry), its
motion (``move_pose``, with the IK-twin choice of solver_s3_hard.py) and its placement
(``place_on_base``), and borrows the intercept of the cube_lifting tracking solver
(heuristics/cube_lifting/solver_s3_moving.py):

1. Observation. From the home pose (arm out of the camera's way) both cubes are perceived
   every WAIT_S (``open_gripper()`` on an already open gripper is the only "wait" the S3 API
   has: 30 control steps). cubeA's samples feed ``observe_motion`` / ``MotionModel``
   (heuristics/common.py): line direction from the principal axis, speed and turning time from
   a grid search, amplitude fixed to the prompted 20 cm span unless more was seen. cubeB's
   samples are averaged: it is static, so its centre and top height are known before the
   grasp and need no second look. The static solver's blob ranking is not used as is: from
   the home pose the open fingers are two small foreground blobs 17 cm above the table, and
   whenever the sliding cubeA passes within a few cm of cubeB (the sweep keeps 6.5 cm between
   their centres, a few pixels in the image) the two cubes merge into one blob, so the
   static ranking picked the fingers as "the cubes" on about a third of the frames.
   ``perceive_cubes`` keeps only blobs whose top is 2.5-8 cm above the table and, when fewer
   than two remain (cubes merged), waits and looks again instead of recording a sample. The
   size ranking is also too close to call (depth footprints 5.2-5.8 cm for cubeA against
   5.8-7.6 cm for cubeB) and swapped the roles in about one frame in ten; the roles are
   assigned instead by cubeB's fixed position once seen, and by top height before that.
2. Intercept. Hover 6 cm above the predicted grasp point, re-aim once from the hover (short
   move, cheap), descend to the point predicted for touchdown minus a 0.75 cm lead, close,
   lift 18 cm. The hand is yawed so the fingers close ALONG the motion: a cube that arrives
   inside the 8 cm finger gap slides against the leading finger and stays trapped, so the
   timing tolerance is the gap margin (+-2 cm, +-0.67 s at 3 cm/s, +-0.33 s at 6 cm/s). A
   touchdown planned beyond MAX_REACH_M from the base is postponed until the cube comes back
   within GOOD_REACH_M (a far top-down grasp comes back with q7 clamped and lands short).
3. Place. The static solver's ``place_on_base`` on the averaged cubeB detection. The cube is
   centred between the fingers along the closing axis when they close, and the lateral
   prediction error is a few mm, so the grasp-to-centre offset is taken as zero.

IK: as in solver_s3_hard.py, the IK service sometimes answers with the wrist-flipped branch
or a clamped q7 (franka_ik_margin), whose hand is centimetres off and whose joint-space move
takes 3-4 s instead of 1-2 s; the gripper is symmetric under 180 deg about its approach axis,
so the twin with the better margin is chosen at the hover (from the predicted grasp pose) and
at the preplace, and kept through the descent.

Primitive durations were measured offline on this task (home -> 6 cm hover 2.3-3.0 s
depending on where the cube is, a 3 cm hover shift 0.6-0.7 s, the 6 cm descent 0.4-0.5 s,
close 1.5 s); the sim clock (``env.get_current_time_s()``, RobosuiteBaseEnv) is read before
every move so the plan always uses the actual elapsed time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from heuristics.cube_stack.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server (brings heuristics.common: MotionModel, observe_motion)

WAIT_S = 1.5  # open_gripper() = 30 control steps at 20 Hz
MIN_OBS_SAMPLES = 5
MAX_OBS_SAMPLES = 12
PROMPT_SPAN_M = 0.20  # "back and forth over a span of about 20 cm"

# Measured primitive durations (sim seconds), see module docstring.
T_HOVER_S = 3.0
T_SHIFT_S = 0.65
T_DESC_S = 0.5  # 6 cm descent
# At touchdown the cube should sit a little past the finger-gap centre, on the side of the finger
# it is moving towards: it then slides against that finger and stays trapped, whereas a cube
# still short of the centre risks the trailing finger landing on it.
TOUCHDOWN_LEAD_M = 0.0075
HOVER_HEIGHT_M = 0.06  # lower than the static solver's 9 cm approach: shorter descent, shorter prediction horizon
# Yaw of the top-down hand whose fingers close along world -y (measured: closing axis for
# yaw theta is (sin theta, -cos theta)); to close along direction angle phi use theta = phi + 90 deg.
MAX_HAND_YAW_RAD = np.pi / 2


def now_s() -> float:
    return float(env.get_current_time_s())  # noqa: F821 -- `env` is the sandbox's low-level env


def wait() -> None:
    open_gripper()  # noqa: F821 -- 30 control steps, gripper already open


def timed_move(label: str, position: np.ndarray, quaternion: np.ndarray) -> float:
    """move_pose plus the measured duration (sim s) in the trace; returns the duration."""
    t0 = now_s()
    move_pose(label, position, quaternion)  # noqa: F821
    dt = now_s() - t0
    record("motion_done", label=label, duration_s=dt)  # noqa: F821
    return dt


# Blob tops this far above the table are cubes (cubeA 4.2 cm on its slab, cubeB 5 cm); the open
# fingers at the home pose sit ~17 cm up, the table's own noise under 1 cm.
CUBE_TOP_ABOVE_TABLE_M = (0.025, 0.08)
MAX_BAD_FRAMES = 6  # merged cubes: look again after a wait, this many times per sample
BASE_MATCH_M = 0.02  # a blob this close to where cubeB was seen before is cubeB
MIN_TOP_DIFF_M = 0.004  # cubeB's top is 0.8 cm above cubeA's; below this the heights are noise

GRIPPER_TWIN_INDEX = 0
MIN_IK_MARGIN_RAD = 0.16
# The twin is chosen from the predicted grasp pose before the hover (choose_twin) and at the
# preplace; every other move keeps it (a 180 deg wrist turn between the hover and the re-aim
# costs 2-3 s and the intercept, so "hover_shift" must not re-choose).
TWIN_SWITCH_LABELS = ("preplace_target",)
# A top-down grasp further than this from the base (xy, base frame) comes back with q7 clamped
# and the hand short of the target (reach 0.83 m missed, 0.80 m still worked): when the cube
# would be out there at the planned touchdown, wait for it to come back (its path is 20 cm).
MAX_REACH_M = 0.78
GOOD_REACH_M = 0.74


def assign_roles(pair: list[dict[str, Any]], base_xy: Any) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Which of the two cube blobs is cubeB (base) and which cubeA (target). The static
    solver's size ranking (5 cm vs 4 cm) is not reliable here: the depth footprints of the two
    cubes overlap by a centimetre, and a swapped sample puts cubeB's position into cubeA's
    track. cubeB does not move, so once it has been seen the blob at its position is the base
    (within BASE_MATCH_M); before that the taller top is the base (cubeB's top is 5 cm above
    the table, cubeA's 4.2 cm on its slab), and footprint only when the tops cannot be told."""
    a, b = pair
    if base_xy is not None:
        da = float(np.linalg.norm(a["geometry"]["center"][:2] - base_xy))
        db = float(np.linalg.norm(b["geometry"]["center"][:2] - base_xy))
        if (da < BASE_MATCH_M) != (db < BASE_MATCH_M):
            return (a, b, "position") if da < db else (b, a, "position")
    dz = float(a["geometry"]["top_z"] - b["geometry"]["top_z"])
    if abs(dz) >= MIN_TOP_DIFF_M:
        return (a, b, "height") if dz > 0 else (b, a, "height")
    return a, b, "footprint"


def perceive_cubes(phase: str, base_xy: Any = None) -> dict[str, Any]:
    """The static solver's depth pipeline, with the blobs filtered by height (fingers out),
    the roles assigned by `assign_roles` (`base_xy`: cubeB's position seen so far) and a
    RuntimeError("merged") when the two cubes are not separable in this frame."""
    observation = get_observation()  # noqa: F821
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
    depth = _depth_2d(camera["images"]["depth"])
    points_camera, valid = deproject_depth_image(depth, camera["intrinsics"])  # noqa: F821
    height, width = valid.shape
    points_base = transform_points(camera["pose_mat"], points_camera.reshape(-1, 3)).reshape(height, width, 3)
    flat_points = points_base.reshape(-1, 3)
    finite = np.isfinite(flat_points).all(axis=1)
    if int(finite.sum()) < 1000:
        raise RuntimeError("insufficient finite depth points to estimate table")
    table_height = estimate_table_height(flat_points[finite])  # noqa: F821
    fg_mask = workspace_foreground_mask(points_base, valid, table_height)  # noqa: F821
    detections = component_detections(fg_mask, points_base, MIN_MASK_PIXELS)
    cubes = [d for d in detections
             if CUBE_TOP_ABOVE_TABLE_M[0] <= d["top_z"] - table_height <= CUBE_TOP_ABOVE_TABLE_M[1]]
    scored: list[dict[str, Any]] = []
    for det in cubes:
        interior = erode_mask(det["mask"], iterations=1)  # noqa: F821
        try:
            geom = estimate_object_geometry(points_camera, interior, camera["pose_mat"], CUBE_A_SIDE_M)  # noqa: F821
        except RuntimeError:
            continue
        extent_xy = np.sort(geom["obb_extent"][:2])
        scored.append({**det, "interior": interior, "geometry": geom,
                       "footprint": float(np.sqrt(extent_xy[0] * extent_xy[1])),
                       "aspect": float(extent_xy[1] / max(extent_xy[0], 1e-6))})
    squareish = [item for item in scored if item["aspect"] <= 1.6]
    if len(squareish) < 2:
        record("perception_skip", phase=phase, blobs=len(detections), cube_blobs=len(scored),  # noqa: F821
               aspects=[round(item["aspect"], 2) for item in scored])
        raise RuntimeError("merged")
    squareish.sort(key=lambda item: item["footprint"], reverse=True)
    base, target, rule = assign_roles(squareish[:2], base_xy)
    record("cube_pair", rule=rule, base_footprint=base["footprint"], base_center_xy=base["geometry"]["center"][:2],  # noqa: F821
           base_top_z=base["geometry"]["top_z"], target_footprint=target["footprint"],
           target_center_xy=target["geometry"]["center"][:2], target_top_z=target["geometry"]["top_z"],
           rejected=len(detections) - 2)
    save_detection_overlay(phase, rgb, [target, base])  # noqa: F821
    return {"phase": phase, "table_height": table_height, "target": target, "base": base,
            "detection_count": len(detections)}


def move_pose(label: str, position: np.ndarray, quaternion: np.ndarray) -> None:  # overrides the base solver's
    """move_pose with the IK twin chosen at the hover / preplace and kept afterwards."""
    global GRIPPER_TWIN_INDEX
    target_position = np.asarray(position, dtype=np.float64).reshape(3)
    target_quaternion = np.asarray(quaternion, dtype=np.float64).reshape(4)
    if label in TWIN_SWITCH_LABELS:
        joints, index, margin = solve_ik_symmetric(solve_ik, target_position, target_quaternion,  # noqa: F821
                                                   preferred=GRIPPER_TWIN_INDEX, min_margin=MIN_IK_MARGIN_RAD)
        if index != GRIPPER_TWIN_INDEX:
            record("gripper_twin_switch", label=label, twin=index, margin=margin)  # noqa: F821
            GRIPPER_TWIN_INDEX = index
    else:
        index = GRIPPER_TWIN_INDEX
        quaternion_used = target_quaternion if index == 0 else quaternion_wxyz_flipped(target_quaternion)
        joints = np.asarray(solve_ik(target_position, quaternion_used), dtype=np.float64).reshape(7)  # noqa: F821
        margin = franka_ik_margin(joints)
    if not np.isfinite(joints).all():
        raise RuntimeError(f"IK returned non-finite joints for {label}: {joints}")
    record("motion", label=label, position=target_position, quaternion=target_quaternion, twin=index, ik_margin=margin)  # noqa: F821
    move_to_joints(joints)  # noqa: F821


def observe_pair_motion() -> tuple[MotionModel, dict[str, Any], list[dict[str, Any]]]:
    """Sample both cubes from the home pose until cubeA's motion model is pinned down
    (common.py's observe_motion with the static solver's pair perception). Returns the model,
    the last perception and the list of base (cubeB) geometries seen."""
    bases: list[dict[str, Any]] = []

    def perceive(k):
        base_xy = np.median([np.asarray(b["center"][:2]) for b in bases], axis=0) if bases else None
        for attempt in range(MAX_BAD_FRAMES + 1):
            try:
                p = perceive_cubes(f"observe_{k}" + (f"_{attempt}" if attempt else ""), base_xy)
                break
            except RuntimeError as exc:
                if str(exc) != "merged" or attempt == MAX_BAD_FRAMES:
                    raise
                wait()  # the cubes are not separable in this frame: let cubeA move on
        bases.append(p["base"]["geometry"])
        return p["target"]["geometry"]["center"], p

    model, _, last = observe_motion(perceive, wait, now_s, record, min_samples=MIN_OBS_SAMPLES,  # noqa: F821
                                    max_samples=MAX_OBS_SAMPLES, span_m=PROMPT_SPAN_M)
    return model, last, bases


def static_base_detection(bases: list[dict[str, Any]]) -> dict[str, Any]:
    """A detection-shaped dict for place_on_base from the base cube seen at every sample
    (median centre and top: it does not move, outliers come from perception)."""
    centers = np.array([np.asarray(b["center"], dtype=np.float64) for b in bases])
    tops = np.array([float(b["top_z"]) for b in bases])
    center = np.median(centers, axis=0)
    top_z = float(np.median(tops))
    record("base_estimate", center=center, top_z=top_z, n=len(bases),  # noqa: F821
           center_spread_m=float(np.ptp(centers[:, :2], axis=0).max()) if len(centers) > 1 else 0.0)
    return {"geometry": {"center": center, "top_z": top_z}}


def hand_quaternion_for_direction(direction: np.ndarray) -> np.ndarray:
    """Top-down hand with the finger closing axis along `direction` (xy, either sign)."""
    phi = float(np.arctan2(direction[1], direction[0]))
    theta = phi + np.pi / 2
    theta = (theta + np.pi / 2) % np.pi - np.pi / 2  # closing axis is symmetric: fold into [-90, 90)
    theta = float(np.clip(theta, -MAX_HAND_YAW_RAD, MAX_HAND_YAW_RAD))
    base = Rotation.from_quat(
        [TOP_DOWN_QUATERNION_WXYZ[1], TOP_DOWN_QUATERNION_WXYZ[2], TOP_DOWN_QUATERNION_WXYZ[3], TOP_DOWN_QUATERNION_WXYZ[0]]
    )
    q = (Rotation.from_euler("z", theta) * base).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def choose_twin(position: np.ndarray, quaternion: np.ndarray, label: str) -> None:
    """Set the IK twin for the coming sequence from the pose that constrains it most."""
    global GRIPPER_TWIN_INDEX
    _, index, margin = solve_ik_symmetric(solve_ik, position, quaternion, preferred=GRIPPER_TWIN_INDEX, min_margin=MIN_IK_MARGIN_RAD)  # noqa: F821
    if index != GRIPPER_TWIN_INDEX:
        record("gripper_twin_switch", label=label, twin=index, margin=margin)  # noqa: F821
    GRIPPER_TWIN_INDEX = index
    record("twin_chosen", label=label, twin=index, margin=margin, reach_m=float(np.linalg.norm(position[:2])))  # noqa: F821


def wait_for_reach(model: MotionModel, lead_s: float) -> None:
    """If the cube would be beyond MAX_REACH_M at the planned touchdown, wait (at most one
    period) until the planned touchdown lies within GOOD_REACH_M."""
    reach = float(np.linalg.norm(model.predict_xy(now_s() + lead_s)))
    if reach <= MAX_REACH_M:
        return
    period = 4.0 * model.amplitude / max(model.speed, 1e-3)
    t0 = now_s()
    for _ in range(int(period / WAIT_S) + 2):
        wait()
        reach = float(np.linalg.norm(model.predict_xy(now_s() + lead_s)))
        if reach <= GOOD_REACH_M:
            break
    record("intercept_delayed", waited_s=now_s() - t0, reach_m=reach)  # noqa: F821


def intercept(model: MotionModel, grasp_z: float) -> dict[str, Any]:
    """Hover above the predicted grasp point, re-aim, descend at the predicted time, close,
    lift. Returns the grasp bookkeeping (aim, time, hand quaternion)."""
    quat = hand_quaternion_for_direction(model.direction)
    open_gripper()  # noqa: F821
    lead = T_HOVER_S + T_SHIFT_S + T_DESC_S
    wait_for_reach(model, lead)
    t = now_s()
    aim = model.predict_xy(t + lead)
    choose_twin(np.array([aim[0], aim[1], grasp_z]), quat, "grasp_plan")
    record("intercept_hover", t=t, aim_xy=aim)  # noqa: F821
    timed_move("hover", np.array([aim[0], aim[1], grasp_z + HOVER_HEIGHT_M]), quat)

    t = now_s()
    aim = model.predict_xy(t + T_SHIFT_S + T_DESC_S)
    record("intercept_shift", t=t, aim_xy=aim)  # noqa: F821
    timed_move("hover_shift", np.array([aim[0], aim[1], grasp_z + HOVER_HEIGHT_M]), quat)

    t = now_s()
    t_touch = t + T_DESC_S
    aim = model.predict_xy(t_touch) - TOUCHDOWN_LEAD_M * model.velocity_dir(t_touch)
    record("intercept_descend", t=t, aim_xy=aim, velocity_dir=model.velocity_dir(t_touch))  # noqa: F821
    timed_move("grasp", np.array([aim[0], aim[1], grasp_z]), quat)
    t_grasp = now_s()
    close_gripper()  # noqa: F821
    timed_move("lift", np.array([aim[0], aim[1], grasp_z + LIFT_CLEARANCE_M]), quat)
    return {"grasp_xy": aim, "aim_time_s": t_touch, "grasp_time_s": t_grasp, "quaternion": quat}


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, solver="moving")  # noqa: F821

    model, last, bases = observe_pair_motion()
    base = static_base_detection(bases)
    grasp_z = float(np.mean([p[2] for _, p in model.samples]))
    grasp = intercept(model, grasp_z)

    # The fingers centre the cube along their closing axis and the lateral prediction error
    # is a few mm: the grasp point is taken as the cube centre.
    place_on_base(base, CUBE_A_SIDE_M, np.zeros(3), grasp["quaternion"])  # noqa: F821

    diagnostics: dict[str, Any] = {"base_center_xy": base["geometry"]["center"][:2].tolist()}
    try:
        final = perceive_single("final")  # noqa: F821
        stack_height = float(final["top_z"] - last["table_height"])
        expected_min = base["geometry"]["top_z"] - last["table_height"] + 0.5 * CUBE_A_SIDE_M
        diagnostics.update(
            {
                "final_top_center_xy": final["top_center_xy"],
                "final_top_z": final["top_z"],
                "stack_height_m": stack_height,
                "expected_min_stack_height_m": expected_min,
                "final_blob_count": final["blob_count"],
            }
        )
        record("final_diagnostics", stack_height_m=stack_height,  # noqa: F821
               expected_min_stack_height_m=expected_min, final_blob_count=final["blob_count"])
    except Exception as exc:
        diagnostics["verification_error"] = repr(exc)
        record("verification_warning", error=repr(exc))  # noqa: F821

    RESULT = _jsonable(  # noqa: F821
        {
            "mode": "S3",
            "llm_calls": 0,
            "solver": "moving",
            "motion_model": model.summary(),
            "grasp": grasp,
            "table_height_m": last["table_height"],
            **diagnostics,
        }
    )
    record("pipeline_complete", result=RESULT)  # noqa: F821


if __name__ == "__main__":
    main()
