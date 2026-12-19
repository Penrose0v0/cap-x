"""Deterministic S3 solver for ``two_arm_handover`` under the moving_target_* presets.

The hammer slides across the table on a hidden carrier (capx/envs/simulators/variant_dynamic.py):
straight line, constant speed, back and forth over a ~20 cm span. The static solver
(solver_s3.py: perceive once, grasp where the hammer was) cannot work here because every
motion primitive takes simulated time while perception takes none. This solver reuses the
static solver's perception pipeline (OWL-ViT box, SAM2 mask, depth) and its handover sequence,
and adds (docs/two-arm-handover-moving.md has the measurements behind every number):

1. Observation. From the home pose (both arms out of the camera's way) the hammer is perceived
   every WAIT_S (``open_gripper_arm0()`` on an already open gripper is the only "wait" the S3
   API has: 30 control steps) until a reversal has been seen with one sample after it; at
   least 5 samples. One wait comes first: the hammer is spawned intersecting the table and
   rises ~2.5 cm while it settles. The tracked point is the HEAD END of the hammer's bounding
   box (x of the box centre, the -Y extreme): good to +-0.1 cm within an episode, whereas the
   handle tip (+Y extreme) is lost by up to 20 cm when the thin handle lies far from the
   camera, which makes the box centre useless as a tracking point.
2. Prediction. ``MotionModel`` (heuristics/common.py): a triangle wave along the fitted line,
   amplitude fixed to the prompted 20 cm span, anchored at the observed reversal.
3. Intercept with Arm 0. The hammer lies along the task frame's Y axis (head at -Y, handle at
   +Y) and the table is only 0.3 m wide, so the carrier can only sweep within a few tens of
   degrees of the hammer's own axis: the hammer mostly slides lengthwise. Arm 0 grasps as in
   the static solver, top-down with the fingers closing across the handle (ARM0_GRASP_WXYZ),
   so the along-handle motion just moves the grip point along the handle and only the lateral
   component (<= 4 cm/s) has to be intercepted inside the 8 cm finger gap. Hover HOVER_HEIGHT_M
   above the predicted grip point, re-aim once from the hover, descend to where the hammer is
   at touchdown, close. The grip is aimed GRIP_FRACTION of the hammer's length from the head
   end (the head's top, 9 cm above the handle, blocks descending fingers); fingertips
   GRASP_BELOW_HANDLE_TOP_M below the perceived handle top (a grasp higher on the handle
   leaves the hammer hanging lower at the handover than Arm 1 expects).
   From the hover and after the re-aim the head is perceived again (no sim time; the camera
   looks along the hammer from the head's side, so the hand over the grip point does not hide
   it) and the residual to the prediction becomes a time shift of the model (``CorrectedModel``):
   without it the fast prediction was 3-5 cm off at touchdown in a third of the episodes.
   Arm 0's poses go through the pose or its 180-degree twin by joint-limit margin first (the
   PyRoKi service, warm-started from its previous answer, sometimes returns a wrist-flipped
   branch that puts the hand centimetres off), then by joint distance. A slow descent is not
   closed on; a miss is detected from the gripper opening after the close and retried from the
   home pose with a fresh observation (the hammer may have been knocked off the carrier's line).
4. Handover as in the static solver (lift, carry to HANDOVER_X, turn the hammer so the handle
   points at Arm 1, Arm 1 grasps the handle further out, Arm 0 lets go), with the lift and the
   turn using the grasp's twin orientation (else the hand spins half a turn with the hammer
   in it), the handover y clipped to the arms' comfortable reach, Arm 1's grasp kept clear of
   the handle tip, and Arm 1 rising straight up from its home before moving over the hammer
   (the static solver's direct home -> pregrasp move sweeps the fingers through the handle
   tip when the handle is long; the plain static solver is 60 % on baseline for that reason).

Primitive durations measured offline on the static task (home -> hover 1.8 s, 8 cm descent
0.85-1.2 s, open/close 1.5 s); the sim clock is ``env.get_current_time_s()`` (RobosuiteBaseEnv),
read before every move so the plan uses the actual elapsed time, not the nominal one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from heuristics.two_arm_handover.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server (brings heuristics.common: MotionModel, observe_motion)

WAIT_S = 1.5  # open_gripper_arm0() = 30 control steps at 20 Hz
MIN_OBS_SAMPLES = 5
MAX_OBS_SAMPLES = 12
PROMPT_SPAN_M = 0.20  # "back and forth over a span of about 20 cm"

# Measured primitive durations (sim seconds), see module docstring.
T_HOVER_S = 1.9  # home -> hover above the hammer
T_SHIFT_S = 0.7  # a few cm of hover shift
T_DESC_S = 0.95  # HOVER_HEIGHT_M descent (measured 0.85-1.2 s)
T_CONTACT_S = 0.3  # close_gripper: the grip point migrates along the handle for about this long (measured <= 1.8 cm at 0.06 m/s)
HOVER_HEIGHT_M = 0.08
# Grip point along the handle, measured from the head end of the perceived box: 30 % of the
# hammer's length within these bounds (the head occupies the first ~4-5 cm; the static solver
# grips at 6 cm; the longer the hammer the more room Arm 1 has further out).
GRIP_FRACTION = 0.30
GRIP_FROM_HEAD_RANGE_M = (0.07, 0.09)
# Arm 1 grasps at most this close to the handle tip.
ARM1_TIP_MARGIN_M = 0.03
# Grasp height: fingertips this far below the perceived top of the handle section (handle
# radius 1.5-2 cm, so ~1 cm below the handle centre, where the static solver's fingertips end).
# A hammer resting on its head's edge has the handle propped 10-15 degrees, one that has rolled
# onto the head's flat side lies 2 cm lower; a grasp higher on the handle leaves the hammer
# hanging lower at the handover than Arm 1 expects.
GRASP_BELOW_HANDLE_TOP_M = 0.028
MIN_HANDLE_BEYOND_GRIP_M = 0.09
# Grasp check from the gripper opening (robot0_cartesian_pos[7], 1 = open): the fingers stop at
# the handle's width (3-4 cm, fraction 0.37-0.5) when they hold it, close fully (~0) when they
# missed, and stay at >= 0.6 when they sit on the head top or pinch the head.
GRASP_OPENING_RANGE = (0.28, 0.58)
# A descent that takes this much longer than planned (an IK branch jump, or fingers blocked by
# the head) is not closed on: the hammer has moved on.
DESCENT_SLACK_S = 0.6
MAX_GRASP_ATTEMPTS = 3
IK_MIN_MARGIN = 0.10
# Re-perception from the hover: the camera looks along the hammer from the head's side, so the
# head end stays visible with the hand over the grip point. The residual between the perceived
# and the predicted head position is turned into a time correction of the motion model (a phase
# error, valid across a reversal) plus a small lateral offset; residuals beyond these are
# treated as a bad detection and ignored.
MAX_TIME_CORRECTION_S = 1.0
MAX_LATERAL_CORRECTION_M = 0.03
# Total hammer length (head end to handle tip): the perceived span is only ever truncated, so
# the longest observation is kept, within the task's range (handle 0.15-0.25 m plus the head).
LENGTH_RANGE_M = (0.18, 0.32)
# The head occupies the first ~4-5.5 cm of the hammer; the handle's top height is measured from
# the mask points in the 8 cm past it. (Its median x is NOT used for tracking: the camera sees
# one side face of the handle, which biases it by 1-3 cm; the box centre x is unbiased.)
HEAD_LENGTH_M = 0.055
HANDLE_SECTION_M = 0.08
# Detection plausibility. OWL-ViT sometimes returns a box over Arm 0 (155 x 190 px, score ~0.09)
# as its best "hammer" when the real hammer scores low; its deprojected "head end" is 0.35 m up
# in the air and one such sample wrecks the motion fit. The hammer's box is ~20 x 60 px in the
# 512 x 512 agentview image and its lowest points rest on the table (z ~ -0.12 in the base
# frame; the robot bases never move vertically). The height extent is not tested: seen from
# the hover the mask includes the gripper above the handle.
MAX_BOX_PX = 110
MIN_BOX_PX = 6
LOW_Z_RANGE_M = (-0.17, -0.07)
MAX_WIDTH_EXTENT_M = 0.14
LENGTH_EXTENT_RANGE_M = (0.05, 0.42)
PERCEIVE_RETRIES = 3
HANDOVER_Y_LIMIT_M = 0.15
# Arm 1 first rises straight up from its home (x ~ 1.18, fingertips ~8 cm above the table) to
# the hover height before moving over the hammer: the direct home -> hover move passes the
# fingers through the handle tip when the handle is long (seen on the static solver too).
ARM1_HOME_X = 1.18
ARM1_PREGRASP_ABOVE_M = 0.10


def now_s() -> float:
    return float(env.get_current_time_s())  # noqa: F821 -- `env` is the sandbox's low-level env


def wait() -> None:
    open_gripper_arm0()  # noqa: F821 -- 30 control steps, gripper already open


def hammer_candidates(rgb: np.ndarray) -> list[dict[str, Any]]:
    """OWL-ViT boxes for the hammer queries, best score first, implausibly large or tiny boxes
    (the arm, the whole table) dropped."""
    candidates: list[dict[str, Any]] = []
    for query in ("hammer", "mallet", "hand tool with a handle"):
        try:
            for detection in detect_object_owlvit(rgb, query):  # noqa: F821
                box = [float(v) for v in detection["box"]]
                w, h = box[2] - box[0], box[3] - box[1]
                if max(w, h) > MAX_BOX_PX or min(w, h) < MIN_BOX_PX:
                    continue
                candidates.append({"box": box, "score": float(detection.get("score", 0.0)), "query": query})
        except Exception as exc:  # noqa: BLE001
            record("detection_error", query=query, error=repr(exc))  # noqa: F821
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates


def perceive_hammer() -> dict[str, Any]:
    """The static solver's hammer_geometry (OWL-ViT box, SAM2 mask, depth, 3-97 % quantile box
    in the base frame) over the best plausible detection, plus `handle_top_z`: the 90 % height
    of the mask points in the handle section just past the head. Raises RuntimeError when no
    detection gives a hammer-sized point cloud."""
    observation = get_observation()  # noqa: F821
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
    rejected = []
    for candidate in hammer_candidates(rgb)[:4]:
        masks = [result for result in segment_sam2(rgb, box=candidate["box"]) if "mask" in result]  # noqa: F821
        if not masks:
            continue
        mask = np.asarray(max(masks, key=lambda item: float(item.get("score", 0.0)))["mask"], dtype=bool)
        points_camera = deproject_mask(camera["images"]["depth"], camera["intrinsics"], mask)
        if len(points_camera) < 50:
            continue
        points = transform_points(camera["pose_mat"], points_camera)
        points = points[np.isfinite(points).all(axis=1)]
        low = np.quantile(points, 0.03, axis=0)
        high = np.quantile(points, 0.97, axis=0)
        extent = high - low
        if not (LOW_Z_RANGE_M[0] <= low[2] <= LOW_Z_RANGE_M[1] and extent[0] <= MAX_WIDTH_EXTENT_M
                and LENGTH_EXTENT_RANGE_M[0] <= extent[1] <= LENGTH_EXTENT_RANGE_M[1]):
            rejected.append({"box": candidate["box"], "score": candidate["score"], "low": low, "extent": extent})
            continue
        section = points[(points[:, 1] > low[1] + HEAD_LENGTH_M) & (points[:, 1] < low[1] + HEAD_LENGTH_M + HANDLE_SECTION_M)]
        center = 0.5 * (low + high)
        if len(section) >= 20:
            handle_x = float(np.median(section[:, 0]))
            handle_top_z = float(np.quantile(section[:, 2], 0.9))
        else:
            handle_x, handle_top_z = float(center[0]), float(low[2]) + 0.058
        geometry = {"center": center, "low": low, "high": high, "length_y": float(extent[1]), "handle_x": handle_x,
                    "handle_top_z": handle_top_z, "n_section": int(len(section)), "score": candidate["score"],
                    "query": candidate["query"], "box": candidate["box"]}
        record("geometry", **geometry)  # noqa: F821
        return geometry
    record("no_plausible_detection", rejected=rejected)  # noqa: F821
    raise RuntimeError("no plausible hammer detection")


def head_point(geometry: dict[str, Any]) -> np.ndarray:
    """The tracked point: box-centre x (across the handle), head-end y."""
    return np.array([geometry["center"][0], geometry["low"][1]], dtype=np.float64)


def observe_hammer_motion() -> tuple[MotionModel, list, list]:
    """Sample the hammer from the home pose until its motion model is pinned down. Returns
    (model, (t, xy) samples, the perceived geometries)."""
    geometries: list = []

    def perceive(k):
        for attempt in range(PERCEIVE_RETRIES):
            try:
                g = perceive_hammer()
                break
            except RuntimeError as exc:
                record("perceive_retry", k=k, attempt=attempt, error=repr(exc))  # noqa: F821
                if attempt == PERCEIVE_RETRIES - 1:
                    raise
                wait()  # another 1.5 s: the hammer moves on, the next frame may detect
        geometries.append(g)
        return head_point(g), g
    wait()  # let the spawned hammer settle onto the table before the first sample
    model, samples, _ = observe_motion(perceive, wait, now_s, record, min_samples=MIN_OBS_SAMPLES,  # noqa: F821
                                       max_samples=MAX_OBS_SAMPLES, span_m=PROMPT_SPAN_M)
    return model, samples, geometries


def hammer_dimensions(geometries: list) -> tuple[float, float]:
    """(total length head end -> tip, grasp z) from the observation samples."""
    length = float(np.clip(max(g["high"][1] - g["low"][1] for g in geometries), *LENGTH_RANGE_M))
    grasp_z = float(np.median([g["handle_top_z"] for g in geometries])) - GRASP_BELOW_HANDLE_TOP_M
    return length, grasp_z


def gripper_opening_arm0() -> float:
    return float(get_observation()["robot0_cartesian_pos"][7])  # noqa: F821


def current_joints_arm0() -> np.ndarray:
    return np.asarray(get_observation()["robot0_joint_pos"], dtype=np.float64).reshape(7)  # noqa: F821


def move_arm0_near(position: np.ndarray, quaternion: np.ndarray, preferred: int) -> int:
    """move_arm0 through the pose or its 180-degree twin. Answers clear of the joint limits
    (margin >= IK_MIN_MARGIN; the wrist-flipped branch puts the hand centimetres off) come
    first, then the preferred twin, then the smallest joint distance from the current joints
    (a branch jump between two neighbouring poses turns a 0.8 s move into a 5 s one). Returns
    the twin used, to try first for the next pose."""
    q_now = current_joints_arm0()
    candidates = [np.asarray(quaternion, dtype=np.float64), quaternion_wxyz_flipped(quaternion)]
    best = None
    for twin in (preferred, 1 - preferred):
        for _ in range(2):
            joints = np.asarray(solve_ik_arm0(np.asarray(position, dtype=np.float64), candidates[twin]), dtype=np.float64).reshape(7)  # noqa: F821
            if not np.isfinite(joints).all():
                continue
            margin = franka_ik_margin(joints)
            distance = float(np.linalg.norm(joints - q_now))
            score = distance + (100.0 if margin < IK_MIN_MARGIN else 0.0) + (3.0 if twin != preferred else 0.0)
            if best is None or score < best[0]:
                best = (score, joints, twin, margin, distance)
    if best is None:
        raise RuntimeError(f"IK returned non-finite joints for {position}")
    _, joints, twin, margin, distance = best
    record("ik_arm0", position=position, twin=twin, margin=margin, joint_distance=distance)  # noqa: F821
    move_to_joints_arm0(joints)  # noqa: F821
    return twin


class CorrectedModel:
    """A MotionModel read with a time shift and a lateral offset, both from re-perceptions."""

    def __init__(self, model: MotionModel) -> None:
        self.model = model
        self.dt = 0.0
        self.lateral = np.zeros(2)
        self.speed = model.speed

    def predict_xy(self, t: float) -> np.ndarray:
        return self.model.predict_xy(t + self.dt) + self.lateral

    def velocity_dir(self, t: float) -> np.ndarray:
        return self.model.velocity_dir(t + self.dt)

    def correct(self, tag: str) -> None:
        """Perceive the head now and absorb the residual (no sim time passes)."""
        t = now_s()
        try:
            observed = head_point(perceive_hammer())
        except Exception as exc:  # noqa: BLE001 -- keep the model if the hand confuses the detector
            record("reperceive_failed", tag=tag, error=repr(exc))  # noqa: F821
            return
        m = self.model
        if m.static or not m.fitted or m.speed < m.MIN_SPEED_MPS:
            return
        predicted = self.predict_xy(t)
        residual = observed - predicted
        along = float(residual @ m.direction)
        lateral = residual - along * m.direction
        sign = float(np.sign(self.velocity_dir(t) @ m.direction)) or 1.0
        dt = along / (sign * m.speed)
        ok = bool(abs(dt) <= MAX_TIME_CORRECTION_S and float(np.linalg.norm(lateral)) <= MAX_LATERAL_CORRECTION_M)
        record("reperceive", tag=tag, t=t, observed=observed, predicted=predicted, along_m=along,  # noqa: F821
               lateral_m=float(np.linalg.norm(lateral)), dt_s=dt, applied=ok)
        if ok:
            self.dt += dt
            self.lateral = self.lateral + lateral


def intercept(model: MotionModel, grasp_z: float, grip_from_head: float) -> dict[str, Any]:
    """Hover above the predicted grip point, re-aim, descend, close, check. Returns the aim and
    timing with "ok"; on a miss the hand is back at the hover height, open."""
    quat = ARM0_GRASP_WXYZ
    open_gripper_arm0()  # noqa: F821
    t = now_s()
    h = model.predict_xy(t + T_HOVER_S + T_SHIFT_S + T_DESC_S + T_CONTACT_S)
    record("intercept_hover", t=t, head_xy=h)  # noqa: F821
    twin = move_arm0_near(np.array([h[0], h[1] + grip_from_head, grasp_z + HOVER_HEIGHT_M]), quat, 0)

    model = CorrectedModel(model)
    model.correct("hover")
    t = now_s()
    h = model.predict_xy(t + T_SHIFT_S + T_DESC_S)
    record("intercept_shift", t=t, head_xy=h)  # noqa: F821
    twin = move_arm0_near(np.array([h[0], h[1] + grip_from_head, grasp_z + HOVER_HEIGHT_M]), quat, twin)
    model.correct("shift")

    t = now_s()
    t_touch = t + T_DESC_S
    t_close = t_touch + T_CONTACT_S
    # Aim at where the hammer is when the fingers come down around the handle (touchdown): the
    # grip point grip_from_head from the head end, clear of the head top. While the fingers
    # close the grip migrates along the handle by v * T_CONTACT_S: towards the head when the
    # hammer moves +Y (head approaching the hand), towards the tip otherwise; the final grip
    # is what Arm 1's grasp distance is computed from.
    h_touch = model.predict_xy(t_touch)
    h_close = model.predict_xy(t_close)
    v_dir = model.velocity_dir(t_close)
    migration = float(h_close[1] - h_touch[1])  # + when the head moves towards +Y
    final_grip = grip_from_head - migration
    aim = np.array([h_touch[0], h_touch[1] + grip_from_head])
    record("intercept_descend", t=t, aim_xy=aim, head_touch_xy=h_touch, head_close_xy=h_close,  # noqa: F821
           t_touch=t_touch, t_close=t_close, velocity_dir=v_dir, migration_m=migration, final_grip_m=final_grip)
    move_arm0_near(np.array([aim[0], aim[1], grasp_z]), quat, twin)
    t_grasp = now_s()
    grasp = {
        "grasp_xy": aim,
        "grasp_time_s": t_grasp,
        "descent_s": t_grasp - t,
        "planned_touch_s": t_touch,
        "planned_close_s": t_close,
        "head_touch_xy": h_touch,
        "head_close_xy": h_close,
        "velocity_dir": v_dir,
        "migration_m": migration,
        "final_grip_m": final_grip,
        "quaternion": quat,
        "gripper_opening": None,
        "ok": False,
    }
    if t_grasp - t <= T_DESC_S + DESCENT_SLACK_S:
        close_gripper_arm0()  # noqa: F821
        opening = gripper_opening_arm0()
        grasp["gripper_opening"] = opening
        grasp["ok"] = GRASP_OPENING_RANGE[0] <= opening <= GRASP_OPENING_RANGE[1]
    record("grasp_check", ok=grasp["ok"], gripper_opening=grasp["gripper_opening"], descent_s=grasp["descent_s"])  # noqa: F821
    grasp["twin"] = twin
    if not grasp["ok"]:
        open_gripper_arm0()  # noqa: F821
        move_arm0_near(np.array([aim[0], aim[1], grasp_z + HOVER_HEIGHT_M]), quat, twin)
    return grasp


def handover(grasp_xy: np.ndarray, handle_from_grip: float, twin: int) -> dict[str, Any]:
    """The static solver's handover sequence from the moment Arm 0 holds the hammer. With the
    grasp made through the 180-degree twin orientation, the lift and the quarter turn use the
    twins too, so the hand does not spin half a turn with the hammer in it and the handle still
    ends up pointing at Arm 1."""
    grasp_quat = ARM0_GRASP_WXYZ if twin == 0 else quaternion_wxyz_flipped(ARM0_GRASP_WXYZ)
    handover_quat = ARM0_HANDOVER_WXYZ if twin == 0 else quaternion_wxyz_flipped(ARM0_HANDOVER_WXYZ)
    y = float(np.clip(grasp_xy[1], -HANDOVER_Y_LIMIT_M, HANDOVER_Y_LIMIT_M))
    move_arm0(np.array([grasp_xy[0], grasp_xy[1], HANDOVER_Z]), grasp_quat)  # noqa: F821
    handover_pos = np.array([HANDOVER_X, y, HANDOVER_Z])
    move_arm0(handover_pos, grasp_quat)  # noqa: F821
    move_arm0(handover_pos, handover_quat)  # noqa: F821

    arm1_x = HANDOVER_X + min(max(MIN_HANDLE_BEYOND_GRIP_M, 0.60 * handle_from_grip), max(handle_from_grip - ARM1_TIP_MARGIN_M, 0.06))
    arm1_grasp = np.array([arm1_x, y, HANDOVER_Z])
    open_gripper_arm1()  # noqa: F821
    move_arm1(np.array([ARM1_HOME_X, y, HANDOVER_Z + ARM1_PREGRASP_ABOVE_M]), ARM1_GRASP_WXYZ)  # noqa: F821
    move_arm1(arm1_grasp + np.array([0.0, 0.0, ARM1_PREGRASP_ABOVE_M]), ARM1_GRASP_WXYZ)  # noqa: F821
    move_arm1(arm1_grasp, ARM1_GRASP_WXYZ)  # noqa: F821
    close_gripper_arm1()  # noqa: F821
    open_gripper_arm0()  # noqa: F821
    record("handover_complete", arm1_grasp=arm1_grasp)  # noqa: F821
    return {"handover_pos": handover_pos, "arm1_grasp": arm1_grasp}


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, privileged_state=False, solver="moving")  # noqa: F821
    home_joints = current_joints_arm0()

    attempts = []
    for attempt in range(MAX_GRASP_ATTEMPTS):
        # (Re)observe from the home pose: after a miss the hammer may have been knocked off the
        # carrier's line, so the motion model is fitted afresh each time.
        model, samples, geometries = observe_hammer_motion()
        length, grasp_z = hammer_dimensions(geometries)
        grip_from_head = float(np.clip(GRIP_FRACTION * length, *GRIP_FROM_HEAD_RANGE_M))
        record("grip_plan", attempt=attempt, length=length, grasp_z=grasp_z, grip_from_head=grip_from_head)  # noqa: F821
        grasp = intercept(model, grasp_z, grip_from_head)
        handle_from_grip = max(MIN_HANDLE_BEYOND_GRIP_M, length - max(grip_from_head, float(grasp["final_grip_m"])))
        attempts.append({"attempt": attempt, "motion_model": model.summary(), "grasp": grasp})
        if grasp["ok"]:
            break
        move_to_joints_arm0(home_joints)  # noqa: F821

    passed = handover(np.asarray(grasp["grasp_xy"]), handle_from_grip, int(grasp["twin"]))

    RESULT = _jsonable(  # noqa: F821
        {
            "mode": "S3",
            "llm_calls": 0,
            "solver": "moving",
            "motion_model": model.summary(),
            "grasp": grasp,
            "attempts": attempts,
            "length_m": length,
            "grasp_z": grasp_z,
            "grip_from_head": grip_from_head,
            "handle_from_grip": handle_from_grip,
            **passed,
        }
    )
    record("pipeline_complete", result=RESULT)  # noqa: F821


if __name__ == "__main__":
    main()
