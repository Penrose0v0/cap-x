"""Deterministic S3 solver for ``nut_disassembly`` under the moving_all_* presets.

Under moving_all_* (capx/envs/simulators/variant_dynamic.py) both pegs slide back and forth
(each on its own straight ~20 cm path, own direction and phase, 3 or 6 cm/s) and the square
peg pushes the nut seated on it along. This solver combines the static disassembly solver's
seated-nut perception (solver_s3.py ``detect_seated_nut``) with the nut_assembly tracking
machinery (solver_s3_moving.py's ``intercept`` and solver_s3_movingall.py's peg tracking):

1. Observation. From the home pose, every WAIT_S: both pegs (the brass square one and the
   steel round one, ``detect_pegs``) and the seated nut around the square peg (hole centre,
   handle axis). Until the square peg's ``MotionModel`` has a reversal inside the sampled
   window (as ``observe_motion``).
2. Nut model. The ring has ~6.7 mm of play around the peg on each side, so the pushed nut
   trails the peg by that much along the motion and stays put for the first 2 x 6.7 mm after
   a reversal (backlash). ``SeatedNutModel`` predicts the hole from the peg's model with that
   backlash (measured from the samples) and the mean sideways offset.
3. Grasp just before a reversal (``intercept_at_reversal``). close_gripper() holds the arm
   still for 1.5 s and the kinematically driven peg passes through a clamped ring instead of
   pushing it, so the pads clamp `clamp_lead` before a peg reversal (the peg then crosses the
   ring's play); hover, 1.5 s waits and wrist-roll dithers to hit that time, descent timed
   with ``move_duration``. Then a tracking lift (``tracking_lift``): steps up to above the peg
   top, each aiming the hand so the ring stays centred on the peg's predicted position.
4. Put down. A spot for the nut's centre on the table, at least PLACE_PATH_CLEAR_M from every
   point either peg can pass through (from each peg's samples: the 20 cm segment must contain
   the observed span, so the union of its possible placements is used), reachable, nearest to
   the hand; carry at the lifted height, lower slowly, release, retract (the static solver's
   ``Mover`` sequence).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage
from heuristics.nut_disassembly.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.nut_assembly.solver_s3_movingall import *  # noqa: F401,F403 -- inlined: peg tracking, intercept

record = make_recorder("nut_disassembly_movingall", TRACE, ARTIFACT_DIR)

STEEL_MAX_RB = 20.0  # mean R - B of the round (steel) peg's top (~ -7)
PEG_SPAN_M = 0.20  # each peg's path, from the prompt
PATH_PAD_M = 0.01
SQUARE_BACKLASH_M = 0.0067  # prior: square hole half-side (22.7 mm) minus the peg's (16 mm)
MAX_BACKLASH_M = 0.012

# Lift: the ring has to rise above the peg top (15 cm above the table) while following it.
LIFT_CLEAR_M = 0.175  # nut bottom 2.5 cm above the peg top
LIFT_STEPS = 4
# Put-down.
PLACE_PATH_CLEAR_M = 0.15  # nut centre to any point of either peg's path (the prompt's 15 cm)
PLACE_X_RANGE_M = (0.36, 0.64)
PLACE_Y_RANGE_M = (-0.30, 0.32)
PLACE_GRID_M = 0.02
PLACE_MAX_HAND_RADIUS_M = 0.70

ROUND_PEG_SAMPLES: list = []


def detect_pegs(points_base: np.ndarray, valid: np.ndarray, rgb: np.ndarray, table_height: float) -> dict[str, Any]:
    """Both pegs' top centres: the brass (square) one as nut_assembly's ``detect_brass_peg``,
    the steel (round) one as the most grey tall component."""
    square = detect_brass_peg(points_base, valid, rgb, table_height)
    z = points_base[:, :, 2]
    band = valid & (z > table_height + PEG_BAND_LOW_M) & (z < table_height + PEG_BAND_HIGH_M) & (points_base[:, :, 0] > PEG_MIN_X_M)
    band = ndimage.binary_opening(band, structure=np.ones((3, 3), dtype=bool), iterations=1)
    labels, count = ndimage.label(band)
    rgb_f = np.asarray(rgb, dtype=np.float64)
    best = None
    for k in range(1, count + 1):
        component = labels == k
        pixels = int(component.sum())
        if pixels < PEG_MIN_PIXELS:
            continue
        colour = rgb_f[component].mean(axis=0)
        rb = float(colour[0] - colour[2])
        if rb > STEEL_MAX_RB:
            continue
        if best is None or pixels > best[1]:
            best = (component, pixels)
    round_peg = None
    if best is not None:
        pts = points_base[best[0]]
        pts = pts[np.isfinite(pts).all(axis=1)]
        top_z = float(np.quantile(pts[:, 2], 0.95))
        top = pts[pts[:, 2] >= top_z - 0.004]
        if len(top) < 20:
            top = pts
        center_xy = 0.5 * (np.quantile(top[:, :2], 0.05, axis=0) + np.quantile(top[:, :2], 0.95, axis=0))
        round_peg = {"center": np.array([center_xy[0], center_xy[1], top_z]), "top_z": top_z}
    return {"square": square, "round": round_peg}


SEATED_SCENES: list = []


def perceive_seated_moving(tag: str) -> dict[str, Any]:
    t = now_s()
    observation = get_observation()  # noqa: F821
    camera = observation[CAMERA_NAME]
    rgb = np.asarray(camera["images"]["rgb"], dtype=np.uint8)
    _, points_base, valid = deproject_depth_image(_depth_2d(camera["images"]["depth"]), camera["intrinsics"], camera["pose_mat"])
    table_height = estimate_table_height(points_base, valid)
    pegs = detect_pegs(points_base, valid, rgb, table_height)
    add_peg_sample(t, pegs["square"], tag)
    if pegs["round"] is not None:
        ROUND_PEG_SAMPLES.append((t, np.asarray(pegs["round"]["center"][:2], dtype=np.float64)))
    nut = None
    if pegs["square"] is not None:
        try:
            nut = detect_seated_nut(points_base, valid, table_height, pegs["square"], SQUARE_SEATED)
        except Exception as exc:  # noqa: BLE001 -- a missed detection only costs a sample
            record("seated_nut_missing", tag=tag, error=repr(exc))
    scene = {"t": t, "table_height": table_height, "pegs": pegs, "nut": nut}
    if nut is not None:
        SEATED_SCENES.append(scene)
        record("seated_sample", tag=tag, t=t, hole=nut["center"][:2], axis=nut["handle_axis"], method=nut["center_method"], peg=pegs["square"]["center"][:2])
    return scene


class SeatedNutModel:
    """The seated nut's hole centre from the square peg's MotionModel: the ring trails the
    peg by `backlash` along its motion and stays put for the first 2 x backlash of peg travel
    after a reversal; plus a constant sideways offset."""

    def __init__(self, peg: MotionModel, backlash: float, lateral: float) -> None:
        self.peg = peg
        self.backlash = float(backlash)
        self.lateral = float(lateral)
        self.static = peg.static
        d = peg.direction
        self.perp = np.array([-d[1], d[0]])

    def _sign(self, t: float) -> float:
        return float(np.sign(self.peg.s_at(t + 0.02) - self.peg.s_at(t - 0.02))) or 1.0

    def s_at(self, t: float) -> float:
        peg = self.peg
        if peg.static or not peg.fitted:
            return peg.s_at(t)
        sign = self._sign(t)
        half = 2.0 * peg.amplitude / peg.speed  # time between reversals
        k = math.floor((t - peg.turn_time) / half)
        t_rev = peg.turn_time + k * half
        s_rev = peg.s_at(t_rev)
        s = peg.s_at(t)
        if abs(s - s_rev) < 2.0 * self.backlash:
            return s_rev + self.backlash * sign  # still crossing the play after the reversal
        return s - self.backlash * sign

    def predict_xy(self, t: float) -> np.ndarray:
        return self.peg.origin + self.s_at(t) * self.peg.direction + self.lateral * self.perp

    def summary(self) -> dict[str, Any]:
        return {**self.peg.summary(), "backlash_m": self.backlash, "lateral_m": self.lateral}


def seated_model(peg: MotionModel) -> SeatedNutModel:
    along, lateral = [], []
    perp = np.array([-peg.direction[1], peg.direction[0]])
    for scene in SEATED_SCENES:
        nut = scene["nut"]
        if nut["center_method"] != "hollow_center":
            continue
        t = scene["t"]
        rel = np.asarray(nut["center"][:2]) - peg.predict_xy(t)
        sign = float(np.sign(peg.s_at(t + 0.02) - peg.s_at(t - 0.02))) or 1.0
        along.append(-float(np.dot(rel, peg.direction)) * sign)
        lateral.append(float(np.dot(rel, perp)))
    backlash = float(np.clip(np.median(along), 0.0, MAX_BACKLASH_M)) if len(along) >= 3 else SQUARE_BACKLASH_M
    lat = float(np.median(lateral)) if lateral else 0.0
    model = SeatedNutModel(peg, backlash, lat)
    record("seated_model", **model.summary(), n_hollow=len(along))
    return model


def observe_seated() -> tuple[MotionModel, SeatedNutModel, dict[str, Any]]:
    last = None
    for k in range(MAX_OBS_SAMPLES):
        if k > 0:
            wait()
        scene = perceive_seated_moving(f"observe_{k}")
        if scene["nut"] is not None:
            last = scene
        if len(PEG_SAMPLES) >= MIN_OBS_SAMPLES and len(SEATED_SCENES) >= 2:
            model = peg_model()
            if model.static or peg_pinned(model):
                break
    model = peg_model()
    record("peg_model", **model.summary())
    if last is None:
        raise RuntimeError("the seated nut was never detected")
    return model, seated_model(model), last


# ----------------------------------------------------------------------------------------
# Tracking lift (replaces intercept's straight lift)
# ----------------------------------------------------------------------------------------

# Grasp timing. close_gripper() holds the arm still for 1.5 s and the pads have the handle
# from ~0.4 s in, so for ~1.1 s the clamped ring cannot follow the peg, and the peg (driven
# kinematically) passes through the ring bar instead of pushing it: a few mm are harmless, a
# few cm leave the ring hooked on the peg and the lift tears it out of the pads. The only slow
# moment of the peg is a reversal, where it crosses the ring's play (2 x backlash) without
# pushing; so the pads clamp X before a reversal, X splitting the remaining overrun evenly
# between the two ring bars (pushed forward X*v before the reversal, then back).
T_PAD_CLAMP_S = 0.40  # close_gripper start -> pads have the handle
T_CLAMP_HOLD_S = 1.10  # pads clamped, arm still
T_HOVER_MIN_S = 2.4  # now -> earliest touchdown (hover + descent)
MAX_FINE_WAIT_S = 1.6
DITHER_MIN_S = 0.12
MAX_REVERSALS = 4
MAX_DITHERS = 4
SAME_BRANCH_RAD = 0.05
WRIST_ROLL_LIMIT_RAD = 2.7  # joint 7 limit 2.897
LATE_TOL_S = 0.45  # a touchdown later than this misses the reversal: aim at the next one
MAX_REPLANS = 2
LAST_REVERSAL_S = 32.0  # grasp + lift + put-down take ~15 s of the 50 s horizon
GRASP_REACH_M = 0.70  # hand radius from the base: comfortable
GRASP_REACH_HARD_M = 0.78  # beyond this the top-down grasp at table height is out of reach
DITHER_MAX_RAD = 0.6
LAST_RETRY_S = 24.0  # a retry after this cannot finish the put-down within the 50 s horizon
LIFT_AIM_FRACTION = 0.6  # each lift step aims at the peg this far through the step (the hand is front-loaded)

LIFT_TRACK: dict[str, Any] = {"peg": None, "hand_to_hole": None}
_move_pose_plain = move_pose


def clamp_lead(peg: MotionModel, backlash: float) -> float:
    v = max(peg.speed, 1e-3)
    return float(np.clip((T_CLAMP_HOLD_S * v - 2.0 * backlash) / (3.0 * v), 0.0, 0.5 * T_CLAMP_HOLD_S))


def reversals_after(peg: MotionModel, t: float, count: int) -> list[float]:
    half = 2.0 * peg.amplitude / max(peg.speed, 1e-3)
    k = math.ceil((t - peg.turn_time) / half)
    return [peg.turn_time + (k + i) * half for i in range(count)]


def tracking_lift(label: str, lift_pose: np.ndarray) -> None:
    """From the grasp to above the peg top, keeping the ring centred on the peg: each step's
    hand target is the peg's predicted position (LIFT_AIM_FRACTION through the step) plus the
    hand -> hole offset of the grasp."""
    peg: MotionModel = LIFT_TRACK["peg"]
    hand_to_hole = LIFT_TRACK["hand_to_hole"]
    grasp_pose = lift_pose.copy()
    grasp_pose[2, 3] -= LIFT_DISTANCE_M
    z0 = float(grasp_pose[2, 3])
    quat = matrix_to_quaternion_wxyz(lift_pose[:3, :3])
    xy, z = grasp_pose[:2, 3], z0
    for step in range(1, LIFT_STEPS + 1):
        z = z0 + LIFT_CLEAR_M * step / LIFT_STEPS
        t = now_s()
        q_now = current_joints()
        duration = 0.3
        joints = None
        for _ in range(3):
            xy = peg.predict_xy(t + LIFT_AIM_FRACTION * duration) - hand_to_hole
            joints = np.asarray(solve_ik(np.r_[xy, z], quat), dtype=np.float64).reshape(7)  # noqa: F821
            duration = max(0.1, move_duration(float(np.linalg.norm(joints - q_now))))
        record("motion", label=f"{label}_{step}", position=np.r_[xy, z], duration_pred=duration)
        move_to_joints(joints)  # noqa: F821
    lift_pose[:2, 3] = xy
    lift_pose[2, 3] = z


def move_pose(label: str, pose: np.ndarray) -> None:  # overrides: intercept's lift follows the peg
    if label == "lift_nut" and LIFT_TRACK["peg"] is not None:
        tracking_lift(label, pose)
        return
    _move_pose_plain(label, pose)


def grasp_joints(label: str, q_now: np.ndarray, grasp_pose: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """IK for the grasp nearest the current joints; when the IK service answers on another
    branch (much further than `reference`, an earlier answer for a pose a few mm away), the
    earlier answer is kept."""
    joints = solve_ik_near(label, grasp_pose, q_now)
    if reference is not None and float(np.linalg.norm(joints - q_now)) > 1.5 * float(np.linalg.norm(reference - q_now)) + 0.05:
        record("grasp_ik_flip", label=label)
        return reference
    return joints


def wait_for_touchdown(t_touch: float, q_hover: np.ndarray, grasp_pose_fn) -> bool:
    """Burn time at the hover until a descent started now lands at `t_touch`: 1.5 s waits,
    then wrist-roll dithers (joint 7 out and back, no IK, so the move_duration model holds).
    False when already too late for `t_touch`."""
    for _ in range(MAX_DITHERS + 8):
        q_now = current_joints()
        t = now_s()
        joints = grasp_joints("grasp_timing", q_now, grasp_pose_fn(t_touch))
        slack = t_touch - t - move_duration(float(np.linalg.norm(joints - q_now)))
        if slack > MAX_FINE_WAIT_S:
            wait()
            continue
        if slack < -LATE_TOL_S:
            record("touchdown_late", slack=slack, t=t)
            return False
        if slack < DITHER_MIN_S:
            return True
        delta = min(DITHER_MAX_RAD, 0.02 * math.exp((0.5 * slack - MOVE_T0_S) / MOVE_TAU_S))
        sign = 1.0 if q_now[6] + delta < WRIST_ROLL_LIMIT_RAD else -1.0
        q_out = q_hover.copy()
        q_out[6] += sign * delta
        record("dither", slack=slack, wrist_roll_rad=sign * delta, t=t)
        move_to_joints(q_out)  # noqa: F821
        move_to_joints(q_hover)  # noqa: F821
    return True


class OutOfTime(Exception):
    """No reversal left early enough to grasp and still put the nut down within the horizon."""


def intercept_at_reversal(peg: MotionModel, nut_model: "SeatedNutModel", axis: np.ndarray, grasp_z: float, attempt: int) -> dict[str, Any]:
    """solver_s3_moving.py's ``intercept``, timed so the pads clamp `clamp_lead` before one of
    the peg's reversals (the first one whose contact plan is feasible)."""
    rotation = grasp_rotation(axis)
    flipped = rotation @ np.diag([-1.0, -1.0, 1.0])
    open_gripper()  # noqa: F821
    lead = clamp_lead(peg, nut_model.backlash)
    hover_z = grasp_z + HOVER_HEIGHT_M

    def pick(t_from: float, extra: float = 0.0) -> tuple[float, dict[str, Any]]:
        """The reversal to grasp at: feasible contact plan, hand within comfortable reach (the
        far end of a path can be out of reach for this yaw), earliest; the first if none."""
        options = []
        for k, t_r in enumerate(reversals_after(peg, t_from + T_HOVER_MIN_S + extra + T_PAD_CLAMP_S + lead, MAX_REVERSALS)):
            if k > 0 and t_r > LAST_REVERSAL_S:
                break
            plan_ = plan_contact(nut_model, axis, t_r - lead - T_PAD_CLAMP_S)
            radius = float(np.linalg.norm(plan_["aim_xy"]))
            options.append(((radius > GRASP_REACH_HARD_M, not plan_["feasible"], radius > GRASP_REACH_M, t_r), t_r, plan_, radius))
        best = min(options, key=lambda o: o[0])
        record("reversal_options", options=[(o[1], o[2]["feasible"], o[3]) for o in options])
        return best[1], best[2]

    t_r, plan = pick(now_s())
    _, which, _ = solve_ik_candidates(
        "hover_branch",
        [("as_planned", pose_matrix(np.r_[plan["aim_xy"], hover_z], rotation)), ("flipped", pose_matrix(np.r_[plan["aim_xy"], hover_z], flipped))],
    )
    if which == 1:
        rotation = flipped

    def pose_at(t_touch_: float, z: float) -> np.ndarray:
        return pose_matrix(np.r_[plan_contact(nut_model, axis, t_touch_)["aim_xy"], z], rotation)

    for replan in range(MAX_REPLANS + 1):
        t_touch = plan["t_touch"]
        record("intercept_reversal", attempt=attempt, replan=replan, t=now_s(), t_reversal=t_r, clamp_lead=lead, **{k: v for k, v in plan.items()})
        t_start = now_s()
        hover_pose = pose_at(t_touch, hover_z)
        q_hover = solve_ik_near("hover", hover_pose, current_joints())
        record("motion", label="hover", position=hover_pose[:3, 3])
        move_to_joints(q_hover)  # noqa: F821
        t_hover = now_s() - t_start
        if wait_for_touchdown(t_touch, q_hover, lambda t_: pose_at(t_, grasp_z)) or replan == MAX_REPLANS:
            break
        # Late: the hover move took longer than budgeted; budget that much more next time.
        t_r, plan = pick(now_s(), extra=max(0.0, t_hover - T_HOVER_S) + 0.5)
        if t_r > LAST_REVERSAL_S:
            record("intercept_out_of_time", t=now_s(), t_reversal=t_r)
            raise OutOfTime()
    t = now_s()
    q_now = current_joints()
    joints_first = grasp_joints("grasp", q_now, pose_at(t_touch, grasp_z))
    t_land = t + move_duration(float(np.linalg.norm(joints_first - q_now)))
    plan = plan_contact(nut_model, axis, t_land)
    grasp_pose = pose_matrix(np.r_[plan["aim_xy"], grasp_z], rotation)
    joints = grasp_joints("grasp", q_now, grasp_pose, reference=joints_first)
    record("intercept_descend", attempt=attempt, t=t, t_land_pred=t_land, t_touch_planned=t_touch, **{k: v for k, v in plan.items()})
    record("motion", label="grasp", position=grasp_pose[:3, 3], quaternion=matrix_to_quaternion_wxyz(rotation))
    move_to_joints(joints)  # noqa: F821
    t_touch_real = now_s()
    close_gripper()  # noqa: F821
    LIFT_TRACK["hand_to_hole"] = -plan["x_c"] * axis  # hole - hand
    lift_pose = grasp_pose.copy()
    lift_pose[2, 3] += LIFT_DISTANCE_M
    move_pose("lift_nut", lift_pose)
    opening = float(get_observation()["robot_cartesian_pos"][-1])  # noqa: F821
    held = MIN_GRIP_OPENING <= opening <= MAX_GRIP_OPENING
    record("grasp_outcome", attempt=attempt, t_touch=t_touch_real, t_touch_planned=t_touch, t_reversal=t_r, gripper_opening=opening, held=held)
    return {
        "grasp_pose": grasp_pose,
        "lift_pose": lift_pose,
        "rotation": rotation,
        "grasp_xy": plan["aim_xy"],
        "x_c": plan["x_c"],
        "t_touch_planned_s": t_touch,
        "t_touch_s": t_touch_real,
        "t_reversal_s": t_r,
        "clamp_lead_s": lead,
        "gripper_opening": opening,
        "held": held,
    }


# ----------------------------------------------------------------------------------------
# Put-down spot
# ----------------------------------------------------------------------------------------


def possible_path(samples: list) -> tuple[np.ndarray, np.ndarray] | None:
    """Base-frame segment containing every position a peg can reach: its 20 cm path
    contains the observed span, so it lies within [max - 20 cm, min + 20 cm] along the line."""
    if len(samples) < 2:
        return None
    model = MotionModel(samples, span_m=PEG_SPAN_M)
    if model.static:
        p = np.asarray(samples[-1][1], dtype=np.float64)
        return p, p
    s = np.array([(np.asarray(p) - model.origin) @ model.direction for _, p in samples])
    lo = float(s.max()) - PEG_SPAN_M - PATH_PAD_M
    hi = float(s.min()) + PEG_SPAN_M + PATH_PAD_M
    return model.origin + lo * model.direction, model.origin + hi * model.direction


def segment_distance(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    u = 0.0 if denom == 0.0 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + u * ab)))


def choose_place(hand_xy: np.ndarray, hand_to_center: np.ndarray) -> dict[str, Any]:
    paths = [p for p in (possible_path(PEG_SAMPLES), possible_path(ROUND_PEG_SAMPLES)) if p is not None]
    best = None
    for x in np.arange(PLACE_X_RANGE_M[0], PLACE_X_RANGE_M[1] + 1e-9, PLACE_GRID_M):
        for y in np.arange(PLACE_Y_RANGE_M[0], PLACE_Y_RANGE_M[1] + 1e-9, PLACE_GRID_M):
            center = np.array([x, y])
            clear = min((segment_distance(a, b, center) for a, b in paths), default=1.0)
            hand = center - hand_to_center
            if clear < PLACE_PATH_CLEAR_M or float(np.linalg.norm(hand)) > PLACE_MAX_HAND_RADIUS_M:
                continue
            cost = float(np.linalg.norm(hand - hand_xy))
            if best is None or cost < best[0]:
                best = (cost, center, clear)
    if best is None:
        # Nothing clears both paths by 15 cm: the spot furthest from them.
        record("place_fallback")
        best = max(
            ((0.0, np.array([x, y]), min((segment_distance(a, b, np.array([x, y])) for a, b in paths), default=1.0))
             for x in np.arange(PLACE_X_RANGE_M[0], PLACE_X_RANGE_M[1] + 1e-9, PLACE_GRID_M)
             for y in np.arange(PLACE_Y_RANGE_M[0], PLACE_Y_RANGE_M[1] + 1e-9, PLACE_GRID_M)),
            key=lambda item: item[2],
        )
    _, center, clear = best
    record("place_spot", center=center, clearance_m=clear, paths=paths)
    return {"center": center, "clearance_m": clear, "paths": paths}


def put_down(grasp: dict[str, Any], table_z: float, hand_to_center: np.ndarray) -> dict[str, Any]:
    lift_pose = grasp["lift_pose"]
    carry_z = float(lift_pose[2, 3])
    place = choose_place(lift_pose[:2, 3], hand_to_center)
    hand_xy = place["center"] - hand_to_center
    place_xyz = np.array([hand_xy[0], hand_xy[1], table_z + 0.5 * NUT_THICKNESS_M + RELEASE_CLEARANCE_M + GRASP_Z_LIFT_M])
    mover = Mover(grasp["rotation"])
    above = np.r_[hand_xy, carry_z]
    mover.move_straight("carry", lift_pose[:3, 3], above, step=0.06)
    low = place_xyz + np.array([0.0, 0.0, PLACE_HOVER_ABOVE_M])
    mover.move_straight("lower", above, low, step=0.05)
    mover.move_straight("place", low, place_xyz, step=0.01)
    close_gripper()  # noqa: F821 -- already closed: settle at the release height
    open_gripper()  # noqa: F821
    mover.move_straight("retract", place_xyz, place_xyz + np.array([0.0, 0.0, RETRACT_M]), step=0.06)
    return {"place_center": place["center"], "place_clearance_m": place["clearance_m"], "peg_paths": place["paths"]}


# ----------------------------------------------------------------------------------------


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, solver="movingall", nuts=[SQUARE_SEATED.name])
    home = home_joints()
    peg, nut_model, scene = observe_seated()
    if peg.static:
        record("static_fallback")
        RESULT = _jsonable({**disassemble(SQUARE_SEATED), "solver": "movingall"})
        record("pipeline_complete", result=RESULT)
        return
    table_z = float(scene["table_height"])
    axis = np.asarray(scene["nut"]["handle_axis"], dtype=np.float64)
    axes = np.array([s["nut"]["handle_axis"] for s in SEATED_SCENES[-4:]])
    axes[axes @ axis < 0] *= -1.0
    axis = axes.mean(axis=0)
    axis = axis / np.linalg.norm(axis)
    grasp_z = table_z + 0.5 * NUT_THICKNESS_M + GRASP_Z_LIFT_M
    LIFT_TRACK["peg"] = peg
    attempts: list[dict[str, Any]] = []
    grasp = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            grasp = intercept_at_reversal(peg, nut_model, axis, grasp_z, attempt)
        except OutOfTime:
            break
        attempts.append({k: v for k, v in grasp.items() if k not in ("grasp_pose", "lift_pose", "rotation")})
        if grasp["held"]:
            break
        if attempt == MAX_RETRIES or now_s() > LAST_RETRY_S:
            break
        open_gripper()  # noqa: F821
        record("retry", attempt=attempt, t=now_s())
        move_to_joints(home)  # noqa: F821
        for k in range(RETRY_OBS_SAMPLES):
            if k > 0:
                wait()
            perceive_seated_moving(f"reobserve_{k}")
        peg = peg_model()
        LIFT_TRACK["peg"] = peg
        nut_model = seated_model(peg)
    if grasp is None or not grasp["held"]:
        # Nothing in the hand and no time for another attempt: stop rather than carry air.
        open_gripper()  # noqa: F821
        RESULT = _jsonable({"mode": "S3", "llm_calls": 0, "solver": "movingall", "held": False, "attempts": attempts})
        record("pipeline_complete", result=RESULT)
        return
    # Hand -> nut centre as planned at the grasp (the pads centre the handle across; the
    # hand aims x_c beyond the hole along the hole -> handle axis).
    hand_to_center = -grasp["x_c"] * axis
    putdown = put_down(grasp, table_z, hand_to_center)
    RESULT = _jsonable(
        {
            "mode": "S3",
            "llm_calls": 0,
            "solver": "movingall",
            "peg_model": peg.summary(),
            "nut_model": nut_model.summary(),
            "handle_axis": axis,
            "grasp": {**attempts[-1], "attempts": len(attempts)},
            "attempts": attempts,
            **putdown,
        }
    )
    record("pipeline_complete", result=RESULT)


if __name__ == "__main__":
    main()
