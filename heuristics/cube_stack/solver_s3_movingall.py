"""Deterministic S3 solver for ``cube_stack`` under the moving_all_* presets.

Under moving_all_* (capx/envs/simulators/variant_dynamic.py) both cubes move, each on its own
hidden carrier: straight line, own random direction and phase, the same speed, back and forth
over ~20 cm; the two paths keep >= 7.5 cm apart. This solver is the moving_target tracking
solver (solver_s3_moving.py, whose perception, intercept and IK-twin handling it reuses) with
the base cube (cubeB) tracked as well and the placement turned into a second intercept.

1. Observation. Both cubes are perceived from the home pose every WAIT_S. Each gets its own
   track and ``MotionModel`` (heuristics/common.py); sampling stops once BOTH tracks have a
   reversal inside the sampled window with one sample after it (the same criterion as
   ``observe_motion``), at most MAX_OBS_SAMPLES. Role assignment can no longer use cubeB's
   fixed position: the taller top is cubeB (5 cm against 4 cm, 1 cm apart in every frame),
   the tracks' predictions only when the tops cannot be told apart (``assign_tracked``).
   Frames with a cube cut by the image border (footprint under MIN_FOOTPRINT_M) are skipped
   like merged ones.
2. Grasp. ``intercept`` of solver_s3_moving.py on cubeA's model, unchanged.
3. Place. A second intercept on cubeB's model with the cube in the hand, the hand yawed so
   the fingers close ACROSS cubeB's motion (released, the cube rides out of the open hand
   along the finger plates; with the fingers along the motion the leading finger knocked it
   off in 5 of 8 fast trials). Hover PLACE_HOVER_HEIGHT_M above the release height, descend
   to the release height (cube bottom RELEASE_ABOVE_TOP_M above cubeB's top), open, retract
   straight up. Each of these moves is planned with its own predicted duration
   (``planned_move``): a blocking joint move is a first-order approach that returns once the
   joint error is under 0.02 rad, so its duration is a clean function of the joint distance
   (``move_duration_s``, 0.10 + 0.25 ln(|dq| / 0.02), within one control step on ~150
   offline moves); IK is solved for a guessed arrival time, the duration predicted from the
   answer, the aim moved to the new arrival time, until it settles, and those joints are
   sent. The fingers let go RELEASE_DELAY_S after open_gripper(). If the move still ended
   off-plan (predicted miss over REAIM_TOLERANCE_M), up to MAX_CORRECTIONS more planned moves
   at the release height. Waiting for reach (a path whose far end is beyond MAX_REACH_M)
   is planned too (``wait_until_reachable``): the first start time whose arrival is within
   GOOD_REACH_M, or the one with the smallest reach; with the cube in the hand the wait
   closes the already closed gripper.

cubeB's top height is the median of its samples (the carrier adds no height change).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from heuristics.cube_stack.solver_s3_moving import *  # noqa: F401,F403 -- inlined by static_solver_server

MAX_OBS_SAMPLES = 18  # 25.5 s: a reversal of each cube is at most half a period (13.3 s slow) away
PREDICTION_MARGIN_M = 0.02
MIN_FOOTPRINT_M = 0.035  # whole cubes measure 4.5-7.6 cm in depth from the home pose
_assign_roles_static = assign_roles  # noqa: F821 -- solver_s3_moving's; perceive_pair_tracked swaps the global
# Place timing (sim s), measured offline on this task: lift pose -> hover over the base
# 1.2-2.5 s, hover shift 0.5-0.7 s, 6 cm descent 0.5-0.9 s; the fingers let go of the cube
# RELEASE_DELAY_S after open_gripper() is issued.
T_PLACE_HOVER_S = 2.0  # first guesses only: planned_move predicts each move's duration
T_PLACE_DESC_S = 0.6
RELEASE_DELAY_S = 0.25
RELEASE_ABOVE_TOP_M = 0.01
PLACE_HOVER_HEIGHT_M = 0.04
REAIM_TOLERANCE_M = 0.008
MAX_CORRECTIONS = 2


_api_move_to_joints = move_to_joints  # noqa: F821 -- the S3 API's, wrapped below
LAST_JOINTS: Any = None


def move_to_joints(joints: np.ndarray) -> None:  # wraps the API's: log joint distance vs duration
    global LAST_JOINTS
    joints = np.asarray(joints, dtype=np.float64).reshape(7)
    t0 = now_s()
    _api_move_to_joints(joints)
    if LAST_JOINTS is not None:
        dq = joints - LAST_JOINTS
        record("joint_move", dq=dq, dq_norm=float(np.linalg.norm(dq)), dq_max=float(np.abs(dq).max()), duration_s=now_s() - t0)  # noqa: F821
    LAST_JOINTS = joints


def hold_wait() -> None:
    close_gripper()  # noqa: F821 -- 30 control steps with the cube in the hand


def pinned(model: MotionModel, samples: list) -> bool:
    """observe_motion's stop criterion: a reversal observed inside the window, with one sample
    after it."""
    return (not model.static and model.n_reversals >= 1 and model.fitted
            and samples[0][0] <= model.turn_time <= samples[-2][0])


def assign_tracked(pair: list[dict[str, Any]], tracks: dict[str, list], t: float) -> tuple[dict[str, Any], dict[str, Any], str]:
    """(base, target, rule). The taller top is cubeB whenever the tops differ by MIN_TOP_DIFF_M
    (5 cm against cubeA's 4 cm, both on 2 mm slabs: measured -0.069/-0.070 against
    -0.079/-0.080 m in every frame); else the tracks' predictions at time t once both have two
    samples (the swap must cost PREDICTION_MARGIN_M more than the kept order); else the
    footprint. Prediction first was wrong: after two samples it is a linear extrapolation,
    and a reversal inside the next 1.5 s at 6 cm/s swapped the roles (2 of 15 fast trials)."""
    a, b = pair
    dz = float(a["geometry"]["top_z"] - b["geometry"]["top_z"])
    if abs(dz) >= MIN_TOP_DIFF_M:
        return (a, b, "height") if dz > 0 else (b, a, "height")
    if len(tracks["base"]) >= 2 and len(tracks["target"]) >= 2:
        pb = MotionModel(tracks["base"], span_m=PROMPT_SPAN_M).predict_xy(t)
        pt = MotionModel(tracks["target"], span_m=PROMPT_SPAN_M).predict_xy(t)
        ca, cb = a["geometry"]["center"][:2], b["geometry"]["center"][:2]
        keep = float(np.linalg.norm(ca - pb) + np.linalg.norm(cb - pt))  # a = base
        swap = float(np.linalg.norm(cb - pb) + np.linalg.norm(ca - pt))  # b = base
        if abs(keep - swap) >= PREDICTION_MARGIN_M:
            return (a, b, "prediction") if keep < swap else (b, a, "prediction")
    return _assign_roles_static(pair, None)


def perceive_pair_tracked(phase: str, tracks: dict[str, list]) -> dict[str, Any]:
    """perceive_cubes (height filter, merged-frame skip) with the tracked role assignment."""
    global assign_roles
    t = now_s()
    assign_roles = lambda pair, base_xy: assign_tracked(pair, tracks, t)  # noqa: E731
    try:
        p = perceive_cubes(phase, None)
    finally:
        assign_roles = _assign_roles_static
    small = min(p["target"]["footprint"], p["base"]["footprint"])
    if small < MIN_FOOTPRINT_M:
        # A cube cut by the image border (the far end of a path) or by the other cube: its
        # centre is biased by centimetres; treat the frame like a merged one.
        record("perception_skip", phase=phase, reason="partial", footprint=small)  # noqa: F821
        raise RuntimeError("merged")
    return p


def observe_both() -> tuple[MotionModel, MotionModel, dict[str, Any], list]:
    """Sample both cubes from the home pose until both motion models are pinned down."""
    tracks: dict[str, list] = {"target": [], "base": []}
    base_tops: list[float] = []
    last = None
    model_t = model_b = None
    for k in range(MAX_OBS_SAMPLES):
        if k > 0:
            wait()
        for attempt in range(MAX_BAD_FRAMES + 1):
            try:
                last = perceive_pair_tracked(f"observe_{k}" + (f"_{attempt}" if attempt else ""), tracks)
                break
            except RuntimeError as exc:
                if str(exc) != "merged" or attempt == MAX_BAD_FRAMES:
                    raise
                wait()
        t = now_s()
        tracks["target"].append((t, np.asarray(last["target"]["geometry"]["center"], dtype=np.float64)))
        tracks["base"].append((t, np.asarray(last["base"]["geometry"]["center"], dtype=np.float64)))
        base_tops.append(float(last["base"]["geometry"]["top_z"]))
        model_t = MotionModel(tracks["target"], span_m=PROMPT_SPAN_M)
        model_b = MotionModel(tracks["base"], span_m=PROMPT_SPAN_M)
        record("motion_sample_pair", k=k, t=t, target=tracks["target"][-1][1], base=tracks["base"][-1][1],  # noqa: F821
               target_res=model_t.residual_m, base_res=model_b.residual_m,
               target_rev=model_t.n_reversals, base_rev=model_b.n_reversals)
        if k + 1 < MIN_OBS_SAMPLES:
            continue
        done_t = model_t.static or pinned(model_t, tracks["target"])
        done_b = model_b.static or pinned(model_b, tracks["base"])
        if done_t and done_b:
            break
    record("motion_model", which="target", **model_t.summary())  # noqa: F821
    record("motion_model", which="base", **model_b.summary())  # noqa: F821
    return model_t, model_b, last, base_tops


def wait_until_reachable(model: MotionModel, lead_s: float, waiter, label: str) -> None:
    """solver_s3_moving.wait_for_reach, planned instead of polled: if the object would be
    beyond MAX_REACH_M at the planned arrival, find (over the next period) the first start time
    whose arrival lies within GOOD_REACH_M, or failing that the one with the smallest reach (a
    whole path beyond 0.74 m happens under moving_all, where the polled version waited a full
    period and then went for the far end), and wait for it with `waiter` (WAIT_S each)."""
    t0 = now_s()
    if float(np.linalg.norm(model.predict_xy(t0 + lead_s))) <= MAX_REACH_M:
        return
    period = 4.0 * model.amplitude / max(model.speed, 1e-3)
    starts = t0 + np.arange(0.0, period, 0.1)
    reach = np.array([np.linalg.norm(model.predict_xy(t + lead_s)) for t in starts])
    good = np.flatnonzero(reach <= GOOD_REACH_M)
    t_go = float(starts[good[0]] if len(good) else starts[int(np.argmin(reach))])
    while now_s() + 0.5 * WAIT_S < t_go:
        waiter()
    record(label, waited_s=now_s() - t0, reach_m=float(np.linalg.norm(model.predict_xy(now_s() + lead_s))),  # noqa: F821
           min_reach_m=float(reach.min()))


def wait_for_reach(model: MotionModel, lead_s: float) -> None:  # overrides solver_s3_moving's (used by intercept)
    wait_until_reachable(model, lead_s, wait, "intercept_delayed")


IK_TRIES = 3


def ik_closest(position: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    """solve_ik, asked IK_TRIES times, the answer closest to LAST_JOINTS. The IK service
    warm-starts from its previous answer and can come back on a different branch for nearly
    the same pose (seen as a 2-cycle of 0.67 s / 1.0 s moves 1.5 cm apart while planning);
    the closest branch is the shortest, most predictable move."""
    best = None
    for _ in range(IK_TRIES):
        joints = np.asarray(solve_ik(position, quaternion), dtype=np.float64).reshape(7)  # noqa: F821
        d = float(np.linalg.norm(joints - LAST_JOINTS)) if LAST_JOINTS is not None else 0.0
        if best is None or d < best[0]:
            best = (d, joints)
        if LAST_JOINTS is None:
            break
    return best[1]


def move_duration_s(joints: np.ndarray) -> float:
    """Sim time a blocking joint move from LAST_JOINTS to `joints` takes. The controller is a
    first-order approach that returns once the joint error norm is under 0.02 rad, so the
    duration is a clean function of the joint distance; fitted offline on ~150 moves of this
    task (residuals within one 0.05 s control step): 0.10 + 0.25 ln(|dq| / 0.02)."""
    if LAST_JOINTS is None:
        return T_PLACE_HOVER_S
    norm = float(np.linalg.norm(np.asarray(joints) - LAST_JOINTS))
    if norm < 0.02:
        return 0.0
    return 0.10 + 0.25 * float(np.log(norm / 0.02))


def planned_move(label: str, model: MotionModel, z: float, quat: np.ndarray, delay_s: float, choose: bool = False) -> tuple[np.ndarray, float]:
    """Move the hand to (model.predict_xy(arrival + delay_s), z): solve IK for a guessed
    arrival time, predict the move's duration from the joint distance, re-aim at the new
    arrival time, until it settles (IK and prediction take no sim time). The joints are sent
    as solved, so the IK service's warm start cannot change them between planning and moving.
    `choose`: pick the IK twin here (solve_ik_symmetric), else keep GRIPPER_TWIN_INDEX."""
    global GRIPPER_TWIN_INDEX
    t = now_s()
    duration = T_PLACE_HOVER_S if choose else T_PLACE_DESC_S
    if choose:
        aim = model.predict_xy(t + duration + delay_s)
        _, index, margin = solve_ik_symmetric(solve_ik, np.array([aim[0], aim[1], z]), quat,  # noqa: F821
                                              preferred=GRIPPER_TWIN_INDEX, min_margin=MIN_IK_MARGIN_RAD)
        if index != GRIPPER_TWIN_INDEX:
            record("gripper_twin_switch", label=label, twin=index, margin=margin)  # noqa: F821
        GRIPPER_TWIN_INDEX = index
    q = quat if GRIPPER_TWIN_INDEX == 0 else quaternion_wxyz_flipped(quat)  # noqa: F821
    # (|predicted - assumed duration|, joints, aim, position, predicted duration) per round:
    # rounds need not converge (two IK branches a few cm apart can alternate), so the most
    # self-consistent one is kept.
    best = None
    for _ in range(6):
        aim = model.predict_xy(t + duration + delay_s)
        position = np.array([aim[0], aim[1], z])
        joints = ik_closest(position, q)
        new = move_duration_s(joints)
        record("plan_round", label=label, assumed_s=duration, predicted_s=new, aim_xy=aim)  # noqa: F821
        if best is None or abs(new - duration) < best[0]:
            best = (abs(new - duration), joints, aim, position, new)
        if abs(new - duration) < 0.03:
            break
        duration = new
    _, joints, aim, position, duration = best
    if not np.isfinite(joints).all():
        raise RuntimeError(f"IK returned non-finite joints for {label}: {joints}")
    record("motion", label=label, position=position, planned_s=duration, twin=GRIPPER_TWIN_INDEX)  # noqa: F821
    move_to_joints(joints)
    actual = now_s() - t
    record("motion_done", label=label, duration_s=actual, planned_s=duration)  # noqa: F821
    return aim, actual


def place_on_moving_base(model: MotionModel, base_top_z: float, quat: np.ndarray) -> dict[str, Any]:
    """Second intercept: put the held cube (hand at the cube centre) down on cubeB where cubeB
    will be when the fingers let go. Every move is planned with its predicted duration
    (planned_move); the hover is aimed at where cubeB will be when the descent that follows
    ends, so the descent is close to straight down."""
    release_z = base_top_z + 0.5 * CUBE_A_SIDE_M + RELEASE_ABOVE_TOP_M
    hover_z = release_z + PLACE_HOVER_HEIGHT_M
    # Fingers closing ACROSS cubeB's motion: once released, the cube rides out of the open
    # hand along the finger plates instead of into the leading finger (with the grasp yaw,
    # fingers along the motion, the fast tier knocked the cube off in 5 of 8 trials).
    quat = hand_quaternion_for_direction(np.array([-model.direction[1], model.direction[0]]))
    lead = T_PLACE_HOVER_S + T_PLACE_DESC_S + RELEASE_DELAY_S
    wait_until_reachable(model, lead, hold_wait, "place_delayed")
    planned_move("preplace_target", model, hover_z, quat, T_PLACE_DESC_S + RELEASE_DELAY_S, choose=True)
    aim, _ = planned_move("place_target", model, release_z, quat, RELEASE_DELAY_S)

    # A move that took longer than predicted (a few % of them): if cubeB will not be under the
    # cube when the fingers let go, one more planned move at the release height first.
    reaimed = 0
    for _ in range(MAX_CORRECTIONS):
        miss = float(np.linalg.norm(model.predict_xy(now_s() + RELEASE_DELAY_S) - aim))
        if miss <= REAIM_TOLERANCE_M:
            break
        record("place_reaim", t=now_s(), miss_m=miss)  # noqa: F821
        aim, _ = planned_move("place_reaim", model, release_z, quat, RELEASE_DELAY_S)
        reaimed += 1
    t_open = now_s()
    open_gripper()  # noqa: F821
    # Straight up: cubeB has carried the cube away from under the hand by now.
    timed_move("retract_target", np.array([aim[0], aim[1], hover_z + 0.05]), quat)
    return {"aim_xy": aim, "open_time_s": t_open, "release_z": release_z, "reaimed": reaimed}


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, solver="movingall")  # noqa: F821

    model, model_b, last, base_tops = observe_both()
    base_top_z = float(np.median(base_tops))
    grasp_z = float(np.mean([p[2] for _, p in model.samples]))
    grasp = intercept(model, grasp_z)
    place = place_on_moving_base(model_b, base_top_z, grasp["quaternion"])

    RESULT = _jsonable(  # noqa: F821
        {
            "mode": "S3",
            "llm_calls": 0,
            "solver": "movingall",
            "motion_model": model.summary(),
            "base_motion_model": model_b.summary(),
            "grasp": grasp,
            "place": place,
            "base_top_z": base_top_z,
            "table_height_m": last["table_height"],
        }
    )
    record("pipeline_complete", result=RESULT)  # noqa: F821


if __name__ == "__main__":
    main()
