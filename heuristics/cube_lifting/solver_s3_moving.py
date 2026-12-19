"""Deterministic S3 solver for ``cube_lifting`` under the moving_target_* presets.

The cube slides across the table on a hidden carrier (capx/envs/simulators/variant_dynamic.py):
straight line, constant speed, back and forth over a ~20 cm span. The static solver
(solver_s3.py: perceive once, grasp where the cube was) cannot work here, because every
motion primitive takes simulated time while perception takes none. This solver reuses the
static solver's perception (``perceive_target``) and motion (``move_pose``) and adds:

1. Observation. From the home pose (arm out of the camera's way) the cube is perceived every
   WAIT_S (``open_gripper()`` on an already open gripper is the only "wait" the S3 API has:
   30 control steps). The samples give the line direction (principal axis), the speed
   (median segment speed) and, once the motion reverses, the turning point and its time. With
   one reversal the span is taken from the prompt ("about 20 cm", or wider if more was seen);
   with two it is measured.
2. Prediction. A triangle-wave model (position along the line vs sim time) anchored at the
   observed reversal, so the prediction stays right across the reversals that fall inside the
   ~5 s between the last observation and the grasp.
3. Intercept. Hover above the predicted grasp point, re-aim once from the hover (short move,
   cheap), descend to the predicted point at the predicted arrival time, close, lift. The hand
   is yawed so the fingers close ALONG the direction of motion: a cube that arrives inside the
   8 cm finger gap slides against the leading finger and stays trapped there, so the timing
   tolerance is the gap margin (+-2 cm, i.e. +-0.67 s at 3 cm/s, +-0.33 s at 6 cm/s) rather
   than the closing time.

Durations of the primitives were measured offline on the static task (home -> hover 2.95 s,
hover -> grasp 0.75-1.05 s, a 3 cm hover shift 0.65 s, close 1.5 s); the sim clock is
``env.get_current_time_s()`` (RobosuiteBaseEnv), read before every move so the plan always
uses the actual elapsed time, not the nominal one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from heuristics.cube_lifting.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server (brings heuristics.common: MotionModel, observe_motion)

WAIT_S = 1.5  # open_gripper() = 30 control steps at 20 Hz
MIN_OBS_SAMPLES = 5
MAX_OBS_SAMPLES = 12
PROMPT_SPAN_M = 0.20  # "back and forth over a span of about 20 cm"

# Measured primitive durations (sim seconds), see module docstring.
T_HOVER_S = 3.0
T_SHIFT_S = 0.65
T_DESC_S = 0.5  # 6 cm descent (traced 0.4-0.5 s)
# At touchdown the cube should sit a little past the finger-gap centre, on the side of the finger
# it is moving towards: it then slides against that finger and stays trapped, whereas a cube
# still short of the centre risks the trailing finger landing on it.
TOUCHDOWN_LEAD_M = 0.0075
HOVER_HEIGHT_M = 0.06  # lower than the static solver's 9 cm: a shorter descent, a shorter prediction horizon
# Yaw of the top-down hand whose fingers close along world -y (measured: closing axis for
# yaw theta is (sin theta, -cos theta)); to close along direction angle phi use theta = phi + 90 deg.
MAX_HAND_YAW_RAD = np.pi / 2


def now_s() -> float:
    return float(env.get_current_time_s())  # noqa: F821 -- `env` is the sandbox's low-level env


def wait() -> None:
    open_gripper()  # noqa: F821 -- 30 control steps, gripper already open


def observe_cube_motion() -> tuple[MotionModel, dict[str, Any]]:
    """Sample the cube from the home pose until its motion model is pinned down (common.py's
    observe_motion with the static solver's perception)."""
    def perceive(k):
        p = perceive_target(f"observe_{k}")  # noqa: F821
        return p["center"], p
    model, _, last = observe_motion(perceive, wait, now_s, record, min_samples=MIN_OBS_SAMPLES,  # noqa: F821
                                    max_samples=MAX_OBS_SAMPLES, span_m=PROMPT_SPAN_M)
    return model, last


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


def intercept(model: MotionModel, grasp_z: float) -> dict[str, Any]:
    quat = hand_quaternion_for_direction(model.direction)
    open_gripper()  # noqa: F821
    t = now_s()
    aim = model.predict_xy(t + T_HOVER_S + T_SHIFT_S + T_DESC_S)
    record("intercept_hover", t=t, aim_xy=aim)  # noqa: F821
    move_pose("hover", np.array([aim[0], aim[1], grasp_z + HOVER_HEIGHT_M]), quat)  # noqa: F821

    t = now_s()
    aim = model.predict_xy(t + T_SHIFT_S + T_DESC_S)
    record("intercept_shift", t=t, aim_xy=aim)  # noqa: F821
    move_pose("hover_shift", np.array([aim[0], aim[1], grasp_z + HOVER_HEIGHT_M]), quat)  # noqa: F821

    t = now_s()
    t_touch = t + T_DESC_S
    aim = model.predict_xy(t_touch) - TOUCHDOWN_LEAD_M * model.velocity_dir(t_touch)
    record("intercept_descend", t=t, aim_xy=aim, velocity_dir=model.velocity_dir(t_touch))  # noqa: F821
    move_pose("grasp", np.array([aim[0], aim[1], grasp_z]), quat)  # noqa: F821
    t_grasp = now_s()
    close_gripper()  # noqa: F821
    move_pose("lift", np.array([aim[0], aim[1], grasp_z + LIFT_DISTANCE_M]), quat)  # noqa: F821
    return {"grasp_xy": aim, "grasp_time_s": t_grasp, "quaternion": quat}


def main() -> None:
    global RESULT

    np.random.seed(0)
    record("pipeline_start", mode="S3", llm_calls=0, solver="moving")  # noqa: F821

    model, last = observe_cube_motion()
    grasp_z = float(np.mean([p[2] for _, p in model.samples]))
    grasp = intercept(model, grasp_z)

    diagnostics: dict[str, Any] = {}
    try:
        final = perceive_target("final")  # noqa: F821
        height_delta = float(final["center"][2] - last["table_height"])
        diagnostics.update({"final_center": final["center"], "height_delta_m": height_delta})
        record("final_diagnostics", height_delta_m=height_delta, expected_min_delta_m=0.04)  # noqa: F821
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
