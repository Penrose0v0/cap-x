"""Deterministic S3 solver for ``two_arm_lift`` under the ``harder_lift`` level-up preset.

harder_lift raises the success height from 0.10 m to 0.18 m of pot-bottom clearance above
the table. The base solver (solver_s3.py, inlined by the stub server) lifts the handles
0.20 m, but the bars settle 2-4 cm lower in the fingers once the pot's weight hangs on
them, so the pot bottom ends up at 0.16-0.19 m: a coin toss against the new threshold.
Same perception and grasps, lifted 0.27 m.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.two_arm_lift.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


LIFT_HEIGHT_HARD_M = 0.27

record = make_recorder("two_arm_lift_hard", TRACE, json_lines=True)

# Either arm's IK can come back on the wrist-flipped branch (franka_ik_margin < 0), which
# puts that hand centimetres off its bar or swings it through the pot. A top-down bar grasp
# is the same with the gripper turned 180 deg, so each arm uses whichever twin solves
# cleanly, keeping its last choice while it holds the bar.
TWIN_INDEX = [0, 0]
MIN_IK_MARGIN_RAD = 0.16  # above the solver's own 0.15 clamp: a clamped q7 came with a 2.6 cm hand error
Z_HOVER_M = 0.25  # first waypoint well above the bars; the joint-space move from home to the 0.15 m approach can clip the pot


def choose_twins(pos0: np.ndarray, quat0: np.ndarray, pos1: np.ndarray, quat1: np.ndarray) -> None:
    """Pick each arm's twin from the grip pose, the most constrained one, before moving."""
    for arm, (solve, pos, quat) in enumerate(((solve_ik_arm0, pos0, quat0), (solve_ik_arm1, pos1, quat1))):  # noqa: F821
        _, index, margin = solve_ik_symmetric(solve, pos, quat, preferred=TWIN_INDEX[arm], min_margin=MIN_IK_MARGIN_RAD)
        record("twin_choice", arm=arm, twin=index, margin=margin)
        TWIN_INDEX[arm] = index


def move_both(pos0: np.ndarray, quat0: np.ndarray, pos1: np.ndarray, quat1: np.ndarray) -> None:  # overrides the base solver's
    joints = []
    for arm, (solve, pos, quat) in enumerate(((solve_ik_arm0, pos0, quat0), (solve_ik_arm1, pos1, quat1))):  # noqa: F821
        quat_used = np.asarray(quat, dtype=np.float64) if TWIN_INDEX[arm] == 0 else quaternion_wxyz_flipped(quat)
        j = np.asarray(solve(np.asarray(pos, dtype=np.float64), quat_used), dtype=np.float64).reshape(7)
        record("ik", arm=arm, position=pos, twin=TWIN_INDEX[arm], margin=franka_ik_margin(j))
        joints.append(j)
    move_to_joints_both(joints[0], joints[1])  # noqa: F821


def main() -> None:
    record("pipeline_start", mode="S3", llm_calls=0, privileged_state=False, strategy="depth_handle_clusters", lift_m=LIFT_HEIGHT_HARD_M)
    table_z, center, axis = perceive_pot()

    bar_z = table_z + BAR_HEIGHT_ABOVE_TABLE_M
    handle_plus = np.array([*(center + HANDLE_OFFSET_M * axis), bar_z], dtype=np.float64)
    handle_minus = np.array([*(center - HANDLE_OFFSET_M * axis), bar_z], dtype=np.float64)
    quat_plus = top_down_quat_for_axis(axis)
    quat_minus = top_down_quat_for_axis(-axis)
    record("grasp_targets", handle_plus=handle_plus, handle_minus=handle_minus, quat_plus=quat_plus, quat_minus=quat_minus)

    approach = np.array([0.0, 0.0, Z_APPROACH_M])
    hover = np.array([0.0, 0.0, Z_HOVER_M])
    open_gripper_arm0()  # noqa: F821
    open_gripper_arm1()  # noqa: F821
    choose_twins(handle_plus, quat_plus, handle_minus, quat_minus)
    move_both(handle_plus + hover, quat_plus, handle_minus + hover, quat_minus)
    move_both(handle_plus + approach, quat_plus, handle_minus + approach, quat_minus)
    record("approach_done")
    move_both(handle_plus, quat_plus, handle_minus, quat_minus)
    record("grip_pose_done")
    close_gripper_arm0()  # noqa: F821
    close_gripper_arm1()  # noqa: F821

    lift = np.array([0.0, 0.0, LIFT_HEIGHT_HARD_M])
    move_both(handle_plus + lift, quat_plus, handle_minus + lift, quat_minus)
    record("lift_complete", lift_m=LIFT_HEIGHT_HARD_M)


if __name__ == "__main__":
    main()
