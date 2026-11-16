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
    open_gripper_arm0()  # noqa: F821
    open_gripper_arm1()  # noqa: F821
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
