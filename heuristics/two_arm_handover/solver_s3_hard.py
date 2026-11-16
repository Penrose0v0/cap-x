"""Deterministic S3 solver for ``two_arm_handover`` under the ``harder_handover`` level-up preset.

harder_handover only raises the height the hammer must be held at from 0.10 m to 0.16 m
above the table; the base solver (solver_s3.py, inlined by the stub server) already hands
over at 0.19 m in the base frame (~0.31 m above the table). What it loses is the handover
itself: arm1's joint-space move from its home pose to the pregrasp 0.10 m above the
handle sweeps its gripper through the handle, lifting the hammer in arm0's fingers by
up to 0.14 m, so when arm1 closes it has the tilted handle at best, and the hammer drops
when arm0 lets go. Here arm1 first flies to a point well above the handle, then descends
vertically, and arm0 lets go only after arm1 has closed and settled.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from heuristics.common import *  # noqa: F401,F403 -- inlined by static_solver_server
from heuristics.two_arm_handover.solver_s3 import *  # noqa: F401,F403 -- inlined by static_solver_server


ARM1_HOVER_ABOVE_M = 0.25  # arm1's first waypoint, straight above its grasp
ARM1_PREGRASP_ABOVE_M = 0.08

record = make_recorder("two_arm_handover_hard", TRACE, json_lines=True)


def main() -> None:
    record("pipeline_start", mode="S3", llm_calls=0, privileged_state=False)
    geometry = hammer_geometry()
    grasp = np.asarray(geometry["arm0_grasp"], dtype=np.float64)

    open_gripper_arm0()  # noqa: F821
    move_arm0(grasp + np.array([0.0, 0.0, 0.10]), ARM0_GRASP_WXYZ)
    move_arm0(grasp, ARM0_GRASP_WXYZ)
    close_gripper_arm0()  # noqa: F821

    lift = np.array([grasp[0], grasp[1], HANDOVER_Z])
    move_arm0(lift, ARM0_GRASP_WXYZ)
    handover = np.array([HANDOVER_X, grasp[1], HANDOVER_Z])
    move_arm0(handover, ARM0_GRASP_WXYZ)
    move_arm0(handover, ARM0_HANDOVER_WXYZ)
    record("arm0_presenting", handover=handover)

    arm1_x = HANDOVER_X + max(0.10, 0.60 * float(geometry["handle_from_grip"]))
    arm1_grasp = np.array([arm1_x, grasp[1], HANDOVER_Z])
    open_gripper_arm1()  # noqa: F821
    move_arm1(arm1_grasp + np.array([0.0, 0.0, ARM1_HOVER_ABOVE_M]), ARM1_GRASP_WXYZ)
    move_arm1(arm1_grasp + np.array([0.0, 0.0, ARM1_PREGRASP_ABOVE_M]), ARM1_GRASP_WXYZ)
    move_arm1(arm1_grasp, ARM1_GRASP_WXYZ)
    close_gripper_arm1()  # noqa: F821
    open_gripper_arm0()  # noqa: F821
    record("handover_complete", arm1_grasp=arm1_grasp)


if __name__ == "__main__":
    main()
