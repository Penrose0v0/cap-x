from capx.envs.tasks.base import CodeExecutionEnvBase

PROMPT = """
You are controlling a two-arm Franka Emika robot system on opposite sides of the table with API described below.
Goal: The two arms are already holding a pot up in the air: Arm 0 grips handle 0 and Arm 1 grips handle 1. Lower the pot straight down together until it rests on the table, keeping it level the whole way (both hands at the same height). Then open both grippers and move both arms up and away from the pot. Do not drop the pot from a height, do not let go with one arm while it is still in the air, and do not carry it elsewhere first.

Guidance:
- The grippers are closed on the handles at the start; the pot hangs between them, its bottom roughly 0.12-0.18 m above the table.
- `get_arm0_gripper_pose()` / `get_arm1_gripper_pose()` return the current hand poses. The returned position is the hand frame, 0.107 m above (behind) the fingertip point that `goto_pose_arm0/arm1/both` positions, so pass position - 0.107 m along the gripper's approach axis (straight down here) to stay where you are.
- The handle bars sit 0.13 m above the pot's bottom; the table top is at z = -0.12 m in robot0's base frame.
- `open_gripper_arm0()` / `open_gripper_arm1()` only set the gripper target; the fingers move during the next `goto_pose_*` call.
- Move both arms with `goto_pose_both` in small steps (a few cm) so the pot stays level.
- Coordinate system: All pose functions accept/return positions in robot0's base frame.

You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) above are already imported to the environment. If you want to use numpy, you need to import it explicitly.
"""

ORACLE_CODE = """
import numpy as np

TCP_FROM_HAND = 0.107
TABLE_Z = -0.12
BAR_ABOVE_BOTTOM = 0.13

p0, q0 = get_arm0_gripper_pose()
p1, q1 = get_arm1_gripper_pose()
p0 = np.array(p0, dtype=float); p1 = np.array(p1, dtype=float)
p0[2] -= TCP_FROM_HAND
p1[2] -= TCP_FROM_HAND

# Fingertips sit at about bar height; lower until the pot bottom reaches the table.
drop = (p0[2] + p1[2]) / 2 - (TABLE_Z + BAR_ABOVE_BOTTOM) + 0.003
steps = max(1, int(np.ceil(drop / 0.02)))
for k in range(1, steps + 1):
    dz = np.array([0.0, 0.0, -drop * k / steps])
    goto_pose_both(p0 + dz, q0, p1 + dz, q1)

open_gripper_arm0()
open_gripper_arm1()
up = np.array([0.0, 0.0, -drop + 0.05])
goto_pose_both(p0 + up, q0, p1 + up, q1)
up = np.array([0.0, 0.0, -drop + 0.20])
goto_pose_both(p0 + up, q0, p1 + up, q1)
"""


class TwoArmPutdownCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for two_arm_putdown (reverse of two_arm_lift)."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE


__all__ = ["TwoArmPutdownCodeEnv"]
