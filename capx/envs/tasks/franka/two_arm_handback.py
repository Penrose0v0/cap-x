from capx.envs.tasks.base import CodeExecutionEnvBase

PROMPT = """
You are controlling a two-arm Franka Emika robot system with API described below.
Goal: Arm 1 is holding the hammer by its handle in the air between the two arms. Hand it back to Arm 0: Arm 0 should grasp the hammer handle (not the hammer head) while Arm 1 still holds it, then Arm 1 should open its gripper and move away. Arm 0 should then put the hammer down gently on the table, open its gripper and move clear, so that at the end the hammer rests on the table and neither arm touches it. Arm 0 must take the hammer at least 0.10 m above the table. The hammer must not be dropped or thrown: letting go of it above the table, or Arm 1 opening before Arm 0 holds it, fails the task.

Coordinate system:
- All pose functions accept positions in robot0's base frame (same coordinate system as returned/used by get_object_pose/goto_pose_arm*).
- The table surface is not necessarily at z=0.
- The coordinate axis follows these conventions:
  - Z-axis: up (positive) and down (negative)
  - X-axis: right (positive) and left (negative)
  - Y-axis: forward (positive) and backward (negative)

Environment details:
- Arm 0 (left) and Arm 1 (right) are positioned on opposite sides of the table.
- The hammer handle length is randomized between 0.15m and 0.25m.
- Arm 1 holds the hammer horizontally, aligned along the X-axis, gripping the handle near its end with the gripper facing down. The hammer head points toward Arm 0 (-X) and the handle toward Arm 1 (+X).
- Arm 1 starts with its gripper closed on the handle; Arm 0 starts with its gripper open.

Critical information:
- The table is only in front of Arm 0 (roughly x between 0.22 and 0.50). The region between the arms where the hammer is held has no table under it: if the hammer falls there it drops to the floor, making the task UNRECOVERABLE.
- The table is narrow along X; the hammer fits on it lying along the Y-axis.
- AVOID COLLISIONS. You must decompose movements into rotation and translation components, moving stepwise. Reason about the optimal sequence of waypoints to safely avoid collisions.
- Arm links have volume, and intermediate motions are not collision-checked. Keep a minimum 8cm buffer between grippers

Reference quaternions:
- Arm0 gripper facing down opening along X-axis: [0, 0.707, 0.707, 0].
- Arm0 gripper facing down opening along Y-axis: [0, 1, 0, 0].
- Arm1 gripper facing down opening along Y-axis: [0, 0, 1, 0].

Arm gripper approximate initial positions (robot0 frame). These values are rough and vary by a few centimeters each trial:
- Arm0: x = 0.44. y = 0.0
- Arm1 (holding the hammer): x = 0.92, y between -0.06 and 0.06, z between 0.18 and 0.21

You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.
"""


PRIVILEGED_ORACLE_CODE = """
import numpy as np

# Hammer pose (privileged): the handle centre, hammer along X with the head toward -X.
handle_pos, handle_quat = get_hammer_pose()
arm1_pos = handle_pos + np.array([0.06, 0.0, 0.0])  # Arm1 grips 4.5-7.5 cm past the handle centre

take_quat = np.array([0, 1, 0, 0])          # Arm0 down, opening along Y (handle along X)
place_quat = np.array([0, 0.707, 0.707, 0]) # Arm0 down, opening along X (handle along Y)
arm1_quat = np.array([0, 0, 1, 0])

# Arm0 takes the handle between the head and Arm1's fingers.
take = handle_pos.copy()
take[0] -= 0.05
open_gripper_arm0()
goto_pose_arm0(take + np.array([-0.2, 0, 0.18]), take_quat)
goto_pose_arm0(take, take_quat, z_approach=0.1)
close_gripper_arm0()

# Arm1 lets go and backs off upward.
open_gripper_arm1()
goto_pose_arm1(arm1_pos + np.array([0.0, 0, 0.12]), arm1_quat)
goto_pose_arm1(arm1_pos + np.array([0.15, 0, 0.15]), arm1_quat)

# Arm0 carries the hammer over the table, turns it along Y, lowers it and lets go.
table_z = -0.12
carry = np.array([0.36, take[1], table_z + 0.22])
goto_pose_arm0(carry, take_quat)
goto_pose_arm0(carry, place_quat)
place = np.array([0.36, take[1], table_z + 0.03])
goto_pose_arm0(place, place_quat, z_approach=0.06)
open_gripper_arm0()
goto_pose_arm0(place + np.array([0, 0, 0.14]), place_quat)
"""


# ---------------------------- High-level Env -----------------------------
class TwoArmHandbackCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for two_arm_handback (reverse of two_arm_handover)."""

    prompt = PROMPT
    oracle_code = PRIVILEGED_ORACLE_CODE


__all__ = [
    "TwoArmHandbackCodeEnv",
]
